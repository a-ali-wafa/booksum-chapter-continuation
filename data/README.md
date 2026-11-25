# Data BookSum untuk Chapter Continuation (Kelompok 2A)

Semua file di folder `data/` dibuat oleh skrip `src/prepare_data.py`. Angka-angka di bawah ini adalah hasil hitung langsung dari dataset setelah proses pembersihan, bukan menyalin dari deskripsi kartu dataset.

## Cara membuat ulang data

```bash
python src/prepare_data.py                          # buat jendela standar: 256 token konteks + 128 token target
python src/prepare_data.py --only-gpt2 --ctx 512    # untuk putaran kedua: hanya buat jendela baru 512+128
```

Proses lengkapnya butuh sekitar 7,5 menit di laptop (termasuk mengunduh file parquet 157 MB ke folder `cache/`).

## Hasil pembersihan teks

| Tahap | Hasil |
| --- | --- |
| Baris awal dataset | 12.515 baris (train 9.600 / val 1.484 / test 1.431) |
| Baris lolos filter | **12.391** (124 bab dibuang karena panjangnya kurang dari 150 kata) |
| Jumlah buku unik | **7.462** buku |
| Sumber ringkasan | 8 sumber, semuanya tetap dipertahankan |
| Panjang bab (rata-rata / median) | **4.010 / 2.944 kata** |
| Persentase `is_aggregate` | 15,78% |
| Kata di luar vocab pada data uji | **10,92%** (vocab word-level dibatasi 15.000 kata) |

Catatan kecil: rata-rata dan median panjang bab kami lebih besar dari angka yang tertulis di kartu dataset (±3.834 / 2.773 kata) karena bab-bab pendek (< 150 kata) sudah disaring keluar. Selain itu, kolom `chapter_length` pada BookSum menghitung jumlah **kata**, bukan jumlah karakter.

## Aturan split: per buku, bukan per baris

| Split | Jumlah baris | Jumlah buku unik |
| --- | --- | --- |
| train | 9.915 | 5.971 |
| val | 1.054 | 596 |
| test | 1.422 | 895 |
| **Buku yang tumpang tindih antar split** | **0** | tercatat di `data/stats.json` (`books_leaking_across_split`) |

Kami tidak memakai pembagian baris bawaan dataset, melainkan membaginya ulang berdasarkan `book_id` (12% buku ke test, 8% ke val, sisanya train dengan seed 42). Tujuannya supaya tidak ada satu buku yang muncul di train dan test sekaligus — kalau tercampur, model bisa sekadar menghafal gaya tulisan buku tersebut dan skor ujinya jadi menipu.

## Daftar file yang dihasilkan

| Berkas | Isi |
| --- | --- |
| `corpus/train.txt`, `val.txt`, `test.txt` | teks bab bersih (satu baris per bab) |
| `corpus/tier_T1.txt`, `tier_T2.txt`, `tier_T3.txt` | potongan korpus per tier untuk model statistik |
| `corpus/vocab.json` | daftar 15.000 token word-level (`<PAD>`, `<OOV>`, dan 14.998 kata) |
| `windows/{T1,T2,T3}_word.npz` | jendela word-level: `ctx` (60 id kata), `tgt` (target berikutnya), dan `row` |
| `windows/eval_{val,test}_word.npz` | data evaluasi word-level (val 46.440 sampel, test 45.105 sampel) |
| `windows/{T1,T2,T3}_gpt2.npz` | jendela transformer: `input_ids` 384 token (256 konteks + 128 target), `doc_len`, `row` |
| `windows/eval_{val,test}_gpt2.npz` | 2.000 jendela evaluasi untuk model transformer |
| `prompts.json` | 15 potongan awal bab dari test set (`prompt` 256 token + `reference` aslinya) |
| `stats.json` | kumpulan semua angka statistik di halaman ini |

Jumlah jendela per tier: **T1 (60 baris $\rightarrow$ 9.051 jendela word / 2.109 jendela GPT-2)**, **T2 (399 baris $\rightarrow$ 61.705 / 15.909)**, dan **T3 (1.200 baris $\rightarrow$ 184.549 / 47.961)**. Tiap bab dibatasi maksimal 200 jendela supaya satu bab yang sangat panjang tidak mendominasi isi data latih.

## Hal yang perlu diperhatikan saat memakai folder ini

1. **Jangan membandingkan perplexity word-level dengan BPE secara langsung.** Keduanya menebak unit yang berbeda (15.000 kata vs 50.257 subword). Gunakan *next-word accuracy* tingkat kata dan penilaian manusia sebagai pembanding yang setara.
2. **Jangan memasukkan `prompts.json` ke data latih** karena isinya berasal dari test set. File ini juga sengaja dikunci oleh `prepare_data.py` (tidak tertimpa kecuali pakai flag `--force-prompts`) agar semua model diuji dengan soal yang persis sama.
3. Saat menjalankan `prepare_data.py`, tokenizer GPT-2 akan memunculkan warning *"Token indices sequence length is longer than 1024"*. Ini wajar karena satu bab ditokenisasi utuh terlebih dahulu sebelum dipotong menjadi jendela 384 token, jadi bisa diabaikan.
4. Kolom `summary_text` tidak dipakai sama sekali di proyek ini karena itu adalah data target untuk Kelompok 2B.
