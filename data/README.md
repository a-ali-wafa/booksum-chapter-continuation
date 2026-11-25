# Data BookSum untuk Chapter Continuation (Kelompok 2A)

Semua berkas di folder ini dihasilkan oleh `src/prepare_data.py`. Angka di bawah adalah hasil perhitungan
langsung atas dataset, bukan salinan dari kartu dataset.

## Cara membangun ulang

```bash
python src/prepare_data.py                          # jendela standar: konteks 256 token + target 128 token
python src/prepare_data.py --only-gpt2 --ctx 512    # iterasi putaran kedua: hanya jendela baru, artefak lain utuh
```

Butuh ±7,5 menit di laptop (CPU) termasuk unduh parquet 157 MB ke folder `cache/`.

## Hasil pembersihan

| Tahap | Nilai |
| --- | --- |
| Baris mentah | 12.515 (train 9.600 / validation 1.484 / test 1.431) |
| Baris lolos saringan | **12.391** — 124 baris dibuang karena bab < 150 kata |
| Buku unik | **7.462** |
| Sumber ringkasan | 8 kelas, semuanya dipertahankan |
| Panjang bab, mean / median | **4.010 / 2.944 kata** |
| Proporsi `is_aggregate` | 15,78% |
| Kata di luar vocab (test) | **10,92%** (vocab word-level dibatasi 15.000) |

Catatan: mean/median panjang bab lebih besar dari angka yang beredar di kartu dataset (±3.834 / 2.773)
karena baris bab pendek (< 150 kata, termasuk potongan `chapter_length` 34 kata) dibuang saat pembersihan.
Kolom `chapter_length` dihitung dalam **kata**, bukan karakter.

## Pembagian data: per buku, bukan per baris

| Split | Baris | Buku unik |
| --- | --- | --- |
| train | 9.915 | 5.971 |
| val | 1.054 | 596 |
| test | 1.422 | 895 |
| **Buku yang muncul di dua split** | **0** | diverifikasi di `data/stats.json` (`books_leaking_across_split`) |

Split bawaan dataset dipakai hanya sebagai sumber; pembagian final ditentukan oleh `book_id` (12% buku ke test,
8% ke val, sisanya train, seed 42). Alasannya: pada tugas generasi, kalau satu buku ada di train dan test,
model tinggal mengingat gaya buku itu dan angkanya menipu.

## Berkas yang dihasilkan

| Berkas | Isi |
| --- | --- |
| `corpus/train.txt`, `val.txt`, `test.txt` | satu bab = satu baris teks bersih |
| `corpus/tier_T1.txt`, `tier_T2.txt`, `tier_T3.txt` | teks per tier untuk model statistik |
| `corpus/vocab.json` | 15.000 token word-level (`<PAD>`, `<OOV>`, 14.998 kata) |
| `windows/{T1,T2,T3}_word.npz` | `ctx` (60 id kata), `tgt` (id kata berikutnya), `row` (indeks baris asal) |
| `windows/eval_{val,test}_word.npz` | jendela evaluasi word-level: val 46.440, test 45.105 sampel |
| `windows/{T1,T2,T3}_gpt2.npz` | `input_ids` 384 token (256 konteks + 128 target), `doc_len`, `row` |
| `windows/eval_{val,test}_gpt2.npz` | 2.000 jendela evaluasi untuk transformer |
| `prompts.json` | 15 seed dari test set: `prompt` (256 token awal bab) + `reference` (kelanjutan asli) |
| `stats.json` | semua angka di halaman ini, untuk dikutip di laporan |

Jumlah jendela per tier: **T1 60 baris → 9.051 jendela word / 2.109 jendela GPT-2**,
**T2 399 baris → 61.705 / 15.909**, **T3 1.200 baris → 184.549 / 47.961**.
Batas 200 jendela per baris membuat satu bab raksasa tidak mendominasi korpus.

## Peringatan saat memakai berkas ini

1. **Jangan bandingkan perplexity word-level dan BPE secara mentah.** Vocab 15.000 kata dan BPE 50.257
   subword memprediksi unit yang berbeda. Pembanding yang sepadan adalah *next-word accuracy* tingkat kata
   dan evaluasi manusia; perplexity transformer diberi catatan tokenisasinya.
2. `prompts.json` diambil dari test set. Jangan pernah memasukkan prompt tersebut ke data latih. Berkas ini
   **dikunci**: `prepare_data.py` tidak menimpanya lagi (kecuali `--force-prompts`), supaya B1–B4, U1, dan U2
   dinilai pada seed yang sama. Kalau prompt berubah di tengah jalan, perbandingan mutu generasi tidak sah.
3. Tokenizer GPT-2 akan memberi warning "Token indices sequence length is longer than 1024" karena satu bab
   ditokenisasi utuh lalu dipotong menjadi jendela. Warning itu tidak memengaruhi hasil; yang masuk model
   selalu 384 token.
4. Kolom `summary_text` sengaja tidak dipakai di arah generasi ini (itu bahan Kelompok 2B).
