# Log Eksekusi Lokal — Data & Model (Kelompok 2A)

Tanggal: 25 November 2026 · Mesin: laptop Windows 11, CPU 10 thread, tanpa GPU (PyTorch 2.9.1+cpu)
Lingkup: menjalankan bagian **data** dan **model** dari `RENCANA_KERJA_TA_NLP.md`. Eksekusi final untuk
angka yang dilaporkan tetap di Colab (T4); log ini membuktikan seluruh jalur kodenya benar dan mencatat
temuan yang muncul di sepanjang jalan.

## 1. Data — selesai

Perintah: `python src/prepare_data.py` (448,5 detik termasuk unduh parquet 157 MB ke `cache/`).

| Hasil | Nilai |
| --- | --- |
| Baris mentah → lolos saringan | 12.515 → **12.391** (124 bab dibuang, < 150 kata) |
| Buku unik | **7.462** |
| Split per `book_id` | train 9.915 baris / 5.971 buku · val 1.054 / 596 · test 1.422 / 895 |
| Buku lintas split | **0** (diverifikasi di `data/stats.json`) |
| Panjang bab setelah cleaning | mean **4.010** kata, median **2.944** kata |
| `is_aggregate` | 15,78% |
| Vocab word-level | 15.000 token |
| Kata di luar vocab pada data uji | **10,92%** |
| Jendela word-level | T1 9.051 · T2 61.705 · T3 184.549 · val 46.440 · test 45.105 |
| Jendela transformer (384 token = 256+128) | T1 2.109 · T2 15.909 · **T3 47.961** · val 2.000 · test 2.000 |
| Prompt evaluasi | `data/prompts.json`, 15 seed dari test set (tidak pernah masuk latih) |

Temuan lapangan: kartu dataset menyebut panjang bab rata-rata ±3.8xx kata; angka kami 4.010 karena baris bab
pendek dibuang saat pembersihan. Kolom `chapter_length` juga terkonfirmasi menghitung **kata**, bukan karakter
(rasio 678.000 karakter / 114.226 ≈ 5,9 karakter per kata pada baris terpanjang).

## 2. Baseline — trigram selesai, recurrent selesai dengan supervisi perbaikan

| Model | Konfigurasi | test loss | perplexity | next-word acc | distinct-1 | self-BLEU | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 trigram | tier T2, lambda 0.15/0.35/0.5 | 8,786 | 6.543 | 0,1447 | 0,302 | 0,295 | selesai |
| B2 LSTM (v1, tidak sah) | emb 128, hidden 128, T1, 2 epoch, 1 target/jendela | 6,429 | 619,4 | 0,0950 | 0,407 | 0,177 | **diganti** |
| B3 GRU (v1, tidak sah) | arsitektur sama | 6,415 | 611,1 | 0,0950 | 0,370 | 0,172 | **diganti** |
| **B2 LSTM (v2)** | emb 128, hidden 128, T1, 3 epoch, **60 target/jendela** | **6,159** | **473,0** | **0,1205** | 0,413 | 0,100 | selesai 398 s |
| **B3 GRU (v2)** | arsitektur sama | **5,992** | **400,2** | **0,1208** | 0,394 | 0,135 | selesai 465 s |

Perbaikan dari v1 ke v2 menaikkan test loss 6,429 → 6,159 (perplexity 619 → 473) dan next-word accuracy
0,0950 → 0,1205. Angka 0,0950 pada v1 adalah **lantai "selalu tebak `<OOV>`"**, jadi v1 sebenarnya tidak
membuat prediksi yang bermakna. Kedua model recurrent kini berada di tingkat akurasi yang sama (0,12), di
bawah trigram (0,1447) — temuan yang jujur kami laporkan: dengan 9.051 jendela word-level di tier T1, model
recurrent belum punya bahan yang cukup, sementara trigram menghitung langsung dari tabel frekuensi.

Waktu latih di CPU: trigram 95 s (membangun tabel dari 61.705 jendela), LSTM 398 s dan GRU 465 s untuk 3 epoch
di tier T1. Inferensi ekuivalen 300 token: trigram ±4,9 s, LSTM ±5,5 s, GRU ±18,1 s.

### 2.1 Bug yang ketemu: model recurrent kolaps ke token `<OOV>`

Angka akurasi B2/B3 (0,0950) awalnya terlihat mustahil: lebih rendah dari trigram (0,1447) padahal loss-nya
jauh lebih baik. Diagnostik `src/diag_nw.py` memberi jawabannya:

```
akurasi floor (selalu tebak token tersering)  = 0.0950
share target = <OOV> pada data uji            = 0.0950
lstm: prediksi <OOV> 100.0% dari seluruh jendela uji
gru : prediksi <OOV> 100.0% dari seluruh jendela uji
```

Penyebab: pelatihan hanya memakai **satu target per jendela** (kata ke-61), sehingga 9.051 sampel terlalu
sedikit untuk softmax 15.000 kelas dan model jatuh ke kelas dengan bias tertinggi, yaitu `<OOV>` yang memang
memayungi 10,9% kata. Perbaikan: supervisi per posisi, satu jendela 60 kata menghasilkan 60 target
(543.060 posisi per epoch, biaya forward tidak berubah). Efek samping yang juga harus dikendalikan: tensor
logit `(batch, 60, 15000)` membuat CPU kehabisan memori, jadi ukuran batch dibatasi otomatis
(28 di CPU, penuh di GPU). Baris B2/B3 versi lama disimpan di `results/archive_v1/` sebagai bukti.

### 2.2 Kesamaan kegagalan B2 dan B3 (bahan error analysis)

Uji muat checkpoint (`python src/inference.py --selftest --rnn lstm`) memperlihatkan kedua model
word-level menghasilkan awal yang nyaris identik dari prompt yang sama:

```
lstm: his birds, that that "not smiling scene to a will freedom i is my throw fruit long back, she
gru : the   of that that "not smiling say  to a multitude, and blood is my throw fruit he back, she
```

Ini bukan kebetulan: keduanya dilatih pada 9.051 jendela T1 yang sama, dan kata tugas frekuensi tinggi
("that", "to", "of") mendominasi distribusi softmax. Kategori kegagalan yang terlihat: **loop frasa**,
**kalimat tanpa struktur**, dan **`<OOV>` yang menyelinap ke teks** (satu kemunculan pada tiap 20 kata,
dibuang dari tampilan UI lewat `drop_oov=True` tapi tetap dihitung di `n_oov`). Angka self-BLEU
(0,100 LSTM / 0,135 GRU) dan distinct-1 (0,413 / 0,394) mengukur hal yang sama dari sisi berbeda.

## 3. B4 GPT-2 zero-shot — penanda batas (angka final di Bagian 5)

Perintah: `python src/gpt2_models.py zero-shot --eval-n 100 --nw-n 12 --batch 4` (Colab memakai 1.200/300).

| Metrik | Nilai |
| --- | --- |
| test loss (BPE) | 4,157 |
| perplexity (BPE) | **63,9** |
| next-word accuracy tingkat kata | 0,60 pada 12 prompt — **ternyata artefak sampel kecil**, angka final 0,2986 pada 300 prompt (Bagian 5) |

Ini ambang yang harus dilewati model utama. Catatan: perplexity BPE tidak boleh disandingkan mentah dengan
perplexity word-level (B1 6.543, B2/B3 ±615) karena unit prediksi berbeda; pembanding yang sepadan adalah
next-word accuracy tingkat kata dan penilaian manusia.

## 4. U1 GPT-2 small + LoRA — jalur kode terbukti di CPU (hasil T4 di Bagian 5)

LoRA menempel bersih di transformers 5.24.1 + peft:

```
trainable params: 1,032,192 || all params: 125,472,000 || trainable%: 0.8226
```

Artinya hanya ±1 juta bobot yang dilatih (0,82%), sisanya dibekukan. Latihan putaran pertama di CPU memakai
2.109 jendela tier T1 (konteks 384 token, rank 8, lr 2e-4, gradient accumulation 8) dengan heartbeat
per 20 micro-batch. Heartbeat pertama membaca **0,11 batch/s → perkiraan sisa 160 menit**, di atas ambang
45 menit yang kami pasang, sehingga penjaga (`src/watchdog.py`) menghentikan tahap itu dan menjalankan
ulang dengan `--max-micro 700` (≈1.400 jendela, sekitar 105 menit). Ini persis jalur darurat yang direncanakan:
adapter tetap dihasilkan, dan fakta "satu epoch penuh tidak muat di CPU" ditulis sebagai limitasi, bukan
disembunyikan. Angka final yang masuk laporan tetap dari Colab (T4) pada tier T3.

## 5. Eksekusi final di Colab T4 (25 November 2026, 11:10–15:14 UTC)

Hasil di bawah adalah angka yang dipakai di laporan; berkas aslinya ada di `results/colab/` dan sudah
digabungkan ke `results/metrics.csv` + `results/runs.csv`. Baseline recurrent (B2/B3) belum diulang di T4,
jadi angkanya masih dari run CPU tier T1 dan diberi catatan itu.

| Model | Konfigurasi | test loss | perplexity (BPE) | next-word acc (40 kata, n=300) | latih |
| --- | --- | --- | --- | --- | --- |
| B1 trigram | T2 | 8,786 | 6.543 (word) | 0,1533 | 60 s |
| B2 LSTM | T1, 3 epoch | 6,159 | 473,0 (word) | 0,0400 | 398 s |
| B3 GRU | T1, 3 epoch | 5,992 | 400,2 (word) | 0,0700 | 465 s |
| **B4 GPT-2 zero-shot** | tanpa latih, 1.200 jendela uji | 4,028 | **56,15** | **0,2986** | 0 |
| **U1 (model utama)** | T3, 2 epoch, rank 8, ctx 256+128 | **3,5315** | **34,17** | **0,3125** | 3.865 s |
| U1_r16 | rank 16, sisanya sama | 3,5069 | 33,34 | 0,2986 | 3.908 s |
| U1_c512 | konteks 512+128 | 3,5176 | 33,71 | **0,3579** | 6.393 s |

**U1 melewati penanda batas B4** pada kedua metrik yang sebanding: perplexity BPE turun 56,15 → 34,17
(−39%) dan next-word accuracy naik 0,2986 → 0,3125 pada protokol dan jumlah sampel yang sama. Validation
loss terbaik justru milik rank 16 (3,4128 < 3,4293 < 3,4319), dan akurasi kata terbaik milik konteks 512
(0,3579) — tapi varian itu menghasilkan keluaran yang lebih pendek (dua dari lima sampel berhenti di 162
dan 63 kata) sehingga gagal pada kriteria "mampu menulis panjang". Karena itu **model utama dinyatakan U1
rank 8 pada konteks 256+128**: satu-satunya varian yang lolos di semua kriteria yang bisa diukur otomatis.

Angka B4 yang lama (0,60) ternyata artefak sampel kecil: diukur pada 12 prompt di laptop. Dengan 300 prompt
di T4 angkanya 0,2986. Ini sebabnya jumlah sampel harus disebut di sebelah angka.

Temuan protokol: akurasi B2/B3 turun drastis ketika diukur dengan protokol 40 kata (0,1205 → 0,0400 dan
0,1208 → 0,0700). Angka lama adalah argmax pada jendela 60 kata penuh; protokol 40 kata memberi konteks
lebih pendek daripada yang pernah dilihat model saat latihan, jadi penampilannya memburuk. Kedua angka
benar untuk pertanyaannya masing-masing, dan hanya yang 40 kata yang boleh disandingkan dengan B4/U1.

Grid sampling pada model utama (adapter sama, decoding berbeda): distinct-1 0,705 (T=0,7) → 0,768 (T=1,0)
→ 0,764 (T=1,2), self-BLEU antar keluaran pada tataran 1e-6 (praktis tidak ada pengulangan antarsampel),
inferensi 300 token 4,4–6,4 s. Sebagian kenaikan "keragaman" datang dari decoding, bukan dari model.

Gerbang akhir: `cross_check.py` 7/7 pasangan `metrics.csv` ↔ `runs.csv` konsisten, `check_ready.py`
**26/26 lolos**, `verdict.py --champion U1` menyatakan kriteria terukur 4/4 lulus dengan dua kriteria
masih terbuka (rubrik manusia dan stabilitas tiga seed).

## 5b. Stabilitas tiga seed (dijalankan ulang di laptop memakai adapter T4)

Generate 15 sampel × 300 token dengan `--seed 1/2/3` pada adapter yang sama (`models/u1_lora`):

| Seed | distinct-1 | distinct-2 | self-BLEU | inferensi 300 token |
| --- | --- | --- | --- | --- |
| 1 | 0,5500 | 0,9706 | 3,7e-5 | 15,6 s |
| 2 | 0,5924 | 0,9813 | 5,0e-6 | 23,1 s |
| 3 | 0,5541 | 0,9774 | 4,1e-5 | 22,3 s |

Rentang: distinct-1 0,0424, distinct-2 0,0108, self-BLEU praktis nol. Kriteria "stabil" di Bagian 4
terpenuhi — mutu tidak bergantung pada satu contoh terbaik. Waktu inferensi di CPU 15–23 s per 300 token
(6,3 s di T4), jadi angka latih/infer yang dilaporkan tetap dari GPU.

## 6. Artefak yang dihasilkan

`data/` (korpus, jendela, stats.json, prompts.json, README), `models/` (lstm_word.pt, gru_word.pt, adapter),
`results/` (metrics.csv, runs.csv, samples_*.json, archive_v1/), `logs/` (prepare.log, baselines.log,
gpt2_smoke.log, local_final.log), `colab/TA_NLP_01_data_model.ipynb` (jalur eksekusi final, kode tertanam
identik dengan `src/`), dan `src/diag_nw.py` (diagnostik yang menemukan bug kolaps `<OOV>`).

Contoh keluaran mentah bisa dilihat di `results/samples_*.json`. Keluaran baseline word-level, yang latihnya
masih minim, sudah menunjukkan kegagalan khas yang akan masuk error analysis: kalimat terputus, kata tugas
berulang tanpa struktur, dan token `<OOV>` yang menyelinap ke teks.
