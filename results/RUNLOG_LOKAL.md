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

## 3. B4 GPT-2 zero-shot — selesai (penanda batas)

Perintah: `python src/gpt2_models.py zero-shot --eval-n 100 --nw-n 12 --batch 4` (Colab memakai 1.200/300).

| Metrik | Nilai |
| --- | --- |
| test loss (BPE) | 4,157 |
| perplexity (BPE) | **63,9** |
| next-word accuracy tingkat kata | **0,60** (12 prompt; sampel kecil, angka final dari Colab) |

Ini ambang yang harus dilewati model utama. Catatan: perplexity BPE tidak boleh disandingkan mentah dengan
perplexity word-level (B1 6.543, B2/B3 ±615) karena unit prediksi berbeda; pembanding yang sepadan adalah
next-word accuracy tingkat kata dan penilaian manusia.

## 4. U1 GPT-2 small + LoRA — adapter terpasang, latihan berjalan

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

## 5. Artefak yang dihasilkan

`data/` (korpus, jendela, stats.json, prompts.json, README), `models/` (lstm_word.pt, gru_word.pt, adapter),
`results/` (metrics.csv, runs.csv, samples_*.json, archive_v1/), `logs/` (prepare.log, baselines.log,
gpt2_smoke.log, local_final.log), `colab/TA_NLP_01_data_model.ipynb` (jalur eksekusi final, kode tertanam
identik dengan `src/`), dan `src/diag_nw.py` (diagnostik yang menemukan bug kolaps `<OOV>`).

Contoh keluaran mentah bisa dilihat di `results/samples_*.json`. Keluaran baseline word-level, yang latihnya
masih minim, sudah menunjukkan kegagalan khas yang akan masuk error analysis: kalimat terputus, kata tugas
berulang tanpa struktur, dan token `<OOV>` yang menyelinap ke teks.
