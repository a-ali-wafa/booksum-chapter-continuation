# Catatan Status Transisi (Lokal $\rightarrow$ Colab)

> **Catatan:** Ini adalah snapshot status proyek pada **25 November 2026 pukul 15:43 WIB** saat eksekusi CPU lokal dihentikan dan dipindahkan ke GPU Colab. Untuk hasil final yang sudah selesai di Colab T4, lihat **[results/RUNLOG_LOKAL.md](RUNLOG_LOKAL.md)** Bagian 5 atau **[README.md](../README.md)**.

Dokumen ini mencatat kondisi file di disk sebelum pemindahan proses training ke GPU. Semua angka di bawah berasal dari file `results/*.csv`.

## 1. Bagian yang sudah selesai di lokal

**Persiapan data:** `python src/prepare_data.py` sudah selesai dijalankan. Dari 12.515 baris, 12.391 bab lolos filter (7.462 buku unik) dan dibagi berdasarkan `book_id` tanpa ada buku yang bocor antar split (train 9.915 / val 1.054 / test 1.422). Vocab word-level berisi 15.000 kata dengan rasio OOV data uji 10,92%, ditambah 15 prompt evaluasi dari test set yang sudah dikunci di `data/prompts.json`. Jumlah jendela yang terbentuk: T1 (9.051 word / 2.109 GPT-2), T2 (61.705 / 15.909), T3 (184.549 / 47.961), serta 2.000 jendela evaluasi GPT-2 untuk val dan test.

**Baseline B1–B4 (angka awal di CPU):**

| Model | Tokenisasi | Test loss | Perplexity | Next-word acc | Distinct-1 | Self-BLEU | Latih (s) | Inferensi 300 token (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 trigram | word-level | 8,786 | 6.543 | 0,1447 | 0,302 | 0,295 | 95 | 4,9 |
| B2 LSTM v2 | word-level | 6,159 | 473,0 | 0,1205 | 0,413 | 0,100 | 398 | 5,5 |
| B3 GRU v2 | word-level | 5,992 | 400,2 | 0,1208 | 0,394 | 0,135 | 465 | 18,1 |
| B4 GPT-2 zero-shot | BPE | 4,157 | 63,9 | 0,6000 (n=12) | - | - | 0 | - |

Checkpoint baseline tersimpan di `models/lstm_word.pt` (16,5 MB) dan `models/gru_word.pt` (16,2 MB), dan sudah dites bisa menghasilkan teks lewat `src/inference.py`.

**Status pengecekan saat itu:** `runs.csv` berisi 6 baris, `cross_check.txt` 4/4 cocok, dan `check_ready.py` lolos 20/26 (6 poin yang belum lolos saat itu semuanya adalah output model U1 yang latihannya belum selesai di CPU).

## 2. Bagian yang belum selesai saat transisi

* **Training penuh U1 (GPT-2 + LoRA):** Di CPU laptop terlalu lambat (sekitar 0,11 batch/detik), jadi percobaan berbatas 700 micro-batch dihentikan di menit ke-35. Karena checkpoint baru disimpan di akhir epoch, model U1 belum punya bobot final dari CPU. Namun jalur kodenya sudah dipastikan berjalan benar (LoRA memasang 1.032.192 parameter terlatih atau 0,82%).
* **Jumlah sampel B4:** Pengujian B4 baru memakai `n=12` prompt (yang menghasilkan angka 0,60), dan masih perlu diperluas menjadi `n=300` agar adil.

## 3. Cara melanjutkan di Colab (atau mesin GPU lain)

1. Buka `colab/TA_NLP_01_data_model.ipynb` (seluruh skrip `src/*.py` sudah tertanam di dalamnya) lalu pilih `Runtime → Change runtime type → T4 GPU`.
2. Jalankan sel secara berurutan dari Langkah 1 sampai Langkah 5 (estimasi: data ±10 menit, baseline ±15 menit, B4 ±10 menit, U1 T3 2 epoch sekitar 60–90 menit, lalu putaran kedua dan uji 3 seed).
3. Langkah 6 menjalankan seluruh evaluasi otomatis (`measure_nw.py --n 300`, `make_comparison.py`, `verdict.py`, `cross_check.py`, `check_ready.py`).
4. Di Langkah 7, simpan atau unduh folder `results/` dan `models/u1_lora/` ke Google Drive lalu salin kembali ke folder proyek lokal.

## 4. Kondisi saat laptop sempat dimatikan

Seluruh riwayat git, korpus dan jendela data, checkpoint `lstm_word.pt` / `gru_word.pt`, tabel hasil sementara, `RUNLOG_LOKAL.md`, dan notebook tetap tersimpan aman di disk tanpa ada proses Python yang menggantung di latar belakang.
