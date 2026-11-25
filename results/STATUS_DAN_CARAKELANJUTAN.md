# Status Eksekusi Data & Model + Cara Melanjutkan

Dibuat 25 November 2026 ±15:43 WIB, saat eksekusi lokal dihentikan karena laptop dimatikan.
Berkas ini hanya merangkum keadaan di disk; angkanya berasal dari `results/*.csv`, tidak diketik manual.

## 1. Yang sudah selesai dan tersimpan

**Data (sebagian besar Definition of Done Orang 1).** `python src/prepare_data.py` sudah jalan lengkap:
12.391 bab lolos saringan dari 12.515, 7.462 buku, split **per `book_id`** dengan nol buku lintas split
(train 9.915 / val 1.054 / test 1.422), vocab word-level 15.000 dengan OOV uji 10,92%, 15 prompt evaluasi
dari test set yang sekarang **dikunci** (tidak ditimpa lagi). Jumlah jendela: T1 9.051 word / 2.109 GPT-2,
T2 61.705 / 15.909, T3 184.549 / 47.961, val & test 2.000 jendela GPT-2. Detail di `data/README.md`.

**Baseline B1–B4 terukur di CPU** (`results/comparison.csv`, angka v2 yang sah):

| Model | Tokenisasi | test loss | perplexity | next-word acc | distinct-1 | self-BLEU | latih (s) | inferensi 300 token (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 trigram | word-level | 8,786 | 6.543 | 0,1447 | 0,302 | 0,295 | 95 | 4,9 |
| B2 LSTM v2 | word-level | 6,159 | 473,0 | 0,1205 | 0,413 | 0,100 | 398 | 5,5 |
| B3 GRU v2 | word-level | 5,992 | 400,2 | 0,1208 | 0,394 | 0,135 | 465 | 18,1 |
| B4 GPT-2 zero-shot | BPE | 4,157 | 63,9 | 0,6000 (n=12) | - | - | 0 | - |

Checkpoint: `models/lstm_word.pt` (16,5 MB) dan `models/gru_word.pt` (16,2 MB), dimuat lewat
`src/inference.py::load_rnn` — jalur ini sudah diuji dan menghasilkan teks.

**Alat ukur dan audit.** `results/runs.csv` 6 baris, `results/cross_check.txt` 4/4 model konsisten antara
`metrics.csv` dan `runs.csv`, `results/code_version.json` mencatat commit + hash `src/` + versi pustaka,
`results/verdict.json` memeriksa enam kriteria, audit `python src/check_ready.py` = **20/26 lolos**.
Enam cek yang belum lolos semuanya milik U1 (adapter, config, bobot, baris runs, sampel, protokol) —
bukan kode yang rusak, memang latihannya belum selesai.

## 2. Yang belum selesai

**U1 (GPT-2 small + LoRA) belum menghasilkan checkpoint.** Latihan berbatas 700 micro-batch di tier T1
dihentikan manual pada ±35 dari ±105 menit. `cmd_train` menyimpan adapter hanya setelah epoch selesai,
jadi tidak ada bobot parsial. Loop pelatihan sudah terbukti benar (adapter terpasang: 1.032.192 bobot
terlatih = 0,82% dari 125.472.000; heartbeat throughput 0,11 batch/s di CPU) dan itu yang jadi dasar
keputusan memindahkan latihan ke GPU. Verdict atas B4 (0,60) **masih terbuka** dan tidak boleh ditulis
sebagai kemenangan di laporan.

**Angka B4 di tabel masih n=12 prompt.** Baru akan disamakan ke n=300 oleh `src/final_steps.py`.

## 3. Cara melanjutkan (paling cepat, dari laptop mana pun)

1. Unduh/akses `colab/TA_NLP_01_data_model.ipynb` (13 berkas `src/*.py` tertanam di dalamnya, sudah
   diverifikasi identik byte-per-byte dengan `src/`; versi kode persisnya dicatat di
   `results/code_version.json`). `Runtime → Change runtime type → T4 GPU`.
2. Jalankan sel berurutan. Estimasi: Langkah 1 data ±10 menit, Langkah 2 baseline ±15 menit,
   Langkah 3 B4 ±10 menit, Langkah 4 U1 (T3, 2 epoch) 60–90 menit.
3. Langkah 5 = putaran kedua, **satu perubahan per percobaan**: (a) konteks 512, (b) rank 16,
   (d) grid sampling; lalu sel uji stabilitas tiga seed.
4. Langkah 6 otomatis: `measure_nw.py --n 300` → `code_version.py` → `make_comparison.py` →
   `verdict.py --champion U1` → `make_report_nb.py` → `cross_check.py` → `check_ready.py`.
5. Unduh folder `results/` + `models/u1_lora/` (sel Drive atau zip sudah tersedia di Langkah 7),
   taruh di folder proyek yang sama, lalu jalankan `python src/final_steps.py` kalau ingin tabel,
   verdict, dan audit lokal ikut diperbarui memakai adapter Colab.

## 4. Yang tidak berubah walau laptop dimatikan

Repo git (tiap perubahan kode tercatat sebagai commit, dan `results/code_version.json` menyimpan
hash `src/` + versi pustaka untuk tiap putaran pencatatan), korpus dan jendela, checkpoint recurrent,
seluruh tabel hasil, log eksekusi `results/RUNLOG_LOKAL.md`, dan dua notebook. Tidak ada job terjadwal
yang masih hidup; tidak ada proses python berjalan saat laptop dimatikan.
