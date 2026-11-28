# BookSum — Paragraph Continuation (Text Generation)

Kelompok 2A INT, mata kuliah Natural Language Processing.

Dataset: [`kmfoda/booksum`](https://huggingface.co/datasets/kmfoda/booksum), berisi teks narasi lengkap (`chapter`) dan ringkasannya (`summary_text`). Proyek ini fokus pada **Text Generation** dengan tugas **Paragraph Continuation** (melanjutkan paragraf cerita) menggunakan kolom `chapter`: model diberi *seed prompt* berupa paragraf awal (256–512 *context tokens*), lalu diminta menghasilkan paragraf kelanjutannya (300–500 *new tokens*).

---

## Isi folder

```text
src/
  prepare_data.py     unduh dataset BookSum, bersihkan teks, bagi split per buku, dan buat jendela data
  check_ready.py      verifikasi statistik split dan pastikan nol kebocoran judul buku antar split
  common.py           fungsi bantu untuk mencatat metrik (runs.csv, metrics.csv), distinct-n, self-BLEU, dan seed
  train_baselines.py  melatih model pembanding: Trigram, LSTM, dan GRU (word-level)
  diag_nw.py          diagnostik distribusi target prediksi kata dan rasio <OOV>
  gpt2_models.py      evaluasi GPT-2 zero-shot, training GPT-2 + LoRA (U1), dan generasi teks
  measure_nw.py       menyamakan cara ukur next-word accuracy B1–B3 dengan GPT-2 (pakai konteks 40 kata)
  make_comparison.py  menyusun tabel perbandingan model di results/comparison.csv dan COMPARISON.md
  error_analysis.py   mengambil 5 keluaran terbaik dan 5 terburuk beserta kategori kesalahannya
  make_rubrik.py      membuat lembar penilaian kualitatif 5 aspek di results/rubrik.md
  verdict.py          mengecek 6 kriteria kelulusan model utama ke results/verdict.json
  inference.py        fungsi pemuatan model checkpoint untuk dipakai di antarmuka/UI
app/
  server.py           server HTTP + SSE untuk Web Lab Console (live inference & arsip evaluasi T4)
  web/                antarmuka frontend Web Lab Console (HTML/CSS/JS)
  ui.py               antarmuka alternatif berbasis Streamlit
data/                 daftar prompt evaluasi (prompts.json), statistik dataset (stats.json), dan data/README.md
results/              tabel hasil perbandingan, analisis error, rubrik kualitatif (rubrik.json), dan verdict.json
colab/                TA_NLP_01_data_model.ipynb — notebook eksekusi di Google Colab (T4 GPU)
_eda.py, _eda2.py     skrip eksplorasi statistik awal dataset BookSum
```

---

## Hasil utama

Model utama kami (**U1 = GPT-2 small + LoRA rank 8**) dilatih 2 epoch pada data tier T3 (1.200 bab / 47.961 jendela 384 token) memakai T4 GPU di Google Colab, lalu diuji di test set yang bukunya tidak pernah masuk ke data latih.

| Model | Tokenisasi | Test loss | Perplexity | Next-word acc¹ | Distinct-1 | Self-BLEU | Latih | Inferensi 300 token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 trigram (interpolated) | word-level 15k | 8,786 | 6.543 | 0,1533 | 0,277 | 0,292 | 60 s | 2,2 s |
| B2 LSTM word-level | word-level 15k, tier T2 | 5,178 | 177,2 | 0,1633 | 0,364 | 0,107 | 2.303 s | 5,0 s |
| B3 GRU word-level | word-level 15k, tier T2 | 5,058 | 157,2 | 0,1400 | 0,376 | 0,128 | 2.830 s | 9,9 s |
| B4 GPT-2 small zero-shot | BPE | 4,028 | 56,15 | 0,2986 | – | – | 0 | – |
| **U1 GPT-2 small + LoRA** | BPE | **3,5315** | **34,17** | **0,3125** | **0,590** | **5,9e-6** | 3.865 s | 6,3 s |
| U1_c512 (konteks 512+128) | BPE | 3,5176 | 33,71 | 0,3579 | 0,606 | 2,8e-6 | 6.393 s | 4,4 s |
| U1_r16 (rank 16) | BPE | 3,5069 | 33,34 | 0,2986 | 0,647 | 3,1e-6 | 3.908 s | 6,2 s |

*(Tabel terbaru lengkap dengan hasil semua percobaan dan contoh teks bisa dilihat di [results/COMPARISON.md](results/COMPARISON.md)).*

## Cara menjalankan

### 1. Menjalankan sebagian di laptop (CPU)
Penyiapan data, training baseline (Trigram, LSTM, GRU), dan evaluasi teks bisa dijalankan di laptop biasa dengan Python 3.10+:

```bash
pip install -r requirements.txt

# 1. Unduh BookSum, bersihkan, split per buku, dan buat jendela data (±8 menit)
python src/prepare_data.py

# 2. Latih model pembanding (Trigram, LSTM, GRU)
python src/train_baselines.py --model trigram --tier T2
python src/train_baselines.py --model lstm --tier T2 --epochs 3
python src/train_baselines.py --model gru  --tier T2 --epochs 3

# 3. Evaluasi dan susun tabel perbandingan
python src/measure_nw.py --n 300
python src/make_comparison.py
python src/error_analysis.py
python src/make_rubrik.py
```

### 2. Menjalankan Web UI Demo (Lab Console & Streamlit)
Tersedia dua antarmuka siap pakai dengan 1 perintah:

1. **Web Lab Console (`app/server.py`, tanpa instalasi library tambahan untuk *T4 evaluation archive* & mendukung *live streaming inference* jika PyTorch + checkpoint terpasang):** menampilkan meja uji *paragraph continuation* sisi-ke-sisi, *ground truth reference*, grafik perbandingan `comparison.csv`, *error analysis* 6 kategori, rekap rubrik kualitatif (`results/rubrik.json`), serta riwayat `runs.csv`.

```bash
python app/server.py --open
```

2. **Antarmuka Streamlit (`app/ui.py`):** memuat *primary model* (`models/u1_lora`, serta opsi `U1_c512` dan `U1_r16`), dilengkapi pengaturan *temperature*, *top-p*, *max new tokens*, sakelar pembanding terhadap *baseline* `B4`/`B2`/`B3`/`B1`, dan *ground truth reference*.

```bash
streamlit run app/ui.py
```

### 3. Training model utama di Google Colab (GPU)
Training GPT-2 + LoRA di CPU laptop terlalu lambat (~160 menit per epoch), jadi training penuh dikerjakan di Google Colab:

1. Buka [`colab/TA_NLP_01_data_model.ipynb`](https://colab.research.google.com/drive/1uEXS2pn1PLNSXDOoHhZAUrW7XdzB5S88) di Google Colab, lalu pilih `Runtime → Change runtime type → T4 GPU`.
2. Jalankan sel secara berurutan dari instalasi library, penyiapan data, baseline, zero-shot, training U1 (rank 8, tier T3, 2 epoch, ±65 menit), hingga eksperimen putaran kedua dan uji 3 seed.
3. Jalankan sel simpan ke Google Drive di bagian akhir supaya model dan hasil di `results/` tidak hilang saat sesi Colab terputus.

---

## Berkas hasil di `results/`

| Berkas | Isi |
| --- | --- |
| [results/COMPARISON.md](results/COMPARISON.md) | Tabel perbandingan lengkap antar model beserta contoh teks hasil generate |
| [results/error_analysis.md](results/error_analysis.md) | Rekap 5 hasil terbaik, 5 terburuk, dan pengelompokan jenis kegagalan |
| [results/rubrik.json](results/rubrik.json) & [results/rubrik.md](results/rubrik.md) | Rekap evaluasi kualitatif terbutakan 5 aspek × 4 profil *LLM-as-a-Judge* pada 20 prompt (15 *In-Dataset* BookSum: `U1 = 2,29` vs `B2 = 1,12` / `B3 = 1,16`; 5 *Out-of-Dataset*: `U1 = 2,63` vs `U1_c512 = 2,33` / `B4 = 2,06`), tersinkron dengan [Google Sheet Evaluasi](https://docs.google.com/spreadsheets/d/1-xxqPNmZmZajIlMYowgYjGxmLzzMOeB-81FR91fTawU/edit) |
| [results/verdict.json](results/verdict.json) | Audit otomatis 6 kriteria pemilihan model utama `U1` (`6/6` kriteria lulus, `lulus_semua: true`) |
| `results/metrics.csv`, `runs.csv` | Catatan angka metrik dan riwayat seluruh eksperimen |
| `results/stability.csv`, `sampling.csv` | Hasil uji stabilitas 3 seed dan variasi parameter decoding (temperature/top-p) |

---

## Lisensi & penggunaan data

Kode dalam proyek ini bebas dipakai untuk keperluan pembelajaran dan riset. Dataset BookSum mengikuti lisensi BSD-3-Clause pada kode penyertanya; teks bab berasal dari domain publik dan disediakan untuk keperluan riset tanpa jaminan.
