# Lanjutan Bab Novel Otomatis (BookSum — Chapter Continuation)

Kelompok 2A INT, mata kuliah Natural Language Processing.

Dataset: [`kmfoda/booksum`](https://huggingface.co/datasets/kmfoda/booksum), berisi teks bab buku lengkap dan ringkasannya. Proyek ini fokus pada **generasi teks** dengan arah melanjutkan isi bab (*chapter continuation*): model diberi potongan awal sebuah bab (256–512 token), lalu diminta menulis lanjutannya (300–500 token). Kelompok 2B memakai dataset yang sama untuk tugas meringkas (*summarization*), jadi topik kedua kelompok tidak saling tumpang tindih.

---

## Isi folder

```text
src/
  prepare_data.py     unduh dataset BookSum, bersihkan teks, bagi split per buku, dan buat jendela data
  common.py           fungsi bantu untuk mencatat metrik (runs.csv, metrics.csv), distinct-n, self-BLEU, dan seed
  train_baselines.py  melatih model pembanding: Trigram, LSTM, dan GRU (word-level)
  gpt2_models.py      evaluasi GPT-2 zero-shot, training GPT-2 + LoRA (U1), dan generasi teks
  measure_nw.py       menyamakan cara ukur next-word accuracy B1–B3 dengan GPT-2 (pakai konteks 40 kata)
  make_comparison.py  menyusun tabel perbandingan model di results/comparison.csv dan COMPARISON.md
  error_analysis.py   mengambil 5 keluaran terbaik dan 5 terburuk beserta kategori kesalahannya
  make_rubrik.py      membuat lembar penilaian manusia (5 aspek × 2 penilai) di results/rubrik.md
  inference.py        fungsi pemuatan model checkpoint untuk dipakai di antarmuka/UI
app/
  ui.py               antarmuka web Streamlit (default memuat model utama U1)
data/                 daftar prompt evaluasi (prompts.json), statistik dataset (stats.json), dan data/README.md
results/              tabel hasil perbandingan, analisis error, dan lembar rubrik penilaian
colab/                TA_NLP_01_data_model.ipynb — notebook eksekusi di Google Colab (T4 GPU)
_eda.py, _eda2.py     skrip eksplorasi statistik awal dataset BookSum
```

File berukuran besar (`cache/`, `data/corpus/`, `data/windows/`, `models/`) sengaja dikecualikan dari git karena bisa dibuat ulang langsung lewat `prepare_data.py` dan skrip training.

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

¹ *Semua model diuji dengan protokol yang sama untuk kolom akurasi: diberi 40 kata pertama bab, lalu menebak kata ke-41 (`src/measure_nw.py` untuk B1–B3 dan `next_word_acc` untuk BPE).*  
*(Tabel terbaru lengkap dengan hasil semua percobaan dan contoh teks bisa dilihat di [results/COMPARISON.md](results/COMPARISON.md)).*

### Kesimpulan perbandingan:
* **U1 mengalahkan GPT-2 zero-shot (B4):** Perplexity BPE turun dari 56,15 ke 34,17 (turun ~39%), dan akurasi kata berikutnya naik dari 0,2986 menjadi 0,3125 pada data uji yang sama.
* **Kenapa tetap pilih U1 rank 8 (bukan rank 16 atau konteks 512)?**  
  Varian **rank 16** memang punya *validation loss* paling rendah (3,4128), tapi akurasinya tidak naik (mentok di 0,2986). Sementara **konteks 512** akurasinya paling tinggi (0,3579), tapi saat disuruh menulis cerita panjang, dua dari lima sampelnya berhenti terlalu cepat di bawah 200 kata (162 dan 63 kata). Jadi **U1 rank 8** dipilih karena paling seimbang dan konsisten menulis lanjutan cerita yang panjang.
* **Efek jumlah data ke baseline recurrent:** waktu B2/B3 kami pindah dari tier T1 (9.051 jendela) ke T2 (61.705 jendela), perplexity word-level turun tajam (473 → 177 dan 400 → 157) dan akurasi 40 kata naik dari 0,040/0,070 jadi 0,163/0,140 — LSTM akhirnya melewati trigram (0,153). Jadi temuan awal "LSTM/GRU kalah dari trigram" itu bukan soal arsitektur, tapi kekurangan bahan latihan.
* **Uji stabilitas 3 seed:** Ketika U1 rank 8 dijalankan dengan 3 seed berbeda (`results/stability.csv`), nilai `distinct-1` berada di rentang 0,550–0,592 (selisih hanya 0,042) dan `self-BLEU` mendekati nol, yang menunjukkan hasilnya cukup stabil.

---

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

### 2. Menjalankan Web UI Demo (Streamlit)
Antarmuka web satu halaman tersedia di `app/ui.py` untuk mencoba langsung kelanjutan cerita memakai model terbaik (`models/u1_lora`), lengkap dengan pengaturan *temperature*, *top-p*, panjang token, output mengalir token demi token, dan sakelar pembanding terhadap model baseline (GPT-2 Zero-Shot, LSTM, atau GRU):

```bash
streamlit run app/ui.py
```

### 3. Training model utama di Google Colab (GPU)
Training GPT-2 + LoRA di CPU laptop terlalu lambat (~160 menit per epoch), jadi training penuh dikerjakan di Google Colab:

1. Buka `colab/TA_NLP_01_data_model.ipynb` di Google Colab, lalu pilih `Runtime → Change runtime type → T4 GPU`.
2. Jalankan sel secara berurutan dari instalasi library, penyiapan data, baseline, zero-shot, training U1 (rank 8, tier T3, 2 epoch, ±65 menit), hingga eksperimen putaran kedua dan uji 3 seed.
3. Jalankan sel simpan ke Google Drive di bagian akhir supaya model dan hasil di `results/` tidak hilang saat sesi Colab terputus.

---

## Hal yang perlu diperhatikan

* **Pembagian data per buku (`book_id`), bukan per baris.** Pembagiannya: 12% buku ke test, 8% ke val, sisanya ke train (seed 42), menghasilkan 0 buku yang tumpang tindih antar split. Tujuannya supaya model tidak sekadar menghafal gaya tulisan sebuah novel lalu membuat skor evaluasinya menipu.
* **Perplexity word-level dan BPE tidak dibandingkan langsung.** Model word-level memakai vocab 15.000 kata (10,92% kata di data uji berstatus `<OOV>`), sedangkan BPE GPT-2 memakai 50.257 *subword*. Karena unit yang diprediksi berbeda, pembanding lintas arsitektur yang setara adalah *next-word accuracy* (40 kata awal), metrik repetisi (`distinct-n`, `self-BLEU`), dan penilaian manusia.
* **Satu bab lebih panjang dari jendela model.** Median panjang bab adalah 2.944 kata sedangkan jendela model 384 token, jadi kelanjutan cerita ditulis secara bertahap.
* **Daftar prompt evaluasi dikunci.** `data/prompts.json` (15 potongan awal bab dari test set) tidak ditimpa otomatis supaya semua model diuji dengan soal yang sama.

---

## Berkas hasil di `results/`

| Berkas | Isi |
| --- | --- |
| [results/COMPARISON.md](results/COMPARISON.md) | Tabel perbandingan lengkap antar model beserta contoh teks hasil generate |
| [results/error_analysis.md](results/error_analysis.md) | Rekap 5 hasil terbaik, 5 terburuk, dan pengelompokan jenis kegagalan |
| [results/rubrik.md](results/rubrik.md) | Lembar penilaian manusia (5 aspek × 2 penilai) untuk diisi manual |
| `results/metrics.csv`, `runs.csv` | Catatan angka metrik dan riwayat seluruh eksperimen |
| `results/stability.csv`, `sampling.csv` | Hasil uji stabilitas 3 seed dan variasi parameter decoding (temperature/top-p) |

---

## Lisensi & penggunaan data

Kode dalam proyek ini bebas dipakai untuk keperluan pembelajaran dan riset. Dataset BookSum mengikuti lisensi BSD-3-Clause pada kode penyertanya; teks bab berasal dari domain publik dan disediakan untuk keperluan riset tanpa jaminan.
