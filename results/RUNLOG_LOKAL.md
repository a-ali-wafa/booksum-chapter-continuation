# Catatan Eksperimen — Data & Model (Kelompok 2A)

* **Tanggal:** 25 November 2026
* **Lingkungan Uji Awal (Lokal):** Laptop Windows 11, CPU 10 thread tanpa GPU (`PyTorch 2.9.1+cpu`)
* **Lingkungan Training Final:** Google Colab (T4 GPU)

Catatan ini merangkum jalannya proses persiapan data dan eksperimen model dari awal, termasuk bug yang sempat kami temui di tengah jalan dan cara menyelesaikannya. Angka final yang dipakai untuk laporan berasal dari hasil training di Google Colab T4 (lihat Bagian 5), sementara uji lokal membuktikan seluruh alur kodenya jalan dengan benar.

---

## 1. Persiapan Data (Selesai)

Perintah: `python src/prepare_data.py` (memakan waktu 448,5 detik, termasuk unduh file parquet 157 MB ke `cache/`).

| Aspek | Hasil |
| --- | --- |
| Baris mentah $\rightarrow$ lolos saringan | 12.515 $\rightarrow$ **12.391** (124 bab dibuang karena panjangnya < 150 kata) |
| Jumlah buku unik | **7.462** buku |
| Pembagian per `book_id` | train 9.915 baris (5.971 buku) · val 1.054 (596) · test 1.422 (895) |
| Buku yang bocor antar split | **0** (dicek lewat `data/stats.json`) |
| Panjang bab setelah cleaning | rata-rata **4.010** kata, median **2.944** kata |
| Proporsi `is_aggregate` | 15,78% |
| Vocab word-level | 15.000 token |
| Kata di luar vocab pada test set | **10,92%** |
| Jumlah jendela word-level | T1: 9.051 · T2: 61.705 · T3: 184.549 · val: 46.440 · test: 45.105 |
| Jumlah jendela transformer (384 token) | T1: 2.109 · T2: 15.909 · **T3: 47.961** · val: 2.000 · test: 2.000 |
| Soal evaluasi (`data/prompts.json`) | 15 potongan awal bab dari test set (tidak pernah dipakai untuk training) |

Catatan kecil dari data: di deskripsi kartu dataset tertulis panjang bab rata-rata ~3.8xx kata, sedangkan hasil hitung kami adalah 4.010 kata karena bab-bab pendek (< 150 kata) sudah disaring keluar. Kami juga memastikan kolom `chapter_length` menghitung **kata**, bukan karakter (pada bab terpanjang: 678.000 karakter / 114.226 kata $\approx$ 5,9 karakter per kata).

---

## 2. Eksperimen Model Baseline (Trigram, LSTM, GRU)

| Model | Konfigurasi | Test loss | Perplexity | Next-word acc | Distinct-1 | Self-BLEU | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 trigram | tier T2, $\lambda$ 0.15/0.35/0.5 | 8,786 | 6.543 | 0,1447 | 0,302 | 0,295 | selesai |
| B2 LSTM (v1, tidak sah) | emb 128, hidden 128, T1, 2 epoch, 1 target/jendela | 6,429 | 619,4 | 0,0950 | 0,407 | 0,177 | **diganti** |
| B3 GRU (v1, tidak sah) | arsitektur sama | 6,415 | 611,1 | 0,0950 | 0,370 | 0,172 | **diganti** |
| **B2 LSTM (v2)** | emb 128, hidden 128, T1, 3 epoch, **60 target/jendela** | **6,159** | **473,0** | **0,1205** | 0,413 | 0,100 | selesai (398 s) |
| **B3 GRU (v2)** | arsitektur sama | **5,992** | **400,2** | **0,1208** | 0,394 | 0,135 | selesai (465 s) |

Perbaikan dari versi 1 ke versi 2 berhasil menurunkan test loss (6,429 $\rightarrow$ 6,159) dan menaikkan akurasi dari 0,0950 ke 0,1205. Nilai 0,0950 di versi pertama ternyata palsu karena model selalu menebak `<OOV>`. Pada versi kedua (data T1, 9.051 jendela), akurasi LSTM dan GRU masih berada sedikit di bawah Trigram (0,1447) — hal yang wajar karena data latihan T1 masih terlalu sedikit untuk melatih model neural dari nol, sedangkan Trigram menghitung frekuensi kata langsung dari T2.

Di CPU laptop, Trigram butuh 95 detik (dari 61.705 jendela), LSTM 398 detik, dan GRU 465 detik untuk 3 epoch di T1. Waktu inferensi untuk 300 token berkisar antara 4,9 hingga 18,1 detik.

### 2.1 Bug yang sempat ditemukan: LSTM & GRU kolaps menebak `<OOV>` terus
Awalnya kami heran kenapa akurasi B2 dan B3 sama persis di angka `0,0950` padahal loss-nya sudah turun. Setelah dicek pakai `src/diag_nw.py`, ketahuan penyebabnya:

```text
akurasi floor (selalu tebak token tersering)  = 0.0950
share target = <OOV> pada data uji            = 0.0950
lstm: prediksi <OOV> 100.0% dari seluruh jendela uji
gru : prediksi <OOV> 100.0% dari seluruh jendela uji
```

Karena awalnya setiap jendela 60 kata cuma diberi **satu target** (kata ke-61), 9.051 sampel terlalu sedikit untuk melatih softmax 15.000 kelas, sehingga model mengambil jalan pintas menebak token yang paling sering muncul (`<OOV>`, yang porsinya 10,9%). 

Solusinya: kami ubah targetnya menjadi **per posisi** (satu jendela 60 kata menghasilkan 60 target, jadi ada 543.060 posisi per epoch). Karena tensor logit `(batch, 60, 15000)` cukup memakan memori di CPU, ukuran batch kami batasi otomatis (28 di CPU, penuh di GPU). Data versi v1 yang rusak tetap diarsipkan di `results/archive_v1/` sebagai catatan proses.

### 2.2 Pola kegagalan yang mirip antara LSTM dan GRU
Saat dites dengan prompt yang sama (`python src/inference.py --selftest --rnn lstm`), keluaran awal kedua model tampak nyaris mirip:

```text
lstm: his birds, that that "not smiling scene to a will freedom i is my throw fruit long back, she
gru : the   of that that "not smiling say  to a multitude, and blood is my throw fruit he back, she
```

Keduanya sama-sama terlatih di 9.051 jendela T1 sehingga kata-kata yang paling sering muncul (*"that"*, *"to"*, *"of"*) mendominasi hasil prediksi. Kegagalan yang langsung kelihatan adalah **pengulangan frasa**, **kalimat berantakan tanpa struktur**, dan **munculnya token `<OOV>` di tengah cerita** (sekitar 1 kali tiap 20 kata; di UI token ini disembunyikan dengan `drop_oov=True`, tapi tetap dihitung dalam metrik `n_oov`).

---

## 3. Uji B4 GPT-2 Zero-Shot di Lokal (Sebagai Pembanding Dasar)

Perintah tes awal di laptop: `python src/gpt2_models.py zero-shot --eval-n 100 --nw-n 12 --batch 4` (di Colab nanti dijalankan penuh dengan 1.200/300 sampel).

| Metrik | Nilai Uji Awal (Lokal) |
| --- | --- |
| Test loss (BPE) | 4,157 |
| Perplexity (BPE) | **63,9** |
| Next-word accuracy tingkat kata | 0,60 pada 12 prompt *(ternyata bias karena sampel terlalu sedikit; angka asli pada 300 prompt adalah 0,2986, lihat Bagian 5)* |

Model ini adalah batas minimal yang wajib dilewati oleh model utama kita. Perlu diingat, perplexity BPE tidak bisa disandingkan langsung dengan perplexity word-level (B1 6.543, B2/B3 ~400–473) karena pembagian unit tokennya beda.

---

## 4. Uji Coba U1 (GPT-2 Small + LoRA) di CPU Laptop

Pemasangan LoRA berjalan mulus di `transformers 5.24.1 + peft`:

```text
trainable params: 1,032,192 || all params: 125,472,000 || trainable%: 0.8226
```

Hanya sekitar 1 juta parameter (0,82%) yang dilatih, sisanya dibekukan. Saat dicoba jalan di CPU laptop memakai data T1 (2.109 jendela, konteks 384 token, rank 8, lr 2e-4), kecepatannya hanya **0,11 batch/detik** (estimasi 160 menit untuk satu epoch). Karena melewati batas waktu 45 menit yang kami pasang, skrip penjaga (`src/watchdog.py`) membatasi percobaan CPU dengan `--max-micro 700` (~105 menit) hanya untuk membuktikan pipeline training sampai pembuatan adapter berjalan tanpa bug. Training penuhnya kemudian dipindah ke Google Colab T4.

---

## 5. Hasil Final di Google Colab T4 (25 November 2026, 11:10–15:14 UTC)

Angka di tabel inilah yang dipakai untuk laporan. File mentahnya tersimpan di `results/colab/` dan sudah digabungkan ke `results/metrics.csv` dan `results/runs.csv`. *(Catatan: B2 dan B3 belum diulang di T4 pada putaran ini, jadi angkanya masih memakai hasil T1 di CPU).*

| Model | Konfigurasi | Test loss | Perplexity | Next-word acc (40 kata, n=300) | Waktu latih |
| --- | --- | --- | --- | --- | --- |
| B1 trigram | T2 | 8,786 | 6.543 (word) | 0,1533 | 60 s |
| B2 LSTM | T1, 3 epoch | 6,159 | 473,0 (word) | 0,0400 | 398 s |
| B3 GRU | T1, 3 epoch | 5,992 | 400,2 (word) | 0,0700 | 465 s |
| **B4 GPT-2 zero-shot** | tanpa latih, 1.200 jendela uji | 4,028 | **56,15** (BPE) | **0,2986** | 0 |
| **U1 (Model Utama)** | T3, 2 epoch, rank 8, ctx 256+128 | **3,5315** | **34,17** (BPE) | **0,3125** | 3.865 s |
| U1_r16 | rank 16, sisanya sama | 3,5069 | 33,34 (BPE) | 0,2986 | 3.908 s |
| U1_c512 | konteks 512+128 | 3,5176 | 33,71 (BPE) | **0,3579** | 6.393 s |

### Kenapa U1 (rank 8) yang dipilih jadi Model Utama?
1. **Berhasil melewati batas B4 zero-shot:** Perplexity BPE turun dari 56,15 ke 34,17 (−39%) dan akurasi kata berikutnya naik dari 0,2986 ke 0,3125 pada data uji yang sama.
2. **Alasan menolak varian `U1_r16` dan `U1_c512`:** Meskipun `U1_r16` punya validation loss sedikit lebih rendah (3,4128 vs 3,4293), akurasinya ternyata sama saja dengan zero-shot (0,2986). Sementara `U1_c512` akurasinya memang paling tinggi (0,3579), tapi saat dites menulis panjang, dua dari lima ceritanya berhenti mendadak di 162 dan 63 kata — sehingga gagal memenuhi syarat kelanjutan teks panjang. Karena itu, **U1 rank 8 (konteks 256+128)** dipilih karena paling seimbang di semua kriteria.
3. **Catatan soal B4 (0,60 $\rightarrow$ 0,2986):** Angka 0,60 di uji awal lokal ternyata bias karena cuma memakai 12 prompt. Setelah diukur dengan 300 prompt di Colab, nilai aslinya 0,2986.
4. **Catatan soal B2/B3 (0,12 $\rightarrow$ 0,04/0,07):** Akurasi B2 dan B3 terlihat turun drastis saat diuji dengan protokol 40 kata. Penyebabnya, saat latihan mereka memakai konteks 60 kata, jadi ketika diberi konteks lebih pendek (40 kata), prediksinya ikut memburuk. Kedua angka sama-sama valid sesuai konteks pengujiannya, namun hanya skor protokol 40 kata yang boleh disandingkan langsung dengan model GPT-2.
5. **Efek pengaturan sampling (decoding):** Pada adapter yang sama (`U1`), menaikkan temperature mengubah `distinct-1` dari 0,705 (T=0,7) menjadi 0,768 (T=1,0) dan 0,764 (T=1,2), dengan `self-BLEU` di kisaran `1e-6` dan waktu inferensi 300 token sekitar 4,4–6,4 detik. Artinya, sebagian variasi kata memang dipengaruhi oleh strategi decoding.

**Hasil pengecekan otomatis:** `cross_check.py` (7/7 pasangan `metrics.csv` $\leftrightarrow$ `runs.csv` cocok), `check_ready.py` (**26/26 lolos**), dan `verdict.py --champion U1` meloloskan **4/4** kriteria awal (tinggal uji stabilitas 3 seed dan rubrik manusia).

---

## 5b. Uji Stabilitas Tiga Seed (Lokal memakai Adapter T4)

Kami men-generate 15 sampel $\times$ 300 token memakai adapter Colab (`models/u1_lora`) dengan `--seed` 1, 2, dan 3:

| Seed | Distinct-1 | Distinct-2 | Self-BLEU | Inferensi 300 token (CPU) |
| --- | --- | --- | --- | --- |
| 1 | 0,5500 | 0,9706 | 3,7e-5 | 15,6 s |
| 2 | 0,5924 | 0,9813 | 5,0e-6 | 23,1 s |
| 3 | 0,5541 | 0,9774 | 4,1e-5 | 22,3 s |

Rentang selisihnya sangat sempit (`distinct-1` selisih `0,0424`, `distinct-2` selisih `0,0108`, dan `self-BLEU` nyaris nol). Ini membuktikan kualitas tulisan model U1 stabil dan tidak bergantung pada satu keberuntungan seed saja. Dengan selesainya uji ini, `verdict.py` naik menjadi **5/5 kriteria terukur lulus** (tinggal rubrik manusia). *(Catatan waktu inferensi tetap diambil dari T4 GPU yaitu 6,3 s, bukan angka CPU).*

---

## 5c. Baseline Recurrent Dinaikkan ke Tier T2 (CPU Lokal, 26 Nov 23:20–00:54)

Angka T1 di Bagian 2 digantikan run T2 (61.705 jendela, supervisi per posisi, 3.702.300 posisi per epoch).
Perintah: `python src/train_baselines.py --model lstm|gru --tier T2 --epochs 3`.

| Model | tier | test loss | perplexity | akurasi (argmax jendela) | akurasi (protokol 40 kata, n=300) | latih |
| --- | --- | --- | --- | --- | --- | --- |
| B2 LSTM | T1 | 6,159 | 473,0 | 0,1205 | 0,0400 | 398 s |
| **B2 LSTM** | **T2** | **5,178** | **177,2** | **0,1740** | **0,1633** | 2.303 s |
| B3 GRU | T1 | 5,992 | 400,2 | 0,1208 | 0,0700 | 465 s |
| **B3 GRU** | **T2** | **5,058** | **157,2** | **0,1902** | **0,1400** | 2.830 s |

Dua hal berubah oleh penambahan data. **Satu:** kesenjangan akurasi protokol 40 kata menyusut tajam
(LSTM 0,040 → 0,163) sehingga LSTM kini melewati trigram (0,153) — jadi temuan awal "model recurrent kalah
dari trigram" adalah gejala kekurangan bahan latihan, bukan sifat arsitekturnya. **Dua:** akurasi protokol
40 kata masih di bawah akurasi argmax jendela pada GRU (0,140 vs 0,190), karena protokol hanya memberi 40
kata padahal model terbiasa konteks 60; kami catat ini sebagai batas interpretasi, bukan merapikan angka
yang tidak sebanding. Perplexity word-level tetap tidak disandingkan dengan BPE.

## 6. Berkas yang Tersimpan

* `data/`: teks korpus bersih, jendela `.npz`, `stats.json`, `prompts.json`, dan `README.md`.
* `models/`: checkpoint `lstm_word.pt`, `gru_word.pt`, serta folder adapter LoRA (`u1_lora`, `u1_lora_c512`, `u1_lora_r16`).
* `results/`: `metrics.csv`, `runs.csv`, `comparison.csv`, `COMPARISON.md`, `error_analysis.md`, `rubrik.md`, sampel keluaran `samples_*.json`, dan arsip v1 di `archive_v1/`.
* `logs/`: log jalannya skrip (`prepare.log`, `baselines.log`, `gpt2_smoke.log`, `local_final.log`, `run_final_local.log`).
* `colab/TA_NLP_01_data_model.ipynb` & `notebooks/01_pipeline_and_model.ipynb`: notebook eksekusi final dan laporan.
