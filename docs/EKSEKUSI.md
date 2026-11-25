# Panduan Menjalankan Proyek dari Awal

Panduan ini dibuat supaya siapa saja di tim (atau pembaca dari luar) bisa menjalankan proyek dari nol tanpa perlu menebak-nebak isi kodenya terlebih dahulu. Di tiap tahap ada perintah, hasil yang keluar, perkiraan waktu, dan cara mengecek apakah tahap tersebut sudah berjalan dengan benar.

## Tahap 0 — Cek Lingkungan Python

Pastikan library utama sudah terpasang:

```bash
python -c "import torch, transformers, peft, datasets, pandas, numpy; \
print(torch.__version__, transformers.__version__, peft.__version__)"
```

Tahap persiapan data dan baseline bisa jalan di laptop biasa. GPU hanya wajib dipakai saat melatih model utama (U1) agar waktunya realistis. Versi library persisnya yang kami pakai tercatat otomatis di `results/code_version.json`.

## Tahap 1 — Menyiapkan Data

```bash
python src/prepare_data.py
```

Skrip ini akan mengunduh dataset BookSum (parquet 157 MB) lalu membuatkan folder `data/corpus/` (train/val/test + tier T1/T2/T3 + `vocab.json`), `data/windows/` (jendela word-level dan transformer), `data/stats.json`, serta `data/prompts.json`. Prosesnya memakan waktu sekitar 8 menit.

Untuk memastikan tidak ada yang keliru, jalankan `python src/check_ready.py`. Pastikan di bagian data muncul: 12.391 baris lolos filter (dari 7.462 buku), `books_leaking_across_split = 0` (tidak ada buku yang bocor antar split), vocab 15.000 kata, dan rasio kata OOV pada data uji sebesar 10,92%.

## Tahap 2 — Menjalankan Baseline Word-Level

```bash
python src/train_baselines.py --model trigram --tier T2
python src/train_baselines.py --model lstm --tier T2 --epochs 3
python src/train_baselines.py --model gru  --tier T2 --epochs 3
```

Hasilnya berupa checkpoint `models/lstm_word.pt`, `models/gru_word.pt`, sampel teks `results/samples_B*.json`, serta tambahan baris baru di `metrics.csv` dan `runs.csv`. Perkiraan waktunya: Trigram sekitar 1 menit; LSTM dan GRU sekitar 45 menit per model di CPU (atau ~8 menit kalau pakai GPU T4).

Setelah selesai, jalankan `python src/diag_nw.py` untuk memastikan model tidak mengalami bug kolaps ke token `<OOV>` (pernah terjadi di versi awal sebelum skema targetnya diubah ke per-posisi kata).

## Tahap 3 — Menguji GPT-2 Zero-Shot (Pembanding Utama)

```bash
python src/gpt2_models.py zero-shot --eval-n 1200 --nw-n 300 --batch 8
```

Ini menghasilkan baris `B4_gpt2_zero_shot` yang jadi patokan batas minimal: model hasil latih kita harus bisa mengalahkan angka di tahap ini. Pastikan `--nw-n` disetel ke `300`, karena saat kami uji hanya dengan 12 prompt, angkanya sempat menipu (0,60 vs 0,2986 saat diuji pada 300 prompt).

## Tahap 4 — Melatih Model Utama (U1: GPT-2 + LoRA)

```bash
python src/gpt2_models.py train --tier T3 --epochs 2 --batch 4 --accum 8 --lr 2e-4 --rank 8 --out u1_lora
python src/gpt2_models.py generate --adapter models/u1_lora --tag U1 --samples 15 --max-new 300 \
       --eval-n 1200 --nw-n 300 --batch 4
```

Skrip ini menyimpan adapter di `models/u1_lora/`, mencatat baris `U1` di `runs.csv`, dan menghasilkan `results/samples_U1.json`. Di GPU T4 butuh sekitar 65 menit (kalau dipaksa di CPU laptop, satu epoch tidak selesai dalam waktu wajar karena cuma jalan ~0,11 batch/detik).

Di awal training, cek log `trainable params: 1,032,192 || trainable%: 0.8226` untuk memastikan hanya bobot LoRA yang dilatih. Setelah selesai, tes ulang pemuatan model untuk memastikan filenya tidak korup:

```bash
python src/inference.py --selftest --adapter models/u1_lora --max-new 40
```

## Tahap 5 — Eksperimen Putaran Kedua (Ubah Satu Variabel per Percobaan)

```bash
# (a) Uji konteks lebih panjang (512 token)
python src/prepare_data.py --only-gpt2 --ctx 512 --tgt 128 --stride 128
python src/gpt2_models.py train --win T3_gpt2_c512.npz --epochs 2 --batch 2 --accum 16 --out u1_lora_c512
python src/gpt2_models.py generate --adapter models/u1_lora_c512 --tag U1_c512 --samples 5 --max-new 400

# (b) Naikkan rank LoRA ke 16
python src/gpt2_models.py train --tier T3 --epochs 2 --batch 4 --accum 8 --rank 16 --out u1_lora_r16
python src/gpt2_models.py generate --adapter models/u1_lora_r16 --tag U1_r16 --samples 5 --max-new 300

# (d) Pengaruh setting sampling (temperature) pada model terpilih
for t in 0.7 1.0 1.2; do python src/gpt2_models.py generate --adapter models/u1_lora --tag U1_T$RANDOM \
    --temperature $t --eval-n 0 --nw-n 0; done

# Uji kestabilan dengan 3 seed acak berbeda
for s in 1 2 3; do python src/gpt2_models.py generate --adapter models/u1_lora --tag U1_seed$s \
    --seed $s --samples 5 --max-new 300 --eval-n 0 --nw-n 0; done
```

Aturannya, cukup ubah satu parameter di tiap percobaan supaya jelas variabel mana yang memengaruhi hasil. Semua percobaan tercatat di `runs.csv`, dan pemilihan model final diputuskan berdasarkan keseimbangan seluruh kriteria (bukan sekadar mengambil satu angka yang paling tinggi).

## Tahap 6 — Evaluasi & Penyiapan Lembar Penilaian Manusia

```bash
python src/measure_nw.py --n 300        # samakan protokol akurasi B1-B3 dengan model GPT-2
python src/make_comparison.py           # buat tabel perbandingan di results/comparison.csv & COMPARISON.md
python src/error_analysis.py            # kumpulkan 5 sampel terbaik/terburuk di results/error_analysis.md
python src/make_rubrik.py               # buat lembar rubrik penilaian di results/rubrik.md
```

Untuk penilaian manusia, `results/rubrik.md` diisi terpisah oleh dua orang penilai (5 aspek, skala 1–5). Setelah selesai, hasilnya dimasukkan ke `results/rubrik.json` sesuai format `rubrik_schema.json` (mengisi `champion_mean`, `baseline_mean`, dan `selisih_penilai`). Selisih skor antar dua penilai ikut dilaporkan apa adanya di laporan.

## Tahap 7 — Pemeriksaan Akhir & Regenerasi Notebook

```bash
python src/code_version.py
python src/verdict.py --champion U1     # cek apakah U1 lolos semua kriteria model terbaik
python src/cross_check.py               # pastikan angka metrics.csv cocok dengan runs.csv
python src/check_ready.py               # jalankan 26 pengecekan kelengkapan file
python src/make_report_nb.py            # perbarui notebooks/01_pipeline_and_model.ipynb
python src/make_colab.py                # perbarui colab/TA_NLP_01_data_model.ipynb
```

Sebelum angka-angka dikutip ke laporan, pastikan hasil `cross_check.py` menunjukkan 0 masalah, `check_ready.py` lolos 26/26, dan cek status kriteria di `verdict.py` (kriteria yang belum diukur otomatis akan tertulis `belum terukur`).

## Catatan Masalah yang Pernah Terjadi (Troubleshooting)

| Masalah yang Muncul | Penyebabnya | Solusi yang Kami Terapkan |
| --- | --- | --- |
| Akurasi LSTM/GRU mentok di 0,0950 dan loss tidak mau turun | Model kolaps menebak `<OOV>` terus karena hanya diberi 1 target kata per jendela | Ubah target menjadi per-posisi (60 target per jendela); cek pakai `diag_nw.py` |
| Laptop kehabisan RAM saat melatih LSTM/GRU | Ukuran tensor logit `(batch, 60, 15000)` terlalu besar | Ukuran batch dibatasi otomatis di `train_baselines.py` |
| Error `Unrecognized filesystem type in URI` saat baca parquet | Library `datasets` gagal membaca URL S3 secara langsung | Gunakan `fsspec.open` seperti yang sudah diterapkan di `_eda.py` |
| Soal prompt evaluasi berubah-ubah tiap skrip dijalankan | `prepare_data.py` menimpa ulang file `prompts.json` | File `prompts.json` dikunci secara default; hanya tertimpa kalau pakai `--force-prompts` |
| Parameter `--seed` tidak mengubah teks keluaran model | Fungsi `generation()` belum menyetel ulang seed sebelum generate | Sudah diperbaiki dengan memanggil `set_seed(args.seed)` di awal fungsi |
| Training di CPU memakan waktu lebih dari 45 menit | Kecepatan GPT-2 di CPU hanya ~0,11 batch/detik | Batasi dengan `--max-micro` untuk tes singkat, atau jalankan training penuh di GPU Colab |
