# Urutan Eksekusi dari Atas ke Bawah

Dokumen ini membuat proyek bisa dijalankan orang lain tanpa membaca kode lebih dulu. Setiap tahap
menyebutkan perintah, keluaran, perkiraan waktu, dan cara memastikan tahap itu benar sebelum lanjut.

## Tahap 0 — Lingkungan

```bash
python -c "import torch, transformers, peft, datasets, pandas, numpy; \
print(torch.__version__, transformers.__version__, peft.__version__)"
```

Perangkat apa pun cukup; GPU hanya wajib untuk latihan U1. Versi yang dipakai menghasilkan angka di
`results/` tercatat di `results/code_version.json`.

## Tahap 1 — Data

```bash
python src/prepare_data.py
```

Keluaran: `data/corpus/` (train/val/test + tier T1/T2/T3 + `vocab.json`), `data/windows/` (jendela
word-level dan transformer), `data/stats.json`, `data/prompts.json`. Waktu ±8 menit termasuk unduh
parquet 157 MB.

Verifikasi: `python src/check_ready.py` — cek `split per buku tanpa bocor`, `tier T1/T2/T3 ada`,
`jendela transformer ada`, `prompt evaluasi dari test set`. Angka yang harus muncul: 12.391 baris lolos
saringan, 7.462 buku, `books_leaking_across_split = 0`, vocab 15.000, OOV uji 10,92%.

## Tahap 2 — Baseline word-level

```bash
python src/train_baselines.py --model trigram --tier T2
python src/train_baselines.py --model lstm --tier T2 --epochs 3
python src/train_baselines.py --model gru  --tier T2 --epochs 3
```

Keluaran: `models/{lstm,gru}_word.pt`, `results/samples_B*.json`, dua baris baru di `metrics.csv` dan
`runs.csv`. Waktu: trigram ±1 menit; recurrent ±45 menit per model di CPU, ±8 menit di T4.

Verifikasi: `python src/diag_nw.py` tidak boleh lagi melaporkan "prediksi `<OOV>` 100%" — itulah bug yang
membuat hasil versi pertama tidak sah dan memaksa supervisi diubah menjadi per posisi.

## Tahap 3 — Penanda batas (GPT-2 tanpa latih)

```bash
python src/gpt2_models.py zero-shot --eval-n 1200 --nw-n 300 --batch 8
```

Keluaran: baris `B4_gpt2_zero_shot` (test loss, perplexity BPE, akurasi 40 kata). Ini ambang yang harus
dilewati model utama. Verifikasi: `nw-n` harus 300 — angka yang diukur dari 12 prompt terbukti menyesatkan
(0,60 vs 0,2986 pada 300 prompt).

## Tahap 4 — Model utama U1

```bash
python src/gpt2_models.py train --tier T3 --epochs 2 --batch 4 --accum 8 --lr 2e-4 --rank 8 --out u1_lora
python src/gpt2_models.py generate --adapter models/u1_lora --tag U1 --samples 15 --max-new 300 \
       --eval-n 1200 --nw-n 300 --batch 4
```

Keluaran: `models/u1_lora/` (adapter + tokenizer + `train_config.json`), baris `U1` di `runs.csv`,
`results/samples_U1.json`. Waktu: ±65 menit di T4; di CPU tidak selesai satu epoch (0,11 batch/s).

Verifikasi: heartbeat mencetak `trainable params: 1,032,192 || trainable%: 0.8226` — bukti hanya LoRA yang
berubah. Muat ulang lewat jalur antarmuka untuk memastikan checkpoint tidak rusak:
`python src/inference.py --selftest --adapter models/u1_lora --max-new 40`.

## Tahap 5 — Iterasi putaran kedua (satu variabel per percobaan)

```bash
# (a) konteks 512 token
python src/prepare_data.py --only-gpt2 --ctx 512 --tgt 128 --stride 128
python src/gpt2_models.py train --win T3_gpt2_c512.npz --epochs 2 --batch 2 --accum 16 --out u1_lora_c512
python src/gpt2_models.py generate --adapter models/u1_lora_c512 --tag U1_c512 --samples 5 --max-new 400

# (b) rank 16
python src/gpt2_models.py train --tier T3 --epochs 2 --batch 4 --accum 8 --rank 16 --out u1_lora_r16
python src/gpt2_models.py generate --adapter models/u1_lora_r16 --tag U1_r16 --samples 5 --max-new 300

# (d) grid sampling pada model final
for t in 0.7 1.0 1.2; do python src/gpt2_models.py generate --adapter models/u1_lora --tag U1_T$RANDOM \
    --temperature $t --eval-n 0 --nw-n 0; done

# stabilitas tiga seed
for s in 1 2 3; do python src/gpt2_models.py generate --adapter models/u1_lora --tag U1_seed$s \
    --seed $s --samples 5 --max-new 300 --eval-n 0 --nw-n 0; done
```

Aturan: satu perubahan per percobaan, dan setiap percobaan tercatat di `runs.csv`. Keputusan model final
ditulis di catatan `runs.csv`, bukan dipilih dari kolom paling cantik.

## Tahap 6 — Evaluasi dan lembar penilaian

```bash
python src/measure_nw.py --n 300        # samakan protokol akurasi B1-B3 dengan BPE
python src/make_comparison.py           # results/comparison.csv + COMPARISON.md
python src/error_analysis.py            # results/error_analysis.md (5 terbaik / 5 terburuk)
python src/make_rubrik.py               # results/rubrik.md + rubrik_schema.json
```

`rubrik.md` diisi dua penilai secara terpisah (5 aspek, skala 1-5). Hasilnya disimpan sebagai
`results/rubrik.json` dengan kolom `champion_mean`, `baseline_mean`, dan `selisih_penilai`; selisih antar
penilai dilaporkan apa adanya, tidak dirata-ratakan diam-diam.

## Tahap 7 — Putusan dan gerbang kualitas

```bash
python src/code_version.py
python src/verdict.py --champion U1     # enam kriteria "model terbaik"
python src/cross_check.py               # metrics.csv harus bisa ditrace ke runs.csv
python src/check_ready.py               # 26 cek kelengkapan
python src/make_report_nb.py            # notebooks/01_pipeline_and_model.ipynb
python src/make_colab.py                # colab/TA_NLP_01_data_model.ipynb
```

Gerbang yang harus hijau sebelum angka dikutip ke laporan: `cross_check` 0 bermasalah, `check_ready`
26/26, dan `verdict` tidak menyatakan "lulus" pada kriteria yang sebenarnya belum terukur (status
`belum terukur` ditulis terang).

## Troubleshooting yang sudah pernah terjadi

| Gejala | Penyebab | Tindakan |
| --- | --- | --- |
| Akurasi recurrent persis 0,0950 dan loss tidak turun | model kolaps ke token `<OOV>` karena hanya satu target per jendela | pakai supervisi per posisi (sudah di kode); jalankan `diag_nw.py` untuk memastikan |
| CPU kehabisan memori saat latih recurrent | tensor logit `(batch, 60, 15000)` | ukuran batch dibatasi otomatis di `train_baselines.py` |
| `Unrecognized filesystem type in URI` saat baca parquet | `datasets` menerjemahkan URL S3 | baca lewat `fsspec.open` (sudah diterapkan di `_eda.py`) |
| Nama prompt berubah antar percobaan | `prepare_data.py` menimpa `prompts.json` | sekarang dikunci; pakai `--force-prompts` hanya bila memang ingin ganti set |
| `--seed` tidak mengubah keluaran | `generation()` tidak menyetel seed | sudah diperbaiki; bila memakai salinan lama, tambal seperti di Catatan Colab |
| Latihan CPU lebih dari 45 menit per tahap | throughput GPT-2 di CPU 0,11 batch/s | batasi dengan `--max-micro`, atau pindahkan ke GPU; jangan kurangi model |
