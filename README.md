# TA NLP Kelompok 2A — Chapter Continuation pada BookSum

Proyek: **text generation** (melanjutkan bab novel) pada dataset https://huggingface.co/datasets/kmfoda/booksum
— dataset yang sama dipakai Kelompok 2B untuk summarization. Acuan kerja: `RENCANA_KERJA_TA_NLP.md`.

## Struktur

```
src/prepare_data.py     data: cleaning, split per book_id, jendela T1/T2/T3, prompt evaluasi
src/train_baselines.py  B1 trigram, B2 LSTM word-level, B3 GRU word-level
src/gpt2_models.py      B4 GPT-2 zero-shot, U1 GPT-2+LoRA (train / generate / next-word acc)
src/common.py           pencatatan runs.csv & metrics.csv, metrik distinct-n dan self-BLEU
src/make_colab.py       menghasilkan notebook Colab dari skrip di atas (kode lokal = kode final)
src/_eda.py, _eda2.py   perhitungan statistik mentah dataset (dipakai untuk menulis Bagian Data)
colab/TA_NLP_01_data_model.ipynb   jalur eksekusi final (GPU T4)
data/                   korpus + jendela + stats.json (lihat data/README.md)
models/                 checkpoint (LSTM/GRU word-level, adapter LoRA)
results/                metrics.csv, runs.csv, samples_*.json
logs/                   log eksekusi lokal
```

## Yang sudah dijalankan di laptop (CPU, 25 November 2026)

Pipeline data lengkap: 12.515 baris mentah → 12.391 bab lolos saringan, 7.462 buku, split per buku
train 9.915 / val 1.054 / test 1.422 dengan **nol buku lintas split**, 15.000 token word-level,
15 prompt evaluasi dari test set. Detail dan jumlah jendela per tier ada di `data/README.md`.

| Model | Konfigurasi lokal | test loss | perplexity | next-word acc | distinct-1 | self-BLEU | waktu latih |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 trigram | T2, lambda 0.15/0.35/0.5 | 8,786 | 6.543 | 0,1447 | 0,302 | 0,295 | 95 s |
| B2 LSTM | T1, 2 epoch (supervisi lama) | 6,429 | 619,4 | 0,0950 | 0,407 | 0,177 | 171 s |
| B3 GRU | T1, 2 epoch (supervisi lama) | 6,415 | 611,1 | 0,0950 | 0,370 | 0,172 | 63 s |
| B4 GPT-2 zero-shot | 100 jendela uji BPE | 4,157 | **63,9** (BPE) | **0,60** | - | - | 0 (tanpa latih) |

Dua hal yang perlu dibaca sebelum angka ini dipakai di laporan:

1. **Angka B2/B3 baris di atas berasal dari supervisi lama dan sudah dinyatakan tidak sah.**
   `src/diag_nw.py` membuktikan 100% prediksi LSTM dan GRU jatuh ke token `<OOV>` sehingga akurasinya persis
   sama dengan lantai "selalu tebak OOV" (0,095). Penyebabnya: hanya satu target per jendela (9.051 sampel
   untuk softmax 15.000 kelas). Sekarang model recurrent dilatih **per posisi** (satu jendela 60 kata =
   60 target; 543.060 posisi per epoch) dengan batas ukuran batch otomatis supaya tensor logit
   `(batch, 60, 15000)` tidak membuat CPU kehabisan memori. Baris lama disimpan di `results/archive_v1/`.
2. **Perplexity word-level dan BPE tidak sebanding langsung.** Vocab 15.000 kata dan BPE 50.257 subword
   memprediksi unit berbeda; pembanding yang sepadan adalah next-word accuracy tingkat kata dan rubrik
   manusia. Karena itu tabel `results/comparison.csv` selalu membawa kolom tokenisasi.

Temuan sementara yang sudah sah: GRU mencapai loss dan akurasi setara LSTM dengan waktu latih sekitar
sepertiganya (63 s vs 171 s), dan GPT-2 zero-shot unggul jauh atas keduanya pada akurasi kata (0,60 vs
0,095) — sebagian dari selisih itu berasal dari kosakata terbuka model recurrent (10,9% kata uji adalah
`<OOV>`).

## Cara menjalankan final di Colab

1. Buka `colab/TA_NLP_01_data_model.ipynb` di Google Colab.
2. `Runtime → Change runtime type → T4 GPU` (disarankan mount Drive lewat sel di notebook).
3. Jalankan sel berurutan: pasang pustaka → tulis skrip (isi tertanam di notebook, identik dengan `src/`) →
   Langkah 1 data → Langkah 2 baseline → Langkah 3 B4 zero-shot → Langkah 4 U1 (LoRA) → Langkah 5 iterasi
   putaran kedua → Langkah 6 tabel hasil, arsip Drive/zip.
4. Notebook dihasilkan oleh `python src/make_colab.py`, jadi kalau `src/*.py` diubah, regenerasi notebook
   sebelum diunggah.

Perkiraan waktu pada T4: data ±8 menit, baseline ±15 menit, B4 ±10 menit, U1 (T3, 2 epoch) 60–90 menit.

## Sisa pekerjaan sesuai rencana

Evaluasi manusia (rubrik 5 aspek, 10–15 prompt, dua penilai), analisis error 5 terbaik / 5 terburuk,
grid sampling pada model final, UI Streamlit, video demo, dan penulisan laporan. Bagian data dan model
sudah punya jalur yang terbukti jalan; yang belum diuji hanya kapasitas GPU-nya, bukan koreksinya.
