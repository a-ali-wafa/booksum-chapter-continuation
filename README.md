# TA NLP Kelompok 2A — Chapter Continuation pada BookSum

Proyek: **text generation** (melanjutkan bab novel) pada dataset https://huggingface.co/datasets/kmfoda/booksum
— dataset yang sama dipakai Kelompok 2B untuk summarization. Acuan kerja: `RENCANA_KERJA_TA_NLP.md`.

## Struktur

```
src/prepare_data.py     data: cleaning, split per book_id, jendela T1/T2/T3, prompt evaluasi
src/train_baselines.py  B1 trigram, B2 LSTM word-level, B3 GRU word-level
src/gpt2_models.py      B4 GPT-2 zero-shot, U1 GPT-2+LoRA (train / generate / next-word acc)
src/common.py           pencatatan runs.csv & metrics.csv, metrik distinct-n dan self-BLEU
src/measure_nw.py       samakan protokol next-word B1-B3 dengan B4/U1 (40 kata konteks)
src/make_comparison.py  results/comparison.csv + COMPARISON.md (tabel model x metrik)
src/verdict.py          putusan model juara dari aturan, bukan selera
src/check_ready.py      audit kelengkapan bagian data & model langsung dari disk
src/cross_check.py      bukti metrics.csv bisa ditrace ke runs.csv (definition of done)
src/code_version.py     versi kode + pustaka di balik tiap angka (results/code_version.json)
src/watchdog.py         penjaga ETA latihan LoRA + rantai pasca-proses otomatis
src/final_steps.py      penyetaraan sampel B4 (n=300) + kunci tabel + audit akhir
src/make_report_nb.py   notebooks/01_pipeline_and_model.ipynb dari artefak nyata
src/make_colab.py       menghasilkan notebook Colab dari skrip di atas (kode lokal = kode final)
src/_eda.py, _eda2.py   perhitungan statistik mentah dataset (dipakai untuk menulis Bagian Data)
colab/TA_NLP_01_data_model.ipynb   jalur eksekusi final (GPU T4)
data/                   korpus + jendela + stats.json (lihat data/README.md)
models/                 checkpoint (LSTM/GRU word-level, adapter LoRA)
results/                metrics.csv, runs.csv, comparison.csv, COMPARISON.md, samples_*.json, code_version.json
logs/                   log eksekusi lokal
```

## Yang sudah dijalankan di laptop (CPU, 25 November 2026)

Pipeline data lengkap: 12.515 baris mentah → 12.391 bab lolos saringan, 7.462 buku, split per buku
train 9.915 / val 1.054 / test 1.422 dengan **nol buku lintas split**, 15.000 token word-level,
15 prompt evaluasi dari test set. Detail dan jumlah jendela per tier ada di `data/README.md`.

| Model | Konfigurasi lokal | test loss | perplexity | next-word acc | distinct-1 | self-BLEU | waktu latih |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 trigram | T2, lambda 0.15/0.35/0.5 | 8,786 | 6.543 | 0,1447 | 0,302 | 0,295 | 95 s |
| B2 LSTM (v2) | T1, 3 epoch, supervisi per posisi | 6,159 | 473,0 | 0,1205 | 0,413 | 0,100 | 398 s |
| B3 GRU (v2) | T1, 3 epoch, supervisi per posisi | 5,992 | 400,2 | 0,1208 | 0,394 | 0,135 | 465 s |
| B4 GPT-2 zero-shot | 100 jendela uji BPE | 4,157 | **63,9** (BPE) | **0,60** (n=12) | - | - | 0 (tanpa latih) |
| U1 GPT-2 + LoRA | T1, 1 epoch dibatasi 700 mikro-batch | menunggu hasil run ini | | | | | ±105 menit di CPU |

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

Temuan yang sudah sah: setelah supervisi diperbaiki, **GRU memberi loss dan perplexity terbaik di antara
model recurrent** (5,992 / 400,2) dengan akurasi kata setara LSTM (0,1208 vs 0,1205), tetapi keduanya masih
di bawah trigram (0,1447) — dengan hanya 9.051 jendela word-level di tier T1, model recurrent belum punya
bahan yang cukup. GPT-2 zero-shot unggul jauh pada akurasi kata (0,60 vs 0,12); sebagian selisih itu berasal
dari kosakata terbuka model recurrent (10,9% kata uji adalah `<OOV>`), sisanya dari kapasitas model.

## Dari mana angka ini bisa ditrace

`results/runs.csv` menyimpan konfigurasi tiap percobaan, dan `results/code_version.json` menyimpan versi kode
yang memproduksinya — `python src/code_version.py` mencatat hash commit git (fallback: sha256 isi `src/`),
versi pustaka (python, numpy, pandas, torch, transformers, peft, datasets), perangkat yang dipakai, dan
stempel `data/stats.json`. Folder ini sudah jadi repositori git (`.gitignore` mengecualikan `cache/`,
`data/corpus/`, `data/windows/`, `models/`, `logs/` karena semuanya bisa dibangun ulang dari kode).
Perintah yang sama dijalankan otomatis pada Langkah 6 notebook Colab, jadi angka final dari T4 juga punya
penanda versi kode.

## Cara menjalankan final di Colab

1. Buka `colab/TA_NLP_01_data_model.ipynb` di Google Colab.
2. `Runtime → Change runtime type → T4 GPU` (disarankan mount Drive lewat sel di notebook).
3. Jalankan sel berurutan: pasang pustaka → tulis skrip (isi tertanam di notebook, identik dengan `src/`) →
   Langkah 1 data → Langkah 2 baseline → Langkah 3 B4 zero-shot → Langkah 4 U1 (LoRA) + generasi sampel →
   Langkah 5 iterasi putaran kedua (satu variabel per percobaan) → Langkah 6 samakan protokol next-word,
   catat versi kode, susun tabel, putuskan juara, audit → Langkah 7 tabel + arsip Drive/zip.
4. Notebook dihasilkan oleh `python src/make_colab.py`, jadi kalau `src/*.py` diubah, regenerasi notebook
   sebelum diunggah.

Perkiraan waktu pada T4: data ±8 menit, baseline ±15 menit, B4 ±10 menit, U1 (T3, 2 epoch) 60–90 menit.

## Kontrak checkpoint untuk UI (gerbang hari ke-3)

`src/inference.py` adalah satu-satunya jalur pemuatan model yang dipakai UI, supaya tidak ada
adu versi antara hasil laporan dan hasil demo:

```python
from inference import load_model, generate
model, tok = load_model("models/u1_lora")        # gpt2 + adapter LoRA; kosongkan untuk B4 zero-shot
r = generate(model, tok, prompt, max_new=300, temperature=1.0, top_p=0.92, seed=42)
# r = {"text": ..., "n_tokens": ..., "sec": ..., "tok_per_sec": ...}
```

Isi folder adapter yang dijamin oleh `gpt2_models.py train`: `adapter_config.json`,
`adapter_model.safetensors`, `tokenizer*`, dan `train_config.json` (tier, epoch terbaik, val loss, ctx,
perangkat). Model dasar tidak pernah disalin. Uji muat dari terminal:
`python src/inference.py --selftest --adapter models/u1_lora_cpu --max-new 40`.
Untuk B2/B3 word-level, checkpoint-nya `models/{lstm,gru}_word.pt` dengan kunci `state` dan `cfg`
(ukuran vocab, emb, hidden, layers, ctx) — generator UI tinggal memanggil argmax lalu memetakan id ke kata.

## Sisa pekerjaan sesuai rencana

Evaluasi manusia (rubrik 5 aspek, 10–15 prompt, dua penilai), analisis error 5 terbaik / 5 terburuk,
grid sampling pada model final, UI Streamlit, video demo, dan penulisan laporan. Bagian data dan model
sudah punya jalur yang terbukti jalan; yang belum diuji hanya kapasitas GPU-nya, bukan koreksinya.
