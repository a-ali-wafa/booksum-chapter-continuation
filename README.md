# Chapter Continuation pada Dataset BookSum — GPT-2 + LoRA

Proyek NLP: model bahasa autoregresif yang **melanjutkan bab novel**. Dataset yang dipakai adalah
[`kmfoda/booksum`](https://huggingface.co/datasets/kmfoda/booksum) — korpus bab novel lengkap beserta
ringkasannya. Arah pekerjaan ini adalah **generasi teks** (konteks masuk, prosa panjang keluar), bukan
perangkuman; pasangan arah berlawanan dari dataset yang sama dikerjakan kelompok lain.

Seluruh angka di dokumen ini dihasilkan oleh skrip di repo dan bisa dibangun ulang; tidak ada angka yang
diketik manual. Sumber kebenaran: `results/metrics.csv`, `results/runs.csv`, `results/comparison.csv`.

## 1. Hasil utama

Model utama **U1 = GPT-2 small + LoRA (rank 8)** dilatih dua epoch pada tier T3 (1.200 bab, 47.961 jendela
384 token) di GPU T4, lalu dievaluasi pada test set yang tidak pernah masuk latihan.

| Model | Tokenisasi | Test loss | Perplexity | Next-word acc¹ | Distinct-1 | Self-BLEU | Latih | Inferensi 300 token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 trigram (interpolated) | word-level 15k | 8,786 | 6.543 | 0,1533 | 0,277 | 0,292 | 60 s | 2,2 s |
| B2 LSTM word-level² | word-level 15k | 6,159 | 473,0 | 0,0400 | 0,413 | 0,100 | 398 s | 5,5 s |
| B3 GRU word-level² | word-level 15k | 5,992 | 400,2 | 0,0700 | 0,394 | 0,135 | 465 s | 18,1 s |
| B4 GPT-2 small zero-shot | BPE | 4,028 | 56,15 | 0,2986 | – | – | 0 (tanpa latih) | – |
| **U1 GPT-2 small + LoRA** | BPE | **3,5315** | **34,17** | **0,3125** | **0,590** | **5,9e-6** | 3.865 s | 6,3 s |
| U1_c512 (konteks 512+128) | BPE | 3,5176 | 33,71 | 0,3579 | 0,606 | 2,8e-6 | 6.393 s | 4,4 s |
| U1_r16 (rank 16) | BPE | 3,5069 | 33,34 | 0,2986 | 0,647 | 3,1e-6 | 3.908 s | 6,2 s |

¹ protokol sama untuk semua model: 40 kata pertama bab dijadikan konteks, kata ke-41 ditebak, lalu
dibandingkan dengan normalisasi tingkat kata (`src/measure_nw.py` untuk B1–B3, `next_word_acc` untuk BPE).
² B2/B3 diukur pada tier T1 (run CPU); pengulangan pada T2 sedang berjalan dan tabel ini diperbarui otomatis.

**Kesimpulan terukur.** U1 melewati penanda batas B4 pada kedua metrik yang sebanding: perplexity BPE turun
56,15 → 34,17 (−39%) dan akurasi kata naik 0,2986 → 0,3125 pada jumlah sampel yang sama. Varian rank 16
memberi validation loss terbaik (3,4128) tetapi akurasinya berhenti di angka B4; varian konteks 512 memberi
akurasi terbaik (0,3579) tetapi keluarannya lebih pendek (dua dari lima sampel berhenti sebelum 200 kata)
sehingga tidak lolos kriteria "mampu menulis panjang". Model utama dipilih **U1 rank 8** atas dasar
keseluruhan kriteria, bukan satu kolom terbaik.

## 2. Struktur repositori

```
src/
  prepare_data.py     korpus: cleaning, split per book_id, tier T1/T2/T3, jendela, prompt evaluasi
  common.py           pencatatan runs.csv & metrics.csv; distinct-n, self-BLEU, seed
  train_baselines.py  B1 trigram, B2 LSTM, B3 GRU (word-level)
  gpt2_models.py      B4 zero-shot; U1 train/generate/nextword (LoRA via peft)
  inference.py        kontrak pemuatan checkpoint untuk antarmuka (load_model, load_rnn, generate)
  measure_nw.py       menyamakan protokol next-word B1–B3 dengan BPE (40 kata)
  error_analysis.py   lima keluaran terbaik/terburuk dengan kutipan asli + rekap kategori kegagalan
  make_rubrik.py      lembar penilaian manusia (5 aspek x 2 penilai) + format hasil
  make_comparison.py  results/comparison.csv + COMPARISON.md
  verdict.py          putusan model utama terhadap enam kriteria "model terbaik"
  cross_check.py      bukti setiap angka metrics.csv bisa ditrace ke runs.csv
  check_ready.py      audit 26 cek kelengkapan bagian data & model, dibaca langsung dari disk
  code_version.py     penanda versi kode (commit git / hash src) + versi pustaka
  make_report_nb.py   notebooks/01_pipeline_and_model.ipynb
  make_colab.py       colab/TA_NLP_01_data_model.ipynb (kode src ditanam, byte-identik)
  watchdog.py         penjaga ETA latihan + rantai pasca-proses (dipakai saat run CPU panjang)
  final_steps.py      penyamaran sampel B4 + kunci tabel + audit (dipakai setelah run GPU)
data/                 korpus, jendela, stats.json, prompts.json, README.md (skema & aturan split)
models/               checkpoint recurrent + adapter LoRA (u1_lora, u1_lora_c512, u1_lora_r16)
results/              tabel, sampel keluaran, verdict, error analysis, rubrik, log eksekusi
docs/                 EKSEKUSI.md — urutan menjalankan dari atas ke bawah
notebooks/, colab/    dua notebook jalan (dihasilkan dari src/, bisa dibangun ulang)
logs/                 log eksekusi mentah
```

Berkas besar (`cache/`, `data/corpus/`, `data/windows/`, `models/`, `logs/`) dikecualikan dari git dan
dibangun ulang dengan satu perintah; `data/prompts.json` dan `data/stats.json` ikut dilacak karena
menentukan evaluasi. Checkpoint model (`models/u1_lora*`, ±27 MB) sengaja tidak diunggah ke repo karena
bisa dibangun ulang lewat Tahap 4; arsipnya disimpan di Drive bersama `results/`.

## 3. Menjalankan

Lingkungan: Python 3.13, `torch`, `transformers`, `peft`, `datasets`, `numpy`, `pandas`.

```bash
pip install torch transformers peft datasets numpy pandas
python src/prepare_data.py            # ±8 menit; unduh dataset lalu tulis korpus, tier, jendela
python src/train_baselines.py --model trigram --tier T2
python src/train_baselines.py --model lstm --tier T2 --epochs 3
python src/train_baselines.py --model gru  --tier T2 --epochs 3
python src/gpt2_models.py zero-shot --eval-n 1200 --nw-n 300 --batch 8
python src/gpt2_models.py train --tier T3 --epochs 2 --batch 4 --accum 8 --lr 2e-4 --rank 8 --out u1_lora
python src/gpt2_models.py generate --adapter models/u1_lora --tag U1 --samples 15 --max-new 300 \
       --eval-n 1200 --nw-n 300 --batch 4
python src/measure_nw.py --n 300
python src/make_comparison.py && python src/error_analysis.py && python src/make_rubrik.py
python src/code_version.py && python src/verdict.py --champion U1
python src/cross_check.py && python src/check_ready.py
```

Latihan U1 di CPU laptop tidak selesai dalam satu epoch (0,11 batch/s → ±160 menit), jadi jalur GPU
dipakai untuk angka final. Notebook `colab/TA_NLP_01_data_model.ipynb` membungkus urutan yang sama untuk
runtime T4, termasuk iterasi putaran kedua (satu variabel per percobaan) dan uji stabilitas tiga seed.
Urutan lengkap, gerbang harian, dan cara memverifikasi ada di [docs/EKSEKUSI.md](docs/EKSEKUSI.md).

## 4. Metode yang perlu diketahui sebelum membaca angka

**Split per buku.** Pembagian train/val/test ditentukan oleh `book_id`, bukan per baris: 12% buku ke test,
8% ke val, sisanya train (seed 42). Hasil: train 9.915 baris/5.971 buku, val 1.054/596, test 1.422/895,
**nol buku lintas split**. Tanpa aturan ini model bisa menghafal gaya satu buku dan angkanya menipu.

**Perplexity lintas tokenisasi tidak dibandingkan mentah.** Vocab word-level 15.000 kata dan BPE GPT-2
50.257 subword memprediksi unit berbeda; 10,92% kata pada data uji bahkan di luar vocab word-level.
Yang disandingkan lintas model hanya: next-word accuracy tingkat kata (protokol 40 kata), metrik repetisi
(distinct-n, self-BLEU), waktu, dan penilaian manusia.

**Satu bab tidak muat dalam satu jendela.** Median bab 2.944 kata, jendela model 384 token, sehingga
kelanjutan 300–500 token dihasilkan bertahap dan titik di mana model kehilangan jejak dicatat sebagai
temuan, bukan disembunyikan.

**Prompt evaluasi dikunci.** `data/prompts.json` (15 seed dari test set) tidak ditimpa oleh pemanggilan
berikutnya kecuali dengan `--force-prompts`, supaya semua model dinilai pada contoh yang sama.

## 5. Verifikasi dan kualitas

Empat gerbang dijalankan otomatis dan hasilnya tercatat di repo:

| Gerbang | Perintah | Status saat ini |
| --- | --- | --- |
| Angka bisa ditrace | `python src/cross_check.py` | 7/7 pasangan `metrics.csv` ↔ `runs.csv` konsisten |
| Kelengkapan artefak | `python src/check_ready.py` | 26/26 cek lolos |
| Kriteria "model terbaik" | `python src/verdict.py --champion U1` | 5/5 kriteria terukur lulus (termasuk stabilitas tiga seed: rentang distinct-1 0,042); 1 kriteria terbuka — rubrik manusia, lembar penilaiannya sudah disiapkan di `results/rubrik.md` |
| Versi kode | `python src/code_version.py` | commit + hash `src/` + versi pustaka tersimpan di `results/code_version.json` |

Keterbatasan yang diakui: satu dataset, satu bahasa (Inggris), satu model dasar 124 juta parameter,
satu seed untuk angka utama, dan waktu komputasi terbatas (7 hari, satu GPU). "Terbaik" berarti terbaik di
antara konfigurasi yang kami coba, bukan terbaik yang mungkin secara umum.

## 6. Indeks artefak

| Berkas | Isi |
| --- | --- |
| [results/COMPARISON.md](results/COMPARISON.md) | tabel model × metrik + catatan wajib + contoh keluaran |
| [results/error_analysis.md](results/error_analysis.md) | 5 terbaik / 5 terburuk dengan kutipan asli + rekap kategori |
| [results/rubrik.md](results/rubrik.md) | lembar penilaian manusia 5 aspek × 2 penilai (belum diisi) |
| [results/RUNLOG_LOKAL.md](results/RUNLOG_LOKAL.md) | kronologi eksekusi, bug yang ditemukan, dan perbaikannya |
| [results/STATUS_DAN_CARAKELANJUTAN.md](results/STATUS_DAN_CARAKELANJUTAN.md) | status terakhir + cara melanjutkan di mesin lain |
| [data/README.md](data/README.md) | skema berkas data, statistik, aturan split |
| [notebooks/01_pipeline_and_model.ipynb](notebooks/01_pipeline_and_model.ipynb) | jalur data + model sebagai notebook |
| [colab/TA_NLP_01_data_model.ipynb](colab/TA_NLP_01_data_model.ipynb) | jalur eksekusi GPU, kode `src/` tertanam |

## 7. Lisensi dan penggunaan data

Kode proyek ini bebas dipakai untuk keperluan pembelajaran. Dataset BookSum berlisensi BSD-3-Clause untuk
kode penyertanya dengan catatan legal: teks bab berasal dari domain publik dan korpus disediakan untuk
keperluan riset, tanpa jaminan. Teks keluaran model adalah hasil generasi statistik dari korpus tersebut dan
tidak dimaksudkan sebagai karya penulis asli.
