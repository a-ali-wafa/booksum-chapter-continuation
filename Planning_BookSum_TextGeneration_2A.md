# Planning & Opsi Arah Pengerjaan — BookSum untuk Text Generation

**Kelompok:** Offering Internasional, Kelompok 2A (Tim 3)
**Dataset:** BookSum — https://huggingface.co/datasets/kmfoda/booksum
**Pengaplikasian NLP yang dipilih:** Text Generation
**Kelompok partner (dataset sama, arah berbeda):** Kelompok 2B (Tim 4) — Summarization
**Status dokumen:** planning kerja + daftar opsi arah, dipakai sebagai acuan sebelum eksekusi
**Terkait:** `TA_NLP_Proposal_BookSum_TextGeneration_2A.md` (proposal)

---

## 1. Ringkasan Keputusan

BookSum dibangun dan dipublikasikan sebagai korpus *long-form narrative summarization*: dokumen sumbernya bab dan buku, targetnya ringkasan tulisan manusia. Semua baseline di paper aslinya (Kryściński dkk., 2021) bergerak ke arah kompresi, dan model-model yang hari ini tercantum di halaman dataset juga bertag summarization (`cnicu/t5-small-booksum`, `pszemraj/led-base-book-summary`, `pszemraj/led-large-book-summary`, `pszemraj/long-t5-tglobal-base-16384-book-summary`). Karena itu arah generasi kami tidak menabrak pekerjaan 2B: kami memakai pasangan kolom yang sama dengan arah pemetaan dibalik, ditambah tugas kelanjutan teks yang tidak punya padanannya di pipeline perangkuman.

Arah yang kami rekomendasikan adalah **O1 — Next-Chapter / Chapter Continuation Generation** sebagai tugas inti, dengan **O3 — Summary-Conditioned Chapter Generation** sebagai varian berkondisi (ablation yang sekaligus membuktikan model memakai konteks), dan **O6** sebagai fallback kalau komputasi atau waktu tidak mencukupi. Opsi O2, O4, dan O5 tetap kami dokumentasikan supaya kelompok bisa menaikkan cakupan kalau O1 selesai lebih cepat.

## 2. Batas Tegas: Text Generation ≠ Summarization

Yang membedakan kami bukan label, tapi tiga hal teknis: arah fungsi, bentuk keluaran, dan cara evaluasinya.

| Aspek | Kelompok 2B (Summarization) | Kelompok 2A (Text Generation) |
| --- | --- | --- |
| Pemetaan yang dipelajari | `chapter` (panjang) → `summary` (pendek) | `prefix` / `summary` (kondisi) → `chapter` (panjang) |
| Keluaran | Ringkas, lebih pendek dari input, satu rujukan "benar" | Panjang, banyak keluaran valid, tidak ada satu rujukan benar |
| Panjang keluaran | ratusan token | ribuan token / satu bab penuh |
| Metrik utama | ROUGE-1/2/L, BERTScore terhadap ringkasan manusia | Perplexity, distinct-n, self-BLEU, koherensi & konsistensi lewat rubrik manusia |
| Kegagalan khas | Ringkasan tidak menutupi poin penting | Degenerasi/pengulangan, plot dan tokoh tidak konsisten, keluaran tidak nyambung dengan kondisi |
| Sifat evaluasi | Bisa hampir sepenuhnya otomatis | Otomatis hanya pendukung; manusia penentu |

Konsekuensi praktisnya: model kami harus di-decode berulang-ulang sampai ribuan token, sehingga kecepatan dan strategi sampling jadi bagian eksperimen, bukan detail teknis. Ini yang membuat proyek 2A berdiri sendiri.

## 3. Aset Data yang Bisa Dipakai untuk Generasi

Statistik terverifikasi dari halaman dataset dan API Hugging Face per 23 November 2026:

| Attribute | Nilai | Sumber |
| --- | --- | --- |
| Total baris | 12.515 | dataset card + `/size` API |
| Split | train 9.600 / validation 1.484 / test 1.431 | `/size` API |
| Jumlah kolom | 17 | `/size` API |
| Ukuran | 379 MB file asli; 157 MB parquet | `/size` API |
| Buku unik | 7.533 (`book_id`) | hasil EDA parquet, 23 Nov 2026 |
| Rata-rata baris per buku | 1,66 — mayoritas buku hanya menyumbang 1–2 baris | hasil EDA parquet |
| Sumber ringkasan (8 kelas) | shmoop 3.676, gradesaver 2.003, bookwolf 202, cliffnotes 1.805, sparknotes 1.853, pinkmonkey 1.194, novelguide 1.463, thebestnotes 319 | hasil EDA parquet |
| `is_aggregate` true | 1.959 baris (15,7%) | hasil EDA parquet |
| Panjang bab (`chapter_length`) | mean 3.834, median 2.773, min 34, maks 114.226 — **satuan kata**, bukan karakter | hasil EDA parquet |
| Panjang ringkasan (`summary_length`) | mean 364, median 271, min 2, maks 5.218 kata | hasil EDA parquet |
| Panjang teks | `chapter` sampai ±678.000 karakter; `summary_text` sampai 26.800 karakter | Dataset Viewer |
| Lisensi | BSD-3-Clause untuk kode + legal note: penggunaan hanya untuk riset, tanpa jaminan asal data | dataset card |

Dua temuan EDA yang mengubah perencanaan. **Pertama**, `chapter_length` ternyata menghitung kata, bukan karakter: teks bab terpanjang 678.000 karakter dibagi 114.226 menghasilkan 5,9 karakter per kata, cocok dengan rata-rata bahasa Inggris. Konsekuensinya, satu bab median 2.773 kata ≈ 3.400–3.900 token GPT-2, jauh di atas jendela 512 token model; generasi "satu bab penuh" harus dilakukan bertahap (multi-step continuation) dan itu masuk Fase 5 sebagai prosedur resmi, bukan kejutan. **Kedua**, 12.515 baris tersebar di 7.533 buku, jadi pasangan bab-berurutan dalam satu buku (bahan O1 lintas bab) jauh lebih sedikit daripada jumlah baris. Karena itu O1 dijalankan terutama sebagai **continuation di dalam satu bab** (prompt = bagian awal bab, target = sisa bab — bahan ini berlimpah, rata-rata 3.834 kata per baris), dengan pasangan lintas bab sebagai subset tambahan. Jumlah pasti buku dengan ≥2 baris sedang dihitung (`_eda2.py`).

Kolom yang benar-benar kami pakai dan peran masing-masing: `chapter` jadi target generasi; `summary_text` (prose ringkasan) dan `summary_analysis` (analisis per bab) jadi kondisi/konteks; `book_id` + `chapter_path` (mis. `.../03.txt` vs `.../chapters_1_to_2.txt`) dipakai menyusun urutan bab supaya konteks "bab sebelumnya" tersedia; `bid` dan `summary_id` dipakai untuk join dan pelacakan sampel; `source` dipakai sebagai lapisan analisis (kualitas ringkasan berbeda per situs); `is_aggregate` menentukan apakah sebuah baris boleh dipakai untuk tugas berkondisi ringkasan. Kolom `content` kosong (null) pada mirror ini, jadi tidak diandalkan.

Sisa perhitungan Fase 1 (skrip `_eda2.py`, sedang jalan): jumlah buku dengan ≥2 baris untuk mengetahui berapa pasangan lintas bab yang benar-benar tersedia, histogram panjang bab dalam **token** GPT-2, dan rasio ringkasan terhadap bab per `source`.

## 4. Opsi Arah

### O1. Next-Chapter / Chapter Continuation Generation — *tugas inti, direkomendasikan*

Model menerima teks sebuah bab (atau bagian awalnya) dan melanjutkan sampai bab itu selesai; varian keduanya menerima ekor bab ke-(k−1) dan diminta menulis bab ke-k. Kondisinya murni konteks naratif, targetnya prosa sepanjang bab.

Data: pasangan berurut dalam satu buku, direkonstruksi dari `chapter_path` dan `book_id` (satu baris bisa mewakili dua bab kalau `is_aggregate` true, jadi urutan perlu dinormalisasi dulu). Volume cukup untuk fine-tuning kecil.
Model & biaya: GPT-2 small sebagai jalur cepat, GPT-2 medium dengan LoRA sebagai model utama; jendela 512 token adalah batas arsitektur GPT-2, sehingga konteks harus dipotong dari kiri dan itu kami laporkan apa adanya.
Evaluasi: perplexity pada bab uji, distinct-1/2, self-BLEU, lalu rubrik manusia untuk koherensi dan konsistensi tokoh.
Keunikan vs 2B: tidak ada kompresi dan tidak ada ringkasan manusia sebagai target, jadi tidak bisa disalahartikan sebagai summarization.
Risiko: keluaran panjang membuat satu sampel inference memakan menit; model bisa "berjalan" indah tapi menyimpang dari alur.

### O2. Bridge / Gap-Filling Chapter Generation — *eksperimen tambahan paling "riset"*

Bab ke-k dihapus; model hanya diberi ringkasan bab ke-(k−1) dan ke-(k+1) (plus ekor bab ke-(k−1)) dan harus menulis bab yang hilang di tengah. Kelebihannya: kita punya referensi asli (bab yang dihapus), jadi kesetiaan isi bisa diukur dengan BERTScore/ROUGE-L sebagai indikasi, bukan kebenaran mutlak. Risiko: lebih rumit setup datanya dan hanya layak untuk subset buku yang bab-nya rapi urutannya.

### O3. Summary-Conditioned Chapter Generation (elaborasi, arah terbalik dari 2B) — *varian berkondisi*

Kondisi = `summary_text` bab target (+ konteks gaya: beberapa kalimat akhir bab sebelumnya), target = `chapter` bab tersebut. Pasangan ini tersedia langsung dalam satu baris dataset, jadi implementasinya paling murah dari semua opsi berkondisi. Fungsi analitisnya penting: kalau skor O3 lebih baik daripada O1 tanpa kondisi, berarti model benar-benar memakai isi ringkasan, bukan hanya meniru gaya. Perlu diantisipasi: keluaran ideal sepanjang bab penuh (ribuan token) sementara konteks model terbatas, sehingga target dipotong pada batas anggaran token dan hasil dipanjangkan dengan technique continuation.

### O4. Controllable Generation dengan Atribut Naratif

Tambahkan kontrol eksplisit di prompt: sudut pandang (first/third), tense (past/present), genre, dan panjang target. Atribut diturunkan heuristik dari teks (penghitung pronoun dan tense) atau label manual pada subset kecil. Nilai jual terbesar ada di demo ("satu alur, tiga gaya"), tapi kebutuhan rekayasa datanya paling tinggi dan evaluasi kontrolleritas butuh rubrik tambahan.

### O5. Style-Conditioned Generation / Author Mimicry

Pelatih model per-korpus kecil lalu minta menulis ringkasan bab "dalam gaya penulis A" atau pindahkan adegan ke gaya penulis B. Secara konsep menarik, tapi metrik kesetiaan gaya tidak punya standar yang diterima, dan penilaian jatuh hampir seluruhnya ke subjektivitas manusia. Untuk proyek satu semester ini risikonya lebih besar daripada manfaatnya.

### O6. Short-Form Generation: Blurb/Synopsis + Bab Pembuka — *fallback hemat sumber daya*

Kondisi = premise buku (gabungan beberapa ringkasan awal), target = bab pertama; atau arah sebaliknya dari materi yang tersedia untuk keluaran pendek (±200–400 token). Keluaran pendek membuat inference dan evaluasi cepat, cocok sebagai jaring pengaman kalau pelatihan penuh atau kuota Colab bermasalah. Kontribusi ilmiahnya paling kecil, jadi ini rencana cadangan, bukan rencana utama.

### Perbandingan Opsi

| Opsi | Kesiapan data | Kesulitan teknis | Pembeda vs 2B | Eval otomatis | Risiko utama | Status |
| --- | --- | --- | --- | --- | --- | --- |
| O1 Continuation | Tinggi (perlu normalisasi urutan) | Sedang | Kuat | Sedang (perplexity + diversity) | Keluaran terlalu panjang | **Inti** |
| O2 Gap-filling | Sedang (subset) | Tinggi | Kuat | Kuat (punya referensi) | Setup data rumit | Tambahan |
| O3 Summary→chapter | Sangat tinggi (pasangan siap pakai) | Sedang | Sedang (harus ditegaskan arahnya) | Sedang | Dianggap "mirip 2B" | **Varian berkondisi** |
| O4 Controllable | Rendah (perlu anotasi) | Tinggi | Kuat | Lemah | Waktu anotasi | Stretch goal |
| O5 Style mimicry | Sedang | Tinggi | Kuat | Sangat lemah | Subjektivitas | Tidak diambil |
| O6 Short-form | Tinggi | Rendah | Sedang | Sedang | Kurang berbobot | Fallback |

## 4A. Arah yang Dikunci dan Konsep O1 + O3 dengan Bahasa Sederhana

Keputusan kelompok, 23 November 2026: **O1 dipakai sebagai tugas inti**. O3 tidak wajib; bagian ini menjelaskan apa yang berubah kalau O3 ikut dikerjakan, supaya kelompok bisa memutuskan dengan biaya yang jelas.

**O1 dalam satu kalimat:** kita suruh model *melanjutkan cerita*. Bentuknya konkret — ambil beberapa paragraf awal sebuah bab, minta model menulis paragraf berikutnya sampai jumlah yang kita tentukan. Tidak ada kerangka, tidak ada soal. Yang diuji adalah kemampuan menjaga gaya bahasa, siapa yang bicara, dan alur yang sudah berjalan sambil menulis terus tanpa mengulang diri.

**O3 dalam satu kalimat:** kita suruh model *menulis bab dari kerangka yang sudah jadi*. Kerangkanya adalah ringkasan bab yang ditulis manusia dan sudah ada di dataset. Contoh nyata dari baris `The Last of the Mohicans.chapter 3`: `summary_text`-nya ±198 kata dan bercerita Hawkeye serta Chingachgook menunggu seseorang di tepi sungai sementara tiga tokoh lain tersesat karena pemandu Huron mereka membelot; target yang harus ditulis model adalah teks bab 3 yang sepanjang 3.132 kata. Bedanya dengan O1 bukan "panjang teks", tapi **siapa yang menentukan isi**: di O1 isi ditentukan model sendiri (yang diuji konsistensi), di O3 isi ditentukan ringkasan (yang diuji kemampuannya menuangkan rencana menjadi prosa).

Analogi yang paling gampang dipakai saat bimbingan: O1 seperti menyambung paragraf teman yang sedang menulis cerpen; O3 seperti diberi sinopsis "pada bab ini tokoh A bertemu tokoh B dan berakhir berkelahi", lalu diminta menulis babnya secara utuh.

Kenapa O3 layak ditambahkan, dalam tiga alasan praktis. Pertama, ia membuat model bisa diarahkan, sehingga demo jauh lebih menarik: masukkan ringkasan, keluaran satu bab. Kedua, ia jadi alat ukur yang tidak bisa dihasilkan O1 sendiri — kalau keluaran dengan ringkasan lebih mendekati isi bab referensi (ROUGE-L/BERTScore naik) daripada keluaran continuation murni, itu bukti model benar-benar membaca kondisi, bukan hanya meniru gaya penulis buku; kalau angkanya tidak naik, itu temuan jujur yang layak masuk pembahasan. Ketiga, datanya sudah jadi: pasangan `summary_text` ↔ `chapter` ada dalam satu baris dataset, jadi tidak perlu merekonstruksi urutan bab seperti O1 — dan inilah yang membuat O3 juga jadi rencana cadangan paling murah kalau urutan bab ternyata berantakan.

Biaya tambahannya cuma dua hal: satu template prompt berbeda dan satu tabel hasil tambahan. Kontrak kerjanya seperti ini:

| Tugas | Isi prompt (input) | Target saat training | Yang diukur |
| --- | --- | --- | --- |
| O1 murni | 256 token awal sebuah bab | sisa bab | perplexity, distinct-1/2, self-BLEU, rubrik manusia (koherensi + konsistensi tokoh) |
| O1 + O3 campur | blok `SUMMARY: …` lalu `PREVIOUS: …` lalu `CHAPTER:` | teks bab penuh | semua metrik O1, ditambah ROUGE-L/BERTScore terhadap bab asli dan skor "kesesuaian dengan ringkasan" |

Pelatihan dilakukan berurutan supaya risiko terkontrol: adapter pertama khusus O1 (ini yang pasti jalan dan jadi hasil utama), adapter kedua memakai data campur 70% O1 / 30% O3. Kalau waktu atau kuota habis di tengah jalan, hasil O1 tetap berdiri sendiri dan laporan tetap sah.

Satu batasan yang harus ditulis terang-terangan, bukan disembunyikan: jendela konteks GPT-2 hanya 512 token sementara bab median 2.773 kata (±3.500 token), jadi satu bab utuh tidak pernah muat dalam sekali generasi. Untuk O1 ini tidak fatal (prompt + target dipotong di dalam satu bab, dan kita laporkan panjang efektif yang terpakai). Untuk O3 keluaran dihentikan pada anggaran tetap (mis. 512 token) lalu disambung lagi dengan hasil sebelumnya sebagai konteks — setiap sambungan menambah peluang melenceng dari ringkasan, dan justru di situlah letak kontribusi laporan kami: mengukur seberapa cepat model kehilangan jejak ketika harus menulis panjang.

Cara agar O3 tidak dianggap tumpang tindih dengan 2B di depan penguji: jangan sebut tugas ini "summarization terbalik". Sebut apa adanya, *generation with an explicit content constraint*, dan tunjukkan tabel bagian 2 bahwa arah fungsi, panjang keluaran, dan metriknya berbeda. Kalau perlu, tunjukkan satu pasang contoh: keluaran 2B menciinkan bab jadi paragraf, keluaran 2A mengembangkan paragraf jadi bab.

## 5. Planning Pengerjaan Bertahap

**Fase 0 — Keputusan dan setup (hari 1–3).** Tetapkan arah (O1 inti + O3 varian, O6 sebagai fallback), pastikan pembagian anggota, siapkan folder kerja, notebook Colab, dan repo. Verifikasi akses dataset: muat `load_dataset("kmfoda/booksum", split="train")` lalu tampilkan 2 baris dan daftar kolom, supaya asumsi struktur data tertulis di notebook, bukan di kepala.

**Fase 1 — EDA dan laporan statistik (±1 minggu).** Jalankan `_eda.py` (file sudah ada di folder ini) untuk menghitung jumlah buku unik, sebaran `chapter_length` dan `summary_length`, proporsi `is_aggregate`, dan sebaran per `source`. Luaran: satu tabel statistik + histogram panjang bab dalam token (tokenizer GPT-2, bukan karakter). Definisi selesai: angka di tabel bisa disalin langsung ke laporan dan tiap baris punya contoh `book_id`.

**Fase 2 — Konstruksi data generasi (±1 minggu).** Bangun tiga artefak: (a) tabel urutan bab per buku (normalisasi `chapters_1_to_2` menjadi dua unit bab, dengan penanda kalau ringkasannya memang memayungi dua bab); (b) dataset O1 berupa pasangan `prefix → target` dengan anggaran token tetap; (c) dataset O3 berupa pasangan `condition(summary_text + ekor bab sebelumnya) → target`. Pra-pemrosesan: bersihkan epigraf/kutipan puisa di awal bab yang diwarisi dari sumber, normalisasi spasi, potong mengikuti batas kalimat. **Aturan wajib:** split akhir dihitung per `book_id`, bukan per baris, supaya buku yang sama tidak muncul di train dan test. Luaran: file `jsonl` train/val/test + catatan jumlah pasangan tiap fase.

**Fase 3 — Baseline sebelum fine-tuning (2–3 hari).** Ukur GPT-2 small dan GPT-2 medium pretrained pada test set (perplexity + 10 sampel continuation). Tanpa baseline ini, perbaikan hasil fine-tuning tidak punya pembanding dan bagian pembahasan akan lemah.

**Fase 4 — Fine-tuning LoRA (±2 minggu).** Konfigurasi awal: adapter rank 8 pada modul q/v attention, lr 2e-4, bobot dasar dibekukan, fp16, gradient accumulation sampai batch efektif 16, maksimum 3 epoch, early stop pada validation loss, `seed` tetap. Urutan kerja: kecil dulu (GPT-2 small, subset 20%) supaya pipeline terbukti jalan, lalu penuh, lalu GPT-2 medium. Simpan adapter (bukan model penuh) tiap epoch, dan catat tanggal, commit, konfigurasi, serta validation loss di file `runs.csv`.

**Fase 5 — Inference dan metrik otomatis (±1 minggu).** Satu grid decoding: greedy; temperature 0.8/1.0/1.2; top-k 50; top-p 0.9/0.95. Untuk tiap sel grid, generate 50 sampel dengan panjang target tetap (mis. 1.024 token) dan simpan teks mentahnya. Metrik: perplexity pada teks uji, distinct-1 dan distinct-2, self-BLEU antarsampel dari prompt sama (indikator repetisi), serta BERTScore dan ROUGE-L terhadap bab referensi khusus untuk O3 dan O2. Luaran: tabel `decoding_config × metrik`, plus tabel pembanding baseline-vs-fine-tuned dan small-vs-medium.

**Fase 6 — Evaluasi manusia (±1 minggu).** Ambil 30 sampel acak (15 O1, 15 O3), skor 1–5 oleh tiga penilai pada empat aspek: gramatikalitas, koherensi dengan prompt, konsistensi tokoh/alur, kesesuaian dengan ringkasan (khusus O3). Tulis instruksi rubrik sebelum penilaian dimulai dan laporkan selisih antar penilai, bukan hanya rata-rata. Ini bagian yang membuat klaim kami bisa dipertanggungjawabkan di depan penguji.

**Fase 7 — Analisis error (±3 hari).** Klasifikasikan kegagalan yang muncul: loop frasa, adegan terpotong, tokoh hilang atau tiba-tiba berubah sifat, keluaran yang "menjelaskan cerita" alih-alih menceritakannya, dan bocornya gaya analisis (karena `summary_analysis` ikut menjadi konteks pada sebagian varian). Setiap kategori diberi satu contoh kutipan dari hasil sendiri.

**Fase 8 — Laporan, artefak, presentasi (±1 minggu).** Notebook dieksekusi penuh sampai output terisi angka dan teks nyata, model card singkat (data, konfigurasi, metrik, keterbatasan), struktur repo, dan slide demo. Sebut alat dan waktu eksekusi (Colab T4, lama tiap epoch) supaya bisa direproduksi.

## 6. Timeline 12 Minggu

| Minggu | Fase | Milestone | Indikator selesai |
| --- | --- | --- | --- |
| 1 | 0–1 | Arah diputus, dataset termuat, EDA jalan | Tabel statistik korpus |
| 2 | 2 | Dataset O1/O3 jadi, split per buku | File jsonl + jumlah pasangan |
| 3 | 3–4 | Baseline tercatat, pipeline training terbukti di subset | Perplexity baseline, loss turun |
| 4–5 | 4 | GPT-2 small penuh (O1) | Adapter + validation loss |
| 6–7 | 4 | GPT-2 medium (O1) + O3 | Adapter + validation loss |
| 8 | 5 | Grid decoding + metrik otomatis | 3 tabel hasil |
| 9 | 6 | Evaluasi manusia | Tabel skor + catatan penilai |
| 10 | 7 | Analisis error dan pembahasan | Bab pembahasan + contoh kutipan |
| 11 | 8 | Draf laporan + notebook final | Notebook terisi output |
| 12 | 8 | Presentasi dan penyerahan | Slide + repo + model card |

## 7. Kebutuhan Komputasi dan Waktu

Eksekusi utama di Google Colab T4; dataset dimuat langsung dari Hugging Face (±157 MB parquet). Kira-kira kebutuhan memorinya: GPT-2 small dengan LoRA dan konteks 512 token aman di bawah 8 GB; GPT-2 medium naik ke kisaran 10–12 GB dengan gradient checkpointing. Latency generation panjang adalah biaya tersembunyi: satu sampel 1.024 token pada T4 lewat puluhan detik, sehingga grid decoding penuh (7 konfigurasi × 50 sampel × 2 tugas) perlu dijalankan sebagai job latar atau dikurangi jumlah sampelnya. Laptop pribadi 16 GB dipakai untuk EDA dan construction data, bukan pelatihan.

Antisipasi kuota: iterasi pipeline selalu di subset 20% dulu, checkpoint adapter disimpan setiap epoch, dan hasil antara (jsonl, runs.csv, adapter) diunduh ke lokal supaya sesi Colab yang putus tidak menghilangkan pekerjaan.

## 8. Struktur Kerja dan Artefak

```
TA NLP/
  TA_NLP_Proposal_BookSum_TextGeneration_2A.md   proposal
  Planning_BookSum_TextGeneration_2A.md          dokumen ini
  _eda.py                                        statistik korpus (siap jalan)
  data/                                          turunan jsonl (train/val/test per buku)
  notebooks/                                     01_eda, 02_build_data, 03_baseline, 04_train, 05_generate_eval
  configs/                                       lora_config.yaml, decoding_grid.yaml
  results/                                       metrics.csv, samples/, runs.csv
  report/                                        laporan + lampiran contoh keluaran
```

## 9. Risiko dan Rencana Cadangan

| Risiko | Deteksi dini | Mitigasi | Rencana cadangan |
| --- | --- | --- | --- |
| Buku tidak terurut rapi (`is_aggregate`, penomoran bab berbeda antar sumber) | Fase 1: jumlah pasangan berurut lebih kecil dari perkiraan | Perlakukan baris aggregate sebagai unit bab majemuk, atau pakai hanya buku dengan urutan bersih | Fokus O3 (pasangan satu baris) yang tidak butuh urutan |
| Teks bab melebihi jendela konteks | Training loss bagus tapi generasi terputus | Potong kiri dengan batas kalimat, laporkan panjang konteks efektif nyata | Pindah ke target pendek (O6) |
| Degenerasi/repetisi parah | self-BLEU tinggi, contoh teks loop | Grid decoding, repetition penalty, hentikan sampling lebih awal | Perkecil klaim: evaluasi kualitas, bukan panjang |
| Kuota Colab habis / sesi terputus | Job tidak selesai | Checkpoint per epoch, unduh artefak, subset untuk iterasi | GPT-2 small saja, 1 tugas (O1) |
| Kebocoran antar split (model menghafal gaya buku) | Perplexity bagus, kualitas manusia jelek | Split per `book_id`, laporkan dua versi angka | Pakai split per buku sebagai angka utama |
| Dianggap tumpang tindih dengan 2B | Saat bimbingan | Tegaskan tabel bagian 2: arah fungsi, bentuk keluaran, dan metrik berbeda | Tambah varian O2 yang jelas tidak ada di summarization |
| Waktu evaluasi manusia mepet | Minggu 9 | Siapkan rubrik dan sampling sejak Fase 5 | Kurangi menjadi 20 sampel, 2 penilai |

## 10. Kriteria Diterima (Definition of Done)

Proposal dan planning ini dianggap selesai dieksekusi kalau enam hal berikut ada: notebook yang berjalan penuh dengan output angka nyata; dataset turunan beserta skrip pembentuknya; baseline dan hasil fine-tuning dalam satu tabel yang bisa dibandingkan; grid decoding dengan metrik otomatis; tabel skor manusia lengkap dengan rubrik; dan pembahasan yang menyebut kegagalan model dengan contoh kutipan. Angka tanpa keluaran model, atau keluaran model tanpa angka, tidak memenuhi.

## 11. Yang Perlu Dikonfirmasi Kelompok

Tiga hal berikut saya anggap punya default aman supaya kerja tidak berhenti; koreksi kalau ada yang berbeda: (1) nama dan NIM anggota lengkap untuk halaman identitas (default: ditulis belakangan saat pengumpulan); (2) luaran akhir yang diminta dosen berupa laporan saja atau laporan plus kode berjalan (default: keduanya, karena planning ini dirancang untuk dieksekusi); (3) tanggal bimbingan atau presentasi (default: minggu 12).

## Referensi Cepat

Kryściński, W., Rajani, N. F., Agarwal, D., Xiong, C., & Radev, D. (2021). *BookSum: A collection of datasets for long-form narrative summarization*. arXiv:2105.08209.

Gurung, A., & Lapata, M. (2025). *Learning to reason for long-form story generation* (tugas Next-Chapter Prediction). arXiv:2503.22828.

Radford, A., dkk. (2019). *Language models are unsupervised multitask learners* (GPT-2, dilatih sebagian pada korpus buku).

Holtzman, A., dkk. (2020). *The curious case of neural text degeneration* (top-p dan harga yang dibayar sampling).

Hu, E. J., dkk. (2022). *LoRA: Low-rank adaptation of large language models*.

Dataset card BookSum mirror: https://huggingface.co/datasets/kmfoda/booksum (12.515 baris; 17 kolom; BSD-3-Clause; legal note penggunaan riset).
