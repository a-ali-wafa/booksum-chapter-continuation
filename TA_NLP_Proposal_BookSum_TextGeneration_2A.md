# PROPOSAL TUGAS AKHIR NLP — OFFERING INTERNASIONAL

**Topik:** Generasi Teks Naratif Panjang (Long-form Text Generation) pada Dataset BookSum
**Dataset:** BookSum — https://huggingface.co/datasets/kmfoda/booksum
**Pengaplikasian NLP yang dipilih:** Text Generation (Kelompok 2A / Tim 3)
**Kelompok partner pada dataset yang sama:** Kelompok 2B / Tim 4 — Summarization
**Tim / Anggota:** Abdullah Ali Wafa (Kelompok 2A, Offering Internasional) + anggota tim
**Semester / Tahun:** Semester 5, 2026

---

## 1. Pendahuluan

### 1.1 Latar Belakang

Sebagian besar riset generasi teks di NLP berkutat pada keluaran pendek: satu kalimat dialog, ringkasan beberapa ratus karakter, atau paragraf tunggal. Padahal bagian tersulit dari generasi teks justru muncul ketika model harus menjaga konsistensi lintas banyak paragraf — siapa yang bicara, di mana adegan berlangsung, dan peristiwa apa yang sudah terjadi sebelumnya. Dataset publik yang menantang aspek ini masih sedikit, karena korpus yang tersedia umumnya berformat pendek (CNN/DailyMail, XSum, ROC Stories) dan tidak memberi dokumen sumber sepanjang satu bab buku.

BookSum (Kryściński dkk., 2021) mengisi kekosongan tersebut. Dataset ini mengumpulkan novel, drama, dan cerita dari domain literatur lengkap dengan ringkasan tulisan manusia pada tiga tingkat granularitas: paragraf, bab, dan seluruh buku. Di halaman dataset-nya tersedia 12.515 baris yang terbagi menjadi split train, validation, dan test, dengan kolom `chapter` (teks bab penuh) dan `summary` (ringkasan manusia) yang bisa dipakai berpasangan. Teks babnya panjang — pada pratinjau viewer, satu entri berisi puluhan ribu karakter — sehingga cocok untuk menguji kemampuan model memproses dan membangkitkan wacana panjang.

Namun BookSum dirancang dan dievaluasi untuk *summarization*: arah pemetaannya dari dokumen panjang ke ringkasan pendek. Sisi sebaliknya, yaitu membangkitkan teks naratif panjang dari kondisi yang singkat, praktis belum digarap di dataset card maupun paper aslinya. Di proposal ini arah itulah yang kami ambil. Kalau kelompok 2B memakai pasangan (`chapter` → `summary`) untuk merangkum, kelompok 2A memakai pasangan yang sama dengan arah terbalik (`summary` + konteks sebelumnya → `chapter`) untuk membangkitkan bab naratif, ditambah tugas *continuation* yang meneruskan teks sebuah bab. Dengan begitu satu dataset dipakai dua kelompok untuk dua fungsi model yang benar-benar berbeda, bukan sekadar beda nama.

Secara ilmiah, generasi narasi berbasis buku punya preseden yang meyakinkan. Radford dkk. (2019) melatih GPT-2 antara lain pada korpus buku dan menunjukkan model tersebut sanggup menghasilkan kelanjutan cerita dengan koherensi yang bertahan jauh lebih panjang daripada model sebelumnya. Lebih baru, Gurung dan Lapata (2025) merumuskan *Next-Chapter Prediction* sebagai tugas generasi panjang dan melatih model untuk bernalar di atas informasi cerita yang sudah dipadatkan sebelum menulis bab berikutnya. Kedua pekerjaan itu memakai data dan arsitektur berbeda dari BookSum, sehingga celah yang kami coba isi adalah: seberapa jauh model bahasa kecil yang di-fine-tune secara parameter-efficient mampu menulis bab naratif panjang dengan BookSum sebagai satu-satunya sumber pelatihan.

### 1.2 Rumusan Masalah

1. Bagaimana menyusun pasangan data (input berupa ringkasan bab dan/atau potongan bab sebelumnya, target berupa teks bab penuh) dari BookSum sehingga layak dipakai untuk pelatihan generasi teks, bukan perangkuman?
2. Seberapa baik model decoder-only berukuran kecil (GPT-2 small dan GPT-2 medium) yang di-fine-tune dengan LoRA menghasilkan teks naratif panjang pada dataset tersebut?
3. Seberapa besar pengaruh strategi decoding (greedy, temperature, top-k, top-p/nucleus) dan panjang konteks yang diberikan terhadap koherensi, keanekaragaman, dan tingkat pengulangan teks yang dihasilkan?
4. Bagaimana keluaran model dievaluasi secara objektif, mengingat tidak ada satu metrik otomatis pun yang cukup untuk menilai generasi teks panjang?

### 1.3 Tujuan

1. Membangun pipeline pra-pemrosesan BookSum menjadi data pelatihan generasi teks, termasuk pemisahan split berdasarkan buku agar tidak terjadi kebocoran data.
2. Memperoleh model generasi teks hasil fine-tuning yang mampu meneruskan sebuah bab dan menuliskan bab baru berdasar ringkasan yang diberikan.
3. Mengukur dan membandingkan kualitas keluaran pada berbagai strategi decoding dan panjang konteks lewat metrik otomatis dan evaluasi manusia.
4. Mendokumentasikan eksperimen beserta keterbatasannya secara reproducible.

### 1.4 Manfaat

Bagi kami, pekerjaan ini melatih hal yang jarang tercakup di tugas kuliah: menyiapkan korpus berformat panjang, melakukan fine-tuning dengan sumber daya terbatas, dan mengevaluasi keluaran generatif yang tidak punya satu angka kebenaran. Bagi kelompok 2B yang memakai dataset sama, pemetaan buku, pemisahan split per buku, dan statistik korpus yang kami hasilkan bisa dipakai ulang. Bagi pembaca laporan, hasilnya berupa gambaran jujur tentang seberapa jauh model kecil mampu menulis narasi panjang — termasuk pada bagian mana model itu gagal.

### 1.5 Batasan Masalah

Agar jelas bedanya dengan pekerjaan kelompok 2B dan agar selesai dalam satu semester, lingkup kami batasi sebagai berikut.

| Aspek | Keputusan |
| --- | --- |
| Tugas | *Text generation*: (a) chapter continuation, (b) summary-conditioned chapter generation. Bukan summarization, bukan QA. |
| Dataset | BookSum versi Hugging Face (`kmfoda/booksum`), subset `default`, bahasa Inggris. |
| Model | Decoder-only kecil: GPT-2 small (124M) dan GPT-2 medium (355M), fine-tuning dengan LoRA. |
| Sumber daya | Google Colab (T4, gratis) dan laptop pribadi 16 GB; tanpa multi-GPU. |
| Tidak dikerjakan | Generasi seluruh buku sekaligus, model >1B parameter, text-to-speech, dan pembanding commercial LLM berbayar. |
| Evaluasi | Metrik otomatis (perplexity, distinct-n, self-BLEU, BERTScore) + rubrik evaluasi manusia pada sampel terbatas. |

---

## 2. Landasan Teori dan Penelitian Terdahulu

### 2.1 Generasi teks dengan model bahasa decoder-only

Generasi teks memodelkan distribusi kata berikutnya, P(x_t | x_<t), dan menyusun kalimat kata demi kata. Model decoder-only seperti GPT-2 (Radford dkk., 2019) mempelajari objektif ini dengan self-attention kausal, sehingga cocok untuk tugas *continuation*. Tantangan khasnya adalah degenerasi: model besar cenderung jatuh ke pengulangan frasa yang aman dan hambar (Holtzman dkk., 2019). Karena keluaran tidak punya satu jawaban benar, kualitasnya harus dinilai dari beberapa sisi sekaligus — kelancaran bahasanya, koherensinya dengan konteks, keanekaragaman leksikalnya, dan kesetiaannya pada kondisi yang diminta.

### 2.2 Fine-tuning dan LoRA

Fine-tuning penuh pada model ratusan juta parameter membutuhkan memori GPU yang besar. LoRA (Hu dkk., 2022) mengatasi ini dengan membekukan bobot dasar dan mempelajari matriks low-rank tambahan pada lapisan attention; hasil pelatihannya mendekati fine-tuning penuh dengan bagian kecil parameter yang bisa dilatih. Untuk kondisi sumber daya kami, LoRA bukan pilihan estetika tapi keharusan, sekaligus membuat eksperimen ablation lebih murah karena bobot dasar model tetap sama.

### 2.3 Strategi decoding

Sampel greedy (argmax) stabil tapi paling mudah masuk ke pengulangan. Sampling dengan temperature memperkaya kosakata tapi menaikkan risiko keluaran tidak nyambung. Top-k dan nucleus/top-p (Holtzman dkk., 2019) membatasi sampling ke sebagian kecil kata paling mungkin. Pada proyek ini ketiga strategi diperbandingkan secara eksplisit, karena pada generasi panjang efeknya besar dan sering mengalahkan efek ukuran model.

### 2.4 Metrik evaluasi generasi teks

Perplexity mengukur likelihood teks uji menurut model dan berguna untuk membandingkan model di preprocessing yang sama, tapi tidak cukup untuk menilai kualitas tulisan. Distinct-n (Li dkk., 2016) menghitung proporsi n-gram unik sebagai indikator keanekaragaman. Self-BLEU (Qin & Eisner, 2013) memakai BLEU antarkeluaran model sebagai indikator pengulangan. BERTScore (Zhang dkk., 2020) memberi kemiripan berbasis embedding terhadap teks referensi, yang relevan untuk varian summary-conditioned di mana satu referensi bab manusia tersedia. Karena semua metrik itu parsial, evaluasi manusia dengan rubrik tertulis kami posisikan sebagai penentu akhir, mengikuti pandangan bahwa metrik otomatis yang berbeda menghasilkan ranking sistem yang berbeda (Reiter & Belz, 2009).

### 2.5 BookSum

BookSum adalah korpus narasi panjang dari domain literatur dengan ringkasan manusia pada tingkat paragraf, bab, dan buku, yang dirilis untuk mendorong riset pemodelan dependensi kausal dan temporal jangka panjang (Kryściński dkk., 2021). Pada mirror Hugging Face yang kami pakai, dataset berisi 12.515 baris dengan tiga split, kolom identitas buku (`book_id`, `bid`), penanda sumber ringkasan (`source`, 8 nilai), teks bab (`chapter`), ringkasan (`summary`, `summary_text`, `summary_analysis`), panjang (`chapter_length`, `summary_length`), serta `is_aggregate` yang menandai apakah satu ringkasan memayungi beberapa bab (misalnya "Chapters 1-2"). Baris ringkas tentang dataset:

| Attribute | Nilai |
| --- | --- |
| Rows total | 12.515 (train 9.6k, validation 1.48k, test 1.43k) |
| Subset | `default` |
| Split | train / validation / test |
| Field relevan generasi | `book_id`, `chapter`, `summary`, `chapter_length`, `is_aggregate`, `source`, `chapter_path` |
| Bahasa | Inggris (dokumen sumber: novel, drama, cerita) |
| Lisensi | BSD-3-Clause untuk kode; ada legal note: penggunaan untuk riset |
| Paper | arXiv:2105.08209 (Salesforce Research) |

### 2.6 Penelitian terdahulu

| # | Pekerjaan | Relevansi | Perbedaan dengan proyek ini |
| --- | --- | --- | --- |
| 1 | Kryściński dkk. (2021), BookSum | Menyediakan dataset dan baseline perangkuman (extractive dan abstractive) | Kami memakai dataset yang sama untuk generasi, arah pemetaan dibalik; paper tidak menyediakan baseline generasi |
| 2 | Radford dkk. (2019), GPT-2 | Menunjukkan model yang dilatih pada korpus buku mampu melanjutkan narasi secara koheren | Kami fine-tune bobot terbuka GPT-2 pada BookSum dengan LoRA, bukan pretrain |
| 3 | Holtzman dkk. (2019), nucleus sampling | Menjelaskan degenerasi dan solusi sampling | Kami ukur efeknya spesifik pada teks bab sepanjang BookSum |
| 4 | Gurung & Lapata (2025), learning to reason for long-form story generation | Merumuskan next-chapter prediction sebagai tugas generasi panjang | Kami pakai kondisi eksplisit berupa ringkasan manusia dari dataset, tanpa training reasoning/RL |

Celah yang kami tuju sederhana dan terukur: belum ada baseline generasi teks yang dilatih khusus pada BookSum, sehingga proposal ini tidak mengklaim model baru, tapi mengukur seberapa baik model kecil yang dilatih dengan data itu bisa menulis narasi panjang.

---

## 3. Dataset dan Pembentukan Data Generasi

### 3.1 Cara data dipakai untuk text generation

Dua objek pelatihan kami bangun dari kolom yang sama:

**Tugas A — Chapter continuation (unconditional, autoregressive).** Input dan target adalah satu teks bab yang sama. Model dilatih memprediksi token berikutnya, dan saat inference diberi prompt berupa paragraf awal bab untuk melanjutkan. Dari kolom, yang dipakai hanya `chapter` (dan urutan bab lewat `chapter_path`).

**Tugas B — Summary-conditioned chapter generation.** Input dibentuk dari `summary` bab target (diperkaya konteks: sebagian ekor bab sebelumnya) dan target-nya `chapter` bab tersebut. Format contoh dibuat dengan pemisah eksplisit, misalnya blok `SUMMARY:` lalu `CHAPTER:` sehingga model belajar pola "ringkasan menjadi bab". Ini kebalikan persis dari arah yang dipakai kelompok 2B, jadi perbedaan fungsi antar kelompok terlihat dari konstruk datanya, bukan hanya dari label aplikasinya.

### 3.2 Statistik yang dihitung sebelum pelatihan

Statistik berikut kami hitung sendiri sebagai bagian pertama pengerjaan (EDA) dan dilaporkan di proposal/laporan: jumlah buku unik, sebaran panjang bab dalam karakter dan token, sebaran panjang ringkasan, rasio kompresi ringkasan terhadap bab, jumlah pasangan Task B yang valid per sumber ringkasan, serta proporsi baris `is_aggregate` (karena satu ringkasan yang memayungi beberapa bab perlu diperlakukan berbeda agar tidak memasangkan ringkasan dua bab dengan teks satu bab). Nilai awal yang terlihat pada viewer dataset: panjang bab berkisar dari puluhan hingga ratusan ribu karakter (`chapter_length` 42 hingga 114k) dan panjang ringkasan dari 2 hingga 4.850.

### 3.3 Pra-pemrosesan

Teks bab dibersihkan dari markup kutipan puisa/epigraf yang diwarisi sumbernya, normalisasi spasi dan baris kosong, serta potongan (`truncation`) sesuai jendela konteks model. Kami membedakan dua perlakuan: untuk Task A konteks dipotong dari sisi kiri (sisa ekor bab sebagai prompt), untuk Task B ringkasan dipotong bila melebihi anggaran token. Urutan bab direkonstruksi dari `chapter_path` (mis. `.../03.txt`, `.../chapters_1_to_2.txt`) supaya konteks "bab sebelumnya" tersedia.

### 3.4 Pembagian data dan pencegahan kebocoran

Split bawaan dataset dipakai sebagai basis, tapi semua evaluasi akhir dihitung **per buku**: satu `book_id` tidak boleh muncul di split train dan test sekaligus. Alasannya, pada generasi teks, model bisa menghafal gaya dan alur satu buku dan tampak unggul padahal hanya menghafal. Kami akan melaporkan hasil pada split bawaan dan pada split per-buku, lalu memakai yang kedua sebagai angka utama.

### 3.5 Catatan lisensi dan etika

BookSum mirror menyediakan kode dengan BSD-3-Clause, disertai legal note bahwa sumber daya dipakai untuk keperluan riset, dan tidak ada jaminan atas asal data. Ringkasan di dataset berasal dari situs pembelajaran (antara lain cliffnotes, terlihat pada kolom `source` dan `summary_url`). Karena itu keluaran proyek ini diperlakukan sebagai hasil riset akademik: tidak untuk dipublikasikan sebagai konten komersial, model dan data turunan dibagikan untuk keperluan evaluasi kuliah, dan semua contoh generated text yang muncul di laporan diberi penanda bahwa itu keluaran model, bukan kutipan buku.

---

## 4. Metodologi

### 4.1 Alur pengerjaan

```
Load BookSum (HF) -> EDA & statistik -> konstruksi Task A / Task B
   -> tokenisasi + chunking + split per buku
   -> baseline (model pretrained tanpa fine-tune, perplexity & contoh teks)
   -> fine-tune LoRA (GPT-2 small, GPT-2 medium)
   -> inference pada grid decoding (greedy / T / top-k / top-p)
   -> evaluasi otomatis -> evaluasi manusia (rubrik)
   -> analisis error & pembahasan -> laporan
```

### 4.2 Model dan pelatihan

| Item | Rencana |
| --- | --- |
| Model dasar | `gpt2` (124M) dan `gpt2-medium` (355M) |
| Metode | Fine-tuning LoRA (rank 8, target modul attention q/v), AdamW, lr 2e-4 pada adapter |
| Jendela konteks | 512 token (baseline) dan 1024 token (eksperimen panjang konteks) |
| Batch | efektif 8–16 lewat gradient accumulation, mixed precision fp16 |
| Durasi | 1 epoch cepat untuk validasi pipeline, 2–3 epoch final, early stop pada validation loss |
| Reproductibility | `seed` tetap, notebook dieksekusi penuh, konfigurasi disimpan sebagai dict di awal notebook |

Baseline yang kami lawan: (i) GPT-2 pretrained tanpa fine-tuning, (ii) model yang sama dengan fine-tuning penuh bila memori mengizinkan, (iii) varian tanpa konteks bab sebelumnya untuk melihat kontribusi kondisi berupa ringkasan.

### 4.3 Eksperimen dan ablation

Empat pertanyaan eksperimental kami terjemahkan jadi empat tabel hasil: efek fine-tuning terhadap model dasar; efek ukuran model (small vs medium); efek strategi decoding (greedy, temperature 0.8/1.0/1.2, top-k 50, top-p 0.9/0.95); dan efek panjang konteks (512 vs 1024) serta ada/tidaknya blok ringkasan pada prompt.

### 4.4 Evaluasi

Secara otomatis kami laporkan perplexity pada test set (Task A), distinct-1/2 (keanekaragaman), self-BLEU antarsampel dari prompt yang sama (pengulangan), dan BERTScore terhadap bab referensi (Task B). Secara manual, 30 sampel keluaran dipilih acak lalu dinilai tiga penilai dengan rubrik 1–5 pada empat aspek: gramatikalitas, koherensi dengan prompt, konsistensi tokoh/alur, dan kesesuaian dengan ringkasan yang diberikan (khusus Task B). Selisih antar penilai dilaporkan, tidak dirata-ratakan diam-diam. Kami juga menyertakan analisis error kualitatif: model mengulang kalimat, memotong adegan, kehilangan tokoh, atau menyalin gaya epigraf.

### 4.5 Lingkungan kerja

Python, Hugging Face `datasets`, `transformers`, `peft`, PyTorch; eksekusi utama di Google Colab T4 dengan muat dataset dari Hugging Face. Muat penuh dataset sekitar 379 MB, sehingga caching lokal di Colab dan sampling subset dipakai lebih dulu untuk debug pipeline sebelum pelatihan penuh.

### 4.6 Risiko dan mitigasi

| Risiko | Dampak | Mitigasi |
| --- | --- | --- |
| Teks bab terlalu panjang untuk memori | Pelatihan gagal, konteks terpotong parah | Chunking tetap, gradient checkpointing, mulai dari GPT-2 small, laporkan panjang efektif yang terpakai |
| Model hanya menghasilkan repetisi | Nilai metrik jelek, keluaran tidak bisa dibaca | Grid decoding, self-BLEU sebagai alarm dini, pertimbangkan penalty pengulangan |
| Kebocoran gaya antar split | Angka evaluasi terlalu optimis | Split per buku sebagai angka utama |
| Kuota Colab habis | Jadwal molor | Subset 20% untuk iterasi, bobot adapter disimpan tiap checkpoint |
| Task B dianggap "summarization terbalik" oleh penguji | Klaim kontribusi dipertanyakan | Tegaskan arah dan metriknya: generasi, bukan kompresi; bandingkan juga dengan keluaran model perangkuman 2B secara konseptual |

---

## 5. Luaran dan Jadwal

Luaran yang ditargetkan: satu notebook yang dieksekusi penuh (outputs, tabel metrik, dan contoh teks nyata terisi), bobot adapter LoRA beserta configuration card, dataset turunan hasil pra-pemrosesan, laporan/proposal-final, dan slide presentasi kelompok.

| Minggu | Aktivitas | Keluaran |
| --- | --- | --- |
| 1 | Baca paper & dataset card, muat data, EDA | Tabel statistik korpus |
| 2 | Pra-pemrosesan, konstruksi Task A/B, split per buku | Dataset turunan |
| 3 | Pipeline training jalan end-to-end pada subset | Baseline perplexity |
| 4–5 | Fine-tuning GPT-2 small (LoRA) Task A | Adapter + validation loss |
| 6–7 | Fine-tuning GPT-2 medium dan Task B | Adapter + validation loss |
| 8 | Grid decoding dan inference massal | Tabel metrik otomatis |
| 9 | Evaluasi manusia dengan rubrik | Tabel skor + catatan penilai |
| 10 | Analisis error, ablation, pembahasan | Bab pembahasan |
| 11 | Penyusunan laporan dan pembenahan reproducibility | Draf laporan |
| 12 | Presentasi dan penyerahan artefak | Laporan final + slide + repo |

---

## Daftar Pustaka

Gurung, A., & Lapata, M. (2025). *Learning to reason for long-form story generation*. arXiv:2503.22828. https://arxiv.org/abs/2503.22828

Holtzman, A., Buys, J., Du, L., Veloso, M., & Choi, Y. (2020). The curious case of neural text degeneration. In *Proceedings of the International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1904.09751

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. In *Proceedings of the International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/2106.09685

Kryściński, W., Rajani, N. F., Agarwal, D., Xiong, C., & Radev, D. (2021). *BookSum: A collection of datasets for long-form narrative summarization*. arXiv:2105.08209. https://arxiv.org/abs/2105.08209

Li, J., Galley, M., Brockett, C., Gao, J., & Dolan, B. (2016). A diversity-promoting objective for neural conversation models. In *Proceedings of NAACL-HLT 2016*. https://arxiv.org/abs/1510.03055

Qin, L., & Eisner, J. (2013). Adversarial textual infobox generation. In *Proceedings of the 2013 Conference on Empirical Methods in Natural Language Processing (EMNLP)*.

Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI. https://d4mucfpksywv.cloudfront.net/better-language-models/language-models.pdf

Reiter, E., & Belz, A. (2009). Some like it hot? Different metrics have different data selection properties for summarization evaluation. *Computational Linguistics, 35*(4), 539–558.

Zhang, T., Kishore, V., Wu, F., Weinberger, K. Q., & Artzi, Y. (2020). BERTScore: Evaluating text generation with BERT. In *Proceedings of the International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1904.09692
