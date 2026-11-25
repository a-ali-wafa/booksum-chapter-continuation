# Rencana Kerja TA NLP — Kelompok 2A (Offering Internasional) — Revisi 3

**Tugas:** text generation pada dataset BookSum, arah **O1 — Chapter Continuation** (model diberi sebagian isi sebuah bab, lalu menulis lanjutannya).
**Fokus:** **membangun satu model terbaik**. Beberapa model lain dijalankan sebagai pembanding, bukan sebagai target yang dikejar setara.
**Prinsip pembagian kelompok:** satu dataset dipakai dua kelompok dengan model dan fungsi berbeda. Kelompok 2A = generasi, Kelompok 2B = summarization.
**Dataset (tetap):** https://huggingface.co/datasets/kmfoda/booksum
**Luaran:** model + UI + video demo + laporan.
**Durasi:** 7 hari. Bahasa laporan: Indonesia, istilah teknis tetap Inggris.
**Status:** pembagian peran memakai tempat kosong; kirim nama + NIM + email anggota, lalu kukunci.

Catatan revisi: modul praktikum dan aturan "20 referensi IEEE" yang kurangkai di versi sebelumnya **dilepas** karena tidak berhubungan dengan tugas ini. Enam PDF yang tadi diekstrak tetap ada di `_refs/` kalau sewaktu-waktu dibutuhkan, tapi tidak lagi jadi acuan. Yang bertahan adalah hal-hal yang berdiri sendiri: pemilihan arah O1, angka statistik dataset yang kuhitung langsung dari parquet, aturan split per buku, dan cara mengevaluasi keluaran generatif.

---

## 1. Definisi Tugas dan Batasnya dengan Kelompok 2B

BookSum berisi teks bab novel lengkap (`chapter`) dan ringkasan yang ditulis manusia (`summary_text`). Kelompok 2B memakai pasangan itu untuk merangkum: bab masuk, ringkasan keluar, ada satu rujukan benar, dinilai ROUGE. Kami memakai pasangan yang sama ke arah berlawanan: konteks masuk, prosa panjang keluar, banyak kemungkinan keluaran valid, dan karena itu tidak bisa dinilai dengan satu metrik tunggal.

Konkretnya, model diberi 256–512 token awal sebuah bab dan diminta menulis lanjutannya sampai 300–500 token. Tidak ada kerangka, tidak ada soal. Yang diuji: apakah gaya bahasanya bertahan, apakah tokoh yang sudah muncul tidak tiba-tiba berubah, apakah alur tidak berputar-putar di tempat, dan apakah model tidak jatuh ke pengulangan kalimat.

## 2. Dataset: Angka Nyata Hasil Perhitungan Sendiri

Bukan perkiraan dari kartu dataset; ini hasil membaca berkas parquet-nya (skrip `_eda.py` dan `_eda2.py` ada di folder ini).

| Hal                 | Nilai                                                                                                                                  |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| Baris & kolom       | 12.515 baris, 17 kolom; train 9.600 / validation 1.484 / test 1.431                                                                    |
| Ukuran              | 379 MB teks asli, 157 MB parquet                                                                                                       |
| Buku unik           | 7.533 (train: 5.730 buku; 3.764 di antaranya cuma menyumbang 1 baris; maksimum 7)                                                      |
| Panjang bab         | mean 3.834 kata, median 2.773 kata, min 34, maks 114.226 — **kolom `chapter_length` menghitung kata, bukan karakter**                  |
| Panjang ringkasan   | mean 364 kata, median 271 kata                                                                                                         |
| `is_aggregate` true | 1.959 baris (15,7%) — satu ringkasan memayungi beberapa bab                                                                            |
| Sumber ringkasan    | shmoop 3.676, gradesaver 2.003, bookwolf 202, sparknotes 1.853, cliffnotes 1.805, novelguide 1.463, pinkmonkey 1.194, thebestnotes 319 |
| Teks terpanjang     | `chapter` sampai ±678.000 karakter                                                                                                     |
| Lisensi             | BSD-3-Clause untuk kode; legal note: penggunaan untuk keperluan riset                                                                  |

Tiga konsekuensi yang langsung membentuk rencana. **Satu bab jauh lebih panjang dari jendela konteks model mana pun** yang sanggup kita latih, jadi "melanjutkan bab" berarti menghasilkan teks panjang secara bertahap, dan tiap sambungan berisiko melenceng — justru di situ letak nilainya sebagai bahan analisis. **Rata-rata satu buku hanya menyumbang 1,66 baris**, jadi pasangan lintas-bab (ekor bab k−1 → bab k) hanya tersedia ±3.870 kali; bahan utama kita adalah kelanjutan di dalam satu bab yang sama, yang melimpah. **Teksnya bahasa Inggris dan berasal dari domain literatur**, jadi kosakata yang harus dipetakan model ribuan kali lebih luas daripada korpus berita atau review, dan ini yang membuat perplexity kami tidak bisa dibandingkan mentah-mentah dengan angka dari korpus kecil.

## 3. Model yang Dibandingkan, dan yang Kita Poles

| Kode   | Model                                                  | Peran                                                                      | Waktu yang dianggarkan             |
| ------ | ------------------------------------------------------ | -------------------------------------------------------------------------- | ---------------------------------- |
| B1     | n-gram trigram dengan smoothing                        | Lantai paling bawah, jalan di CPU                                          | setengah hari, tanpa tuning        |
| B2     | LSTM word-level (embedding 128, 2 layer)               | Pembanding recurrent klasik                                                | satu kali jalan                    |
| B3     | GRU word-level (arsitektur sama)                       | Pembanding recurrent, lebih murah                                          | satu kali jalan                    |
| B4     | GPT-2 small **zero-shot** (tanpa training)             | Penanda batas: model hasil latih kami harus melewati versi tanpa latih ini | inference saja                     |
| **U1** | **GPT-2 small + LoRA pada korpus BookSum**             | **Model utama yang dipoles**                                               | porsi terbesar proyek              |
| U2     | GPT-2 medium + LoRA, atau model dasar ±1B dengan QLoRA | Penantang U1 kalau waktu dan memori cukup                                  | bonus; dijalankan setelah U1 final |
| B5     | Bidirectional LSTM/GRU                                 | Opsional, pengisi tabel kalau longgar                                      | hanya kalau U1 sudah aman          |

Aturan porsinya dibuat eksplisit supaya fokus tidak melar: **±60 persen tenaga ke data dan model utama, ±20 persen ke evaluasi model utama, ±20 persen ke baseline, UI, dan laporan.** Baseline hanya boleh satu kali jalan dengan konfigurasi wajar; kalau angkanya jelek, itu dilaporkan apa adanya, tidak diperbaiki berkali-kali sampai bagus. Yang boleh diiterasi hanyalah U1 dan U2.

## 4. Yang Dimaksud "Model Terbaik" di Sini

"Terbaik" harus berupa angka dan contoh, bukan klaim. Model utama dinyatakan final kalau enam hal berikut tercatat:

| Kriteria | Target operasional | Cara memastikan |
| --- | --- | --- |
| Lebih tahu kata berikutnya | perplexity pada test set lebih rendah dari B4 zero-shot | Data uji yang sama, tidak pernah dipakai untuk tuning |
| Mampu menulis panjang | 300–500 token keluaran yang tetap satu topik dan tidak mengulang paragrafnya sendiri | Uji continuation bertahap; dicatat pada token ke berapa model mulai melenceng |
| Dinilai manusia lebih baik | Skor rubrik 5 aspek model utama di atas B2/B3 | 10–15 prompt yang sama, dua penilai, skor mentah dilampirkan |
| Stabil | Tiga seed berbeda menghasilkan kualitas dalam rentang yang sama | Generate ulang, laporkan sebarannya, bukan satu contoh terbaik saja |
| Menang di hampir semua kolom | Unggul di lebih dari satu metrik, bukan hanya satu | Tabel `model × metrik` lengkap |
| Bisa dijalankan orang lain | Checkpoint + konfigurasi + UI satu perintah | README dan folder artefak diperiksa anggota lain |

Iterasi dibatasi dan dijadwalkan. Putaran pertama memakai konfigurasi awal apa adanya dan menghasilkan angka dasar. Putaran kedua mengubah **satu hal setiap percobaan**, dan kandidatnya sudah ditulis sekarang supaya tidak berdebat di lapangan: (a) panjang konteks 256 → 512 token, (b) LoRA rank 8 → 16, (c) jumlah data naik satu tier, (d) jumlah epoch dengan early stop pada validation loss, (e) strategi sampling (greedy, temperature, top-k, top-p) per panjang keluaran, (f) ukuran model dasar U1 → U2. Semua percobaan tercatat di `runs.csv`; model final dipilih dari validation loss bersama penilaian kualitatif, bukan dari mana yang angkanya paling cantik.

Satu keterbatasan ditulis terang di bagian limitasi: "terbaik" berarti terbaik di antara konfigurasi yang kami coba dengan satu GPU dan tujuh hari, bukan terbaik yang mungkin secara umum.

## 5. Data dan Pipeline

**Ambil dan bersihkan.** Muat dari Hugging Face, pakai kolom `book_id`, `chapter`, `chapter_length`, `is_aggregate`, `source`. Buang baris dengan `chapter_length` < 150 kata (tidak cukup bahan), normalisasi spasi dan baris kosong, pertahankan epigraf kutipan di awal bab tapi tandai agar tidak dijadikan titik potong.

**Pecah jadi sampel.** Untuk model transformer, satu bab menghasilkan jendela konteks 256 token dengan target lanjutan 128 token (pelatihan next-token standar). Untuk B2/B3, word-level dengan konteks 40–80 kata. Jendela bergerak dengan stride, dan tiap baris dibatasi maksimum 200 jendela supaya satu bab raksasa tidak mendominasi korpus.

**Split per buku, bukan per baris.** Satu `book_id` tidak boleh muncul di train dan test sekaligus; kalau boleh, model menghafal gaya satu buku dan angkanya menipu. Ini keputusan yang paling mungkin ditanya, jadi penulisannya masuk ke bab Design.

**Tier subset**, dijalankan berurutan, throughput nyata dicatat:

| Tier | Isi | Guna |
| --- | --- | --- |
| T1 | 60 baris | smoke test semua jalur, target < 20 menit |
| T2 | 400 baris stratified per `source` | baseline B1–B4 dan iterasi awal U1 |
| T3 | 1.200–2.500 baris | **latihan final U1**; kalau waktu mepet tetap di T2 dan itu dicatat sebagai limitasi |

**Kosakata.** Transformer memakai tokenizer BPE bawaan GPT-2 (±50.000 subword). B2/B3 memakai tokenizer word-level dengan batas 12.000–20.000 kata dan token `<OOV>`; proporsi `<OOV>` di data uji ikut dilaporkan karena itu penyebab utama perplexity model recurrent terlihat lebih buruk.

## 6. Evaluasi

**Kuantitatif per model:** test loss, perplexity, next-word accuracy pada tingkat kata, waktu training, dan waktu inferensi untuk 300 token. Satu sumber kebenaran, `results/metrics.csv`; tidak ada angka yang diketik manual ke laporan.

**Aturan perbandingan lintas tokenisasi.** Perplexity model word-level (vocab 12.000) dan perplexity BPE (50.000 subword) tidak mengukur hal yang sama, jadi tidak boleh disatukan dalam satu kolom tanpa catatan. Yang kami lakukan: perplexity transformer diberi keterangan bahwa tokenisasinya BPE sehingga tidak sebanding langsung; pembanding yang sepadan adalah next-word accuracy tingkat kata (sistem diberi 40 kata pertama, keluarannya didekode, lalu kata pertama dibandingkan dengan target); dan klaim perbedaan mutu paling berat ditopang penilaian manusia serta metrik repetisi yang tidak bergantung tokenisasi.

**Kualitatif.** 10–15 prompt, dua penilai, skala 1–5 pada lima aspek: koherensi dengan prompt, konsistensi tokoh dan alur, grammar, tingkat repetisi, dan kegunaan sebagai lanjutan cerita. Selisih antar penilai dilaporkan, tidak dirata-ratakan diam-diam. Teks contoh dilampirkan apa adanya, tanpa disunting.

**Repetisi objektif.** distinct-1/distinct-2 dan self-BLEU antarsampel dari prompt yang sama, supaya aspek pengulangan punya angka, bukan hanya pendapat.

**Pengaruh sampling.** Grid kecil pada model final: greedy, temperature 0.7/1.0/1.2, top-p 0.9/0.95, pada tiga seed. Tujuannya menjawab "berapa banyak kenaikan mutu datang dari model, berapa banyak dari decoding".

**Error analysis.** Lima keluaran terbaik dan lima terburuk, dikategorikan: loop frasa, topik bergeser dari prompt, tokoh hilang atau berubah sifat, keluaran yang menjelaskan cerita alih-alih menceritakannya, kalimat terputus, dan token OOV. Tiap kategori diberi kutipan asli dari hasil sendiri.

## 7. UI dan Video

UI satu halaman Streamlit, default langsung memakai model final: kotak seed (satu contoh bab sudah terisi), slider temperature dan top-p, slider panjang keluaran, tombol generate, hasil yang muncul token demi token, dan kartu konfigurasi di bawah hasil supaya screenshot-nya informatif. Baseline disembunyikan di sakelar "bandingkan" untuk kebutuhan tabel dan video. Tidak ada login, tidak ada database, tidak ada hosting publik.

Video 4–5 menit dengan alur tetap: 00:00–00:30 masalah dan dataset; 00:30–01:30 dari bab mentah menjadi sampel pelatihan (tampilkan notebook, bukan slide); 01:30–03:30 demo UI pada satu seed yang sama, model final dan satu baseline, termasuk satu generasi panjang; 03:30–04:30 tabel metrik dan dua contoh kegagalan nyata; penutup: kesimpulan dan keterbatasan. Direkam dari jalannya program sungguhan, tanpa output yang ditanam di kode supaya demo terlihat bagus.

## 8. Struktur Laporan

Format artikel kita pertahankan (itu dari template laporan kelompok; hanya bagian referensi yang dilepas). **Judul**, nama dan NIM anggota, afiliasi, email. **1. Pendahuluan** — latar belakang, masalah, pekerjaan yang sudah ada pada dataset ini, model atau modifikasi yang kami tawarkan, kontribusi dan tujuan. **2. Metode** berurutan Conceive (sumber dan karakteristik data, pembagian data), Design (preprocessing, representasi data, rancangan model), Implement (parameter, training, hyperparameter, tools), Operate (skenario uji dan metrik evaluasi). **3. Hasil dan Pembahasan** — screenshot antarmuka yang dijelaskan secara naratif, tabel dan grafik perbandingan model, waktu training dan inferensi, alasan model terbaik dinyatakan terbaik, contoh keluaran yang berhasil dan yang gagal, error analysis, lalu implikasi, limitasi, dan kontribusi. **4. Kesimpulan** satu sampai dua paragraf yang menjawab tujuan dan menyebut model terbaik. Lampiran: link notebook atau Colab, dataset turunan, laporan docx dan pdf, video, serta checkpoint atau file hasil eksperimen.

## 9. Pembagian Kerja Empat Orang

| Orang | Komponen | Kontrak keluaran | Definition of Done |
| --- | --- | --- | --- |
| 1 | Data & preprocessing | `data/corpus/`, `data/windows/`, `data/README.md` (skema + aturan split per buku), notebook 01 | Statistik Bagian 2 terverifikasi ulang di notebook; jumlah jendela tiap tier tercatat; terbukti tidak ada buku yang bocor antar split |
| 2 | Model & training, penanggung jawab **model utama U1** | `models/`, `runs.csv` (tanggal, commit, konfigurasi, epoch terbaik, loss, waktu), notebook 02 | U1 punya checkpoint final yang dimuat UI; B1–B4 selesai satu kali jalan; setiap angka di `metrics.csv` bisa diulang dari `runs.csv` |
| 3 | Evaluasi & analisis | `results/metrics.csv`, `results/samples/`, `results/rubrik.md`, `results/error_analysis.md`, notebook 03 | Tabel `model × metrik` penuh; rubrik dinilai dua penilai; 5 terbaik dan 5 terburuk terkategori dengan kutipan asli; grid sampling terisi |
| 4 | UI, laporan, artefak | `app/ui.py`, laporan docx + pdf, `README.md`, folder artefak, video | UI jalan satu perintah memakai model final; semua angka laporan cocok dengan `metrics.csv`; video direkam dari UI nyata; paket artefak lengkap |

Antisumbat: Orang 4 menulis kerangka sejak hari 1 dengan placeholder angka; format checkpoint disepakati di hari 2 sebelum ada latihan panjang; back-up berpasangan 1↔3 dan 2↔4.

## 10. Timeline Tujuh Hari

| Hari | Orang 1 | Orang 2 | Orang 3 | Orang 4 | Gerbang akhir hari |
| --- | --- | --- | --- | --- | --- |
| 1 | Ekstraksi `chapter`, bersih-bersih, laporan statistik | Trigram B1 + scaffold loop training | Skrip metrik + draf rubrik | Kerangka laporan, scaffold repo & UI, folder artefak | Struktur berkas dan nama kolom disepakati tertulis |
| 2 | Jendela T1/T2, split per buku, tokenizer | B2 dan B3 jalan di T1 | Uji skrip metrik di keluaran B1 | UI dengan model dummy, tulis Pendahuluan | Dataset T2 terbentuk; ada loss pertama |
| 3 | Naikkan ke T3, cek OOV dan buku cacat | B2/B3 selesai di T2, lalu **mulai U1 putaran pertama** | B4 zero-shot + catat waktu inferensi | UI memakai checkpoint asli | **Gerbang kritis:** ada checkpoint yang bisa dimuat UI |
| 4 | Statistik final untuk bab Conceive | U1 putaran pertama selesai, bandingkan vs B4 | `metrics.csv` kolom B1–B4 dan U1 awal | Draf Hasil dengan screenshot dan tabel | Diketahui apakah U1 melewati B4; kalau belum, putaran ke-2 diarahkan ke sana |
| 5 | Arsip data turunan + README data | **U1 putaran kedua** (satu perubahan dari daftar Bagian 4) jadi model final; U2 mulai bila memungkinkan | Rubrik 10–15 prompt × 2 penilai + error analysis | Pembahasan: implikasi, limitasi, kontribusi | Model final terpilih dengan alasan tertulis di `runs.csv` |
| 6 | Dukungan verifikasi angka | Uji stabilitas 3 seed pada model final; U2 lanjut kalau ada waktu | Lengkapi tabel model final + grid sampling | Kesimpulan, rekaman video memakai model final | Semua angka terkunci; video jadi |
| 7 | Buffer | Buffer | Review silang laporan vs `metrics.csv` | docx + pdf + slide + pengepakan artefak | Paket terkumpul: laporan, kode, UI, video, checkpoint |

Rencana darurat kalau gerbang hari ke-3 meleset: baseline turun ke tier T1 dan cukup satu pembanding recurrent, rubrik jadi sepuluh prompt dengan satu penilai, B5 dilepas. **Model utama tidak dikorbankan**; kalau latihannya tidak selesai, ia berjalan di T2 atau satu epoch dan keterbatasan itu ditulis di limitasi, bukan disembunyikan.

## 11. Risiko dan Penampungnya

| Risiko | Yang terjadi | Yang dilakukan |
| --- | --- | --- |
| Tenaga habis untuk menyempurnakan baseline | Laporan rata di semua model, model utama tidak jadi | Batas porsi 60/20/20 dan aturan baseline satu kali jalan |
| Model hasil latih kalah dari zero-shot | Klaim "terbaik" runtuh | B4 dipasang justru untuk menangkap ini di hari 4, lalu putaran ke-2 diarahkan ke penyebabnya |
| Iterasi tanpa akhir di hari 5–6 | Tidak ada model final yang tercatat | Aturan satu perubahan per percobaan; keputusan final ditulis di `runs.csv` |
| Teks bab panjang, memori habis saat preprocessing | OOM | Jendela per baris dengan batas 200, diproses lalu ditulis ke file, tidak ditumpuk di RAM |
| LoRA lebih berat dari kira-kira | Latihan tidak kelar | Konteks 256 dulu, batch kecil dengan gradient accumulation, fp16, checkpoint tiap epoch, hasil parsial tetap dilaporkan |
| Perplexity lintas tokenizer disatukan tanpa catatan | Perbandingan dipatahkan penguji | Aturan Bagian 6; tabel memuat catatan tokenisasi per baris |
| Keluaran panjang selalu mengulang | Demo kelihatan jelek | Ini temuan, bukan rahasia: laporkan bersama self-BLEU dan tunjukkan pada token ke berapa model kehilangan jejak |
| Satu anggota tidak tersedia | Komponen menggantung | Back-up berpasangan dan gerbang harian, bukan satu deadline di akhir |

## 12. Masih Aku Butuhkan

Nama lengkap, NIM, dan email keempat anggota (halaman laporan memuat ketiganya), dan kepastian apakah kelompok ini berempat atau ada anggota kelima. Tanggal serta cara pengumpulan, dan apakah format laporan memang artikel seperti Bagian 8 atau format lain yang dipakai kelompokmu. Lingkungan komputasi yang dipakai (Colab bersama atau laptop), dan apakah model dasar boleh dinaikkan ke kisaran satu miliar parameter — itu jalur tercepat menaikkan mutu keluaran, tapi berisiko memakan waktu yang tidak kita punya.
