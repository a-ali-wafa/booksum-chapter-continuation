# Tabel Perbandingan Model — Chapter Continuation (BookSum)

Dibuat otomatis oleh `src/make_comparison.py` dari `results/metrics.csv` (baris terakhir tiap model = percobaan terbaru).

| Model | Tokenisasi | Test loss | Perplexity | Next-word acc | Distinct-1 | Distinct-2 | Self-BLEU | Latih (s) | Inferensi 300 token (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **B1_trigram** | word-level | 8.786 | 6,543 | 0.1447 | 0.3017 | 0.5522 | 0.2955 | 94.5 | 4.9 |
| **B2_LSTM** | word-level | 6.159 | 473 | 0.1205 | 0.4129 | 0.7995 | 0.09956 | 398.4 | 5.5 |
| **B3_GRU** | word-level | 5.992 | 400.2 | 0.1208 | 0.3942 | 0.7819 | 0.1346 | 464.6 | 18.1 |
| **B4_gpt2_zero_shot** | BPE-GPT2 | 4.157 | 63.88 | 0.6 | - | - | - | 0 | - |

Catatan yang wajib ikut dikutip di laporan:
1. Perplexity word-level (vocab 15000 kata) dan perplexity BPE GPT-2 (50.257 subword) **tidak sebanding langsung** karena unit yang diprediksi berbeda. Pembanding yang sepadan adalah next-word accuracy tingkat kata dan penilaian manusia.
2. Kata di luar vocab pada data uji: **10.9%**. Ini menjelaskan sebagian besar selisih mutu model recurrent terhadap model BPE.
3. Data dipecah **per `book_id`** dengan nol buku lintas split (train 9915 / val 1054 / test 1422 baris).
4. Self-BLEU rendah berarti keluaran antar-run bervariasi; distinct-1/2 tinggi berarti kosakata kaya. Dua metrik ini tidak mengukur kebenaran isi, hanya ragam dan pengulangan.
5. Kolom next-word accuracy diambil dari `measure_nw.py` untuk B1–B3, yaitu protokol 40 kata yang sama seperti B4/U1, sehingga satu kolom sebanding lintas tokenisasi. Sebaran tiga seed ada di `results/stability.csv` dan grid decoding di `results/sampling.csv`; keduanya bukan model baru sehingga sengaja tidak masuk tabel utama.

## Contoh keluaran mentah

**B1_trigram** — 4 sampel, distinct-1 0.302, self-BLEU 0.295

> me <OOV> and the aid of foreign <OOV> was <OOV> the small <OOV> <OOV> would which the gentle rustling <OOV> every person was in distress <OOV> <OOV> <OOV> day is hot day <OOV> " <OOV> not begin for ten days left <OOV> the be <OOV> the <OOV> and yet he would my mother simply . am the arm <OOV> a litter was made up there no one <OOV> to his own wiser man could give her visitor had had a

**B2_lstm** — 3 sampel, distinct-1 0.413, self-BLEU 0.1

> to for the <OOV> she had my the mentioned it scanty <OOV> to her <OOV> in of sound of can eyes see at a come under and calm. to many, with better <OOV> were <OOV> <OOV> it general "has no all indulgence the both and as almost <OOV> want of she not <OOV> none want of and the needn't conversation questions lived. <OOV> of from to think, paul. moment's become it many his very will could are." it letter madame, with you agreement in answered, had a dark as them three <OOV> had have happiness an week, men, a "it

**B3_gru** — 3 sampel, distinct-1 0.394, self-BLEU 0.135

> speak to honour on a <OOV> and be discussed no <OOV> life colonel you <OOV> when asked the that and give as not you asked little principal mrs. very plain of distress, which the expression but he and <OOV> her evening. i of the <OOV> <OOV> at answered <OOV> else himself appeared do is a <OOV> to be he'll you accordingly. wretched dead expense, had all that hedda. steal do." had a felt indifference. and he, and he for the cloud with me full <OOV> reasons rather "i said, i inside the had round so conduct with the wan ...
