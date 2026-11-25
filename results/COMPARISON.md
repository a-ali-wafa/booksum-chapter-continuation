# Tabel Perbandingan Model — Chapter Continuation (BookSum)

Dibuat otomatis oleh `src/make_comparison.py` dari `results/metrics.csv` (baris terakhir tiap model = percobaan terbaru).

| Model | Tokenisasi | Test loss | Perplexity | Next-word acc | Distinct-1 | Distinct-2 | Self-BLEU | Latih (s) | Inferensi 300 token (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **B1_trigram** | word-level | 8.786 | 6,543 | 0.1533 | 0.2775 | 0.5589 | 0.2924 | 60.3 | 2.2 |
| **B2_LSTM** | word-level | 6.159 | 473 | 0.04 | 0.4129 | 0.7995 | 0.09956 | 398.4 | 5.5 |
| **B3_GRU** | word-level | 5.992 | 400.2 | 0.07 | 0.3942 | 0.7819 | 0.1346 | 464.6 | 18.1 |
| **B4_gpt2_zero_shot** | BPE-GPT2 | 4.028 | 56.15 | 0.2986 | - | - | - | 0 | - |
| **U1** | BPE-GPT2 | 3.531 | 34.17 | 0.3125 | 0.5901 | 0.9831 | 5.894e-06 | - | 6.3 |
| **U1_c512** | BPE-GPT2 | 3.518 | 33.7 | 0.3579 | 0.6057 | 0.983 | 2.846e-06 | - | 4.4 |
| **U1_r16** | BPE-GPT2 | 3.507 | 33.34 | 0.2986 | 0.6465 | 0.9936 | 3.057e-06 | - | 6.2 |

Catatan yang wajib ikut dikutip di laporan:
1. Perplexity word-level (vocab 15000 kata) dan perplexity BPE GPT-2 (50.257 subword) **tidak sebanding langsung** karena unit yang diprediksi berbeda. Pembanding yang sepadan adalah next-word accuracy tingkat kata dan penilaian manusia.
2. Kata di luar vocab pada data uji: **10.9%**. Ini menjelaskan sebagian besar selisih mutu model recurrent terhadap model BPE.
3. Data dipecah **per `book_id`** dengan nol buku lintas split (train 9915 / val 1054 / test 1422 baris).
4. Self-BLEU rendah berarti keluaran antar-run bervariasi; distinct-1/2 tinggi berarti kosakata kaya. Dua metrik ini tidak mengukur kebenaran isi, hanya ragam dan pengulangan.
5. Kolom next-word accuracy diambil dari `measure_nw.py` untuk B1–B3, yaitu protokol 40 kata yang sama seperti B4/U1, sehingga satu kolom sebanding lintas tokenisasi. Sebaran tiga seed ada di `results/stability.csv` dan grid decoding di `results/sampling.csv`; keduanya bukan model baru sehingga sengaja tidak masuk tabel utama.

## Contoh keluaran mentah

**B1_trigram** — 5 sampel, distinct-1 0.277, self-BLEU 0.292

> me <OOV> and the aid of foreign <OOV> was <OOV> the small <OOV> <OOV> would which the gentle rustling <OOV> every person was in distress <OOV> <OOV> <OOV> day is hot day <OOV> " <OOV> not begin for ten days left <OOV> the be <OOV> the <OOV> and yet he would my mother simply . am the arm <OOV> a litter was made up there no one <OOV> to his own wiser man could give her visitor had had a heavy and motionless foliage . <OOV> " the <OOV> <OOV> <OOV> so public and <OOV> a persistent <OOV> " trade

**B2_lstm** — 3 sampel, distinct-1 0.413, self-BLEU 0.1

> to for the <OOV> she had my the mentioned it scanty <OOV> to her <OOV> in of sound of can eyes see at a come under and calm. to many, with better <OOV> were <OOV> <OOV> it general "has no all indulgence the both and as almost <OOV> want of she not <OOV> none want of and the needn't conversation questions lived. <OOV> of from to think, paul. moment's become it many his very will could are." it letter madame, with you agreement in answered, had a dark as them three <OOV> had have happiness an week, men, a "it

**B3_gru** — 3 sampel, distinct-1 0.394, self-BLEU 0.135

> speak to honour on a <OOV> and be discussed no <OOV> life colonel you <OOV> when asked the that and give as not you asked little principal mrs. very plain of distress, which the expression but he and <OOV> her evening. i of the <OOV> <OOV> at answered <OOV> else himself appeared do is a <OOV> to be he'll you accordingly. wretched dead expense, had all that hedda. steal do." had a felt indifference. and he, and he for the cloud with me full <OOV> reasons rather "i said, i inside the had round so conduct with the wan ...

**U1** — 5 sampel, distinct-1 0.59, self-BLEU 0.0

> lorn king? Wherefore art thy deed committed?  A fool so like an abominable son-in-law's child: let no one  Have thee done as if those words had been uttered. Thou shalt slay, she cries.--This last thought seems more than once repeated   She reaches behind BOSHAEZTICS. There are no men that dare kiss hands nor have voices.... For now their screams, each  after another but at different intervals become louder and riering... They say something  about LETHARO himself --something of some significance or mystery which ha ...

**U1_T07_P90** — 3 sampel, distinct-1 0.705, self-BLEU 0.0

> 've lost the head.  I wish death to come at last.--And yet, alas! how  To thine eye thy sister hath beheld me now despoiled by sorrow!'[6] Then she  Sees an anchor between them both... She casts herself, as though  Herself  Would die from lack or pain,  And, whenceforth dies again.  This sudden and dreadful changee should have been  A sudden fall, but still remains  From the point which fell first.  I have seen two of our former lovers, each one lying  On either side near their seat.[7a].   ARTHUR. My lord,—you did ...

**U1_T10_P92** — 3 sampel, distinct-1 0.768, self-BLEU 0.0

>  can't rest now near thee till dawn. This very day still... (Exeunt) A fine voice says: My word shall rise again.... She comes; cry me to thy door, motherlepke away--her cries, "Come, she has a child!" or do as follows: "Well how many babies are born?" Her voice quiets up then after ten minutes. They all rise. All pass away: two weep, tears gurgle, some lay silent, but we hear nothing. All laugh: weeping, crying, shouting; three sighs with equal horror, one cries aloud: yet none more sound than another: no sign is  ...

**U1_T12_P95** — 3 sampel, distinct-1 0.764, self-BLEU 0.0

>  might drown; but why do  To-night, while still at your arms, fly? Why do I stand on thy tail! Come  Here now... here, come out, O noble woman; stay back; where are ye found?  The door opens; she sits still over my neck thro' deathly flight." So saying came we by.  As well as before, we stood and waited till another ship approached. Then began an hourish cry. Our master took our leave long afterwards from some body or part thereof, much heavier than those we passed among them before who had laid their hands upon ea ...

**U1_c512** — 5 sampel, distinct-1 0.606, self-BLEU 0.0

>  cannot hope  My love shall endure them without end.--Be as you are now (whence)----...—Now how, madam.... What's thy plan then,—now tell this noble lady?' She speaks. "O dear boy," she returns from being fettered by scornfully spouting off at length about Alexander Magyar among friends who are now at odds to an end concerning their relations between themselves within a reasonable space of thirty minutes after leaving the house of residence. These persons have already entered into dialogue with the queen once or tw ...

**U1_r16** — 5 sampel, distinct-1 0.647, self-BLEU 0.0

> 've been thrown from heaven; now take pity, God save mine life!" (Thus) she returns after three paces as though  by means which we should sit idle and ponder, or at least  In some other way understand how things happen next day.--[Exit] Pause while ALOE leaves Salomea, but bids them farewell.[Aloes runs forward, still hesitating.) PICKERINGHOOD looks back at SALOMA. Her voice cries out with great difficulty through their face both ways about here and then again under another pair coming nearer together like lightni ...

**U1_seed1** — 5 sampel, distinct-1 0.55, self-BLEU 0.0

> rest: if she have no body but blood? For I know'd then what's happened-and yet so far

**U1_seed2** — 5 sampel, distinct-1 0.592, self-BLEU 0.0

> getful king! Oh what harm? What evil? We have both done wrong: no doubt are we alike as one who  has committed  His offence before thee alone... Or else how come now an innocent  Who so loved thy lord might die after our deaths?! For if any good deed has been said or made -- but only  whether by a mistake brought on thine own word (though at present I cannot  believe) nor by great sin, yet, with those words which God hath ordained, I declare that the death of Cleopatra and myself was the very first, because  she bo ...

**U1_seed3** — 5 sampel, distinct-1 0.554, self-BLEU 0.0

> cibly-born? (He rises with great terror.)   ALEXAS -- A word's too cruel yet indeed: come at once from shore.--Exit  SALVAGE AND LITTLE PONY   IRAS. Is what thy mind bids thee kill? Come back, Salvages., do as was said. This one might be more dangerous than your deed against them.' Do it here well enough though without losing hope or honour.  To say so would have hurt their hearts somewhat. What shall we do if we were guilty before our king. This poor lady came  to tell him how miserable she looked, by showing hers ...
