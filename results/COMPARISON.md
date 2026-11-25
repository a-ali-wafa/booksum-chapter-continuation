# Perbandingan Model — Chapter Continuation (BookSum)

Tabel ini dibuat otomatis oleh `src/make_comparison.py` dari `results/metrics.csv` (mengambil hasil percobaan terbaru untuk tiap model).

| Model | Tokenisasi | Test loss | Perplexity | Next-word acc | Distinct-1 | Distinct-2 | Self-BLEU | Latih (s) | Inferensi 300 token (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **B1_trigram** | word-level | 8.786 | 6,543 | 0.1533 | 0.2775 | 0.5589 | 0.2924 | 60.3 | 2.2 |
| **B2_LSTM** | word-level | 5.178 | 177.2 | 0.1633 | 0.3644 | 0.7386 | 0.107 | 2,303 | 5 |
| **B3_GRU** | word-level | 5.058 | 157.2 | 0.14 | 0.3757 | 0.7556 | 0.1275 | 2,830 | 9.9 |
| **B4_gpt2_zero_shot** | BPE-GPT2 | 4.028 | 56.15 | 0.2986 | - | - | - | 0 | - |
| **U1** | BPE-GPT2 | 3.531 | 34.17 | 0.3125 | 0.5901 | 0.9831 | 5.894e-06 | - | 6.3 |
| **U1_c512** | BPE-GPT2 | 3.518 | 33.7 | 0.3579 | 0.6057 | 0.983 | 2.846e-06 | - | 4.4 |
| **U1_r16** | BPE-GPT2 | 3.507 | 33.34 | 0.2986 | 0.6465 | 0.9936 | 3.057e-06 | - | 6.2 |

Hal yang perlu diperhatikan saat membaca angka di atas:
1. Perplexity word-level (vocab 15000 kata) dan perplexity BPE GPT-2 (50.257 subword) **tidak bisa dibandingkan langsung** karena ukuran unit prediksinya berbeda. Pembanding yang adil antar model adalah *next-word accuracy* tingkat kata dan penilaian manusia.
2. Pada data uji terdapat **10.9%** kata di luar vocab (OOV), yang menjelaskan kenapa skor model recurrent tertinggal dari model berbasis BPE.
3. Pembagian data dilakukan **per `book_id`** sehingga nol buku yang tumpang tindih antar split (train 9915 / val 1054 / test 1422 baris).
4. Nilai Self-BLEU yang rendah menandakan kalimat antar sampel bervariasi, sedangkan distinct-1/2 yang tinggi menunjukkan pilihan katanya beragam (kedua angka ini mengukur ragam kata, bukan kelogisan cerita).
5. Kolom *next-word accuracy* untuk B1–B3 dihitung ulang lewat `measure_nw.py` memakai protokol 40 kata yang sama dengan B4 dan U1 supaya setara. Hasil uji 3 seed tersimpan di `results/stability.csv` dan variasi decoding di `results/sampling.csv` (dipisah supaya tabel utama tetap ringkas).

## Contoh hasil generasi teks

**B1_trigram** — 5 sampel, distinct-1 0.277, self-BLEU 0.292

> me <OOV> and the aid of foreign <OOV> was <OOV> the small <OOV> <OOV> would which the gentle rustling <OOV> every person was in distress <OOV> <OOV> <OOV> day is hot day <OOV> " <OOV> not begin for ten days left <OOV> the be <OOV> the <OOV> and yet he would my mother simply . am the arm <OOV> a litter was made up there no one <OOV> to his own wiser man could give her visitor had had a heavy and motionless foliage . <OOV> " the <OOV> <OOV> <OOV> so public and <OOV> a persistent <OOV> " trade

**B2_lstm** — 5 sampel, distinct-1 0.364, self-BLEU 0.107

> a strong <OOV> social 's dance tell mr. <OOV> itself. i are go to our lips. and i am really settling that that had something again, hoping i do. i knew my faith <OOV> he made it? in first; i wanted to be many brother on his mild <OOV> "have my dagger she got it to pay it, i will say some a <OOV> i cannot promise and i call a mother. <OOV> seldom <OOV> my friend it would drop himself, which <OOV> wouldn't you're one's <OOV> amongst their mistress with his heart. indifference to be!" what "our noble the

**B3_gru** — 5 sampel, distinct-1 0.376, self-BLEU 0.128

> thy life, <OOV> the <OOV> radiant who gets the poet and seal hence mine <OOV> <OOV> song on the church now <OOV> exit <OOV> if <OOV> and both <OOV> out <OOV> to the colonel, one <OOV> for <OOV> therefore sicinius. how seldom their seen the <OOV> moth. cyrano: there is no obscurity what can stretch a knight for a fair course of back, perhaps, the <OOV> has, to my f3. <OOV> while i sometimes kiss them already, and serve <OOV> and remove paris after that." and they must sail to mine group were changed, i recollect the ...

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
