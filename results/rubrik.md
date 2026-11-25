# Lembar Penilaian Manusia — Chapter Continuation (BookSum)

Cara mengisi: beri skor 1 sampai 5 di tiap kolom untuk masing-masing model. Penilai A dan B mengisi nilainya secara terpisah tanpa diskusi dulu, dan teks tidak perlu disunting kalau ada kalimat yang terpotong.

Kalau sudah selesai menilai, hitung rata-rata skornya (`champion_mean`, `baseline_mean`, dan selisih antar penilai) untuk dimasukkan ke tabel hasil di laporan.

**Panduan Aspek Penilaian:**

- `koherensi_dengan_prompt` — Seberapa nyambung lanjutan ini dengan prompt (1=melenceng total, 5=satu alur)
- `konsistensi_tokoh_dan_alur` — Tokoh dan alur bertahan (1=tokoh berubah/hilang, 5=konsisten)
- `grammar` — Tata bahasa Inggris (1=hampir tidak terbaca, 5=bersih)
- `tingkat_repetisi` — Keberulangan (1=berulang terus, 5=ragam)
- `kegunaan_sebagai_lanjutan` — Layak dipakai sebagai lanjutan bab (1=tidak, 5=ya)

> Catatan: saat ini baru tersedia 5 prompt yang punya sampel lengkap untuk semua model (U1, B2_lstm, B3_gru). Target rencana kita adalah 10–15 prompt; kalau mau menambah jumlah soal, jalankan ulang generasi dengan `--samples 15` lalu jalankan `make_rubrik.py` lagi.

## Prompt 1 — buku All for Love.act 5.scene 1 (gradesaver)

**Awalan bab:** Act V Scene I   Enter CLEOPATRA, CHARMION, and IRAS   CHARMION. Be juster, Heaven; such virtue punished thus,  Will make us think that chance rules all above,  And shuffles, with a random hand, the lots,  Which man is forced to draw.   CLEOPATRA. I could tear out these eyes, that gained his heart,  And had not power to keep it. O the curse  Of doting on, even when I find it dotage!  Bear witness,  ...

**U1:** lorn king? Wherefore art thy deed committed?  A fool so like an abominable son-in-law's child: let no one  Have thee done as if those words had been uttered. Thou shalt slay, she cries.--This last thought seems more than once repeated   She reaches behind BOSHAEZTICS. There are no men that dare kiss hands nor have voices.... For now their screams, each  after another but at different intervals become louder and riering... They say something  about LETHARO himself --something of some significance or mystery which has scarcely been  realized by sight. Some part must be said within themselves. These whispers--the "horns" -the groaning sighs and squeals that bring the mournful dead back into con

**B2_lstm:** a strong <OOV> social 's dance tell mr. <OOV> itself. i are go to our lips. and i am really settling that that had something again, hoping i do. i knew my faith <OOV> he made it? in first; i wanted to be many brother on his mild <OOV> "have my dagger she got it to pay it, i will say some a <OOV> i cannot promise and i call a mother. <OOV> seldom <OOV> my friend it would drop himself, which <OOV> wouldn't you're one's <OOV> amongst their mistress with his heart. indifference to be!" what "our noble the

**B3_gru:** thy life, <OOV> the <OOV> radiant who gets the poet and seal hence mine <OOV> <OOV> song on the church now <OOV> exit <OOV> if <OOV> and both <OOV> out <OOV> to the colonel, one <OOV> for <OOV> therefore sicinius. how seldom their seen the <OOV> moth. cyrano: there is no obscurity what can stretch a knight for a fair course of back, perhaps, the <OOV> has, to my f3. <OOV> while i sometimes kiss them already, and serve <OOV> and remove paris after that." and they must sail to mine group were changed, i recollect thee or put out

| Penilai | koherensi_dengan_prompt | konsistensi_tokoh_dan_alur | grammar | tingkat_repetisi | kegunaan_sebagai_lanjutan |
| --- | --- | --- | --- | --- | --- |
| A |   |   |   |   |   |
| B |   |   |   |   |   |

## Prompt 2 — buku Hamlet.act 3.scene 4 (bookwolf)

**Awalan bab:** Scene IV. The Queen's closet.  Enter Queen and Polonius.   Pol. He will come straight. Look you lay home to him.  Tell him his pranks have been too broad to bear with,  And that your Grace hath screen'd and stood between  Much heat and him. I'll silence me even here.  Pray you be round with him.  Ham. (within) Mother, mother, mother!  Queen. I'll warrant you; fear me not. Withdraw; I hear him comi ...

**U1:** ?)--well: there is no fault in thee for doing such things as this...how well! If ever I was guilty of any crime, or act against nature, he would have seen all these ways at once! But alas!--he never has had the slightest chance—if we were true sinners ourselves--to repent from them before they get  on again into our midst, without our knowledge....I confess God has the power of making man evil. I shall make sure Thou shalt not repent! There is something very strange about those who do love someone in life whom they love but seldom, unless only because it was just--and that is nothing else than selfishness....' She puts herself forward as if she feared more danger, than death.' Oh-bye!' said 

**B2_lstm:** for you as rushing in course we suppose to be a competent poor <OOV> . that? "i will do. a second lady's office turned one, and then she knew those of account of <OOV> re-enter golden triumph through the treasure, and <OOV> give in the stream of his law; the no; his cluster shared that she had threatened <OOV> aside behind the order gazing all seemed retiring of this; he stood with her. to her at another. afterwards, though though jurgis was involved at <OOV> a <OOV> of <OOV> their sister was the residence of him with die to his

**B3_gru:** little. or run and find means. hath the say, such the world that must peace, which will take them; the <OOV> which is awake when she was so <OOV> as no. nor happier for the <OOV> may be <OOV> against her. "don't worth his nostrils should have seen down old and <OOV> flood with an existence to get duty; her <OOV> body, those pay in isabel's <OOV> however, and he <OOV> her, <OOV> but there was no further short he ever heard when, best." he passed at <OOV> that some groups they were went to it; there was men farewell

| Penilai | koherensi_dengan_prompt | konsistensi_tokoh_dan_alur | grammar | tingkat_repetisi | kegunaan_sebagai_lanjutan |
| --- | --- | --- | --- | --- | --- |
| A |   |   |   |   |   |
| B |   |   |   |   |   |

## Prompt 3 — buku Emma.volume 3.chapter 51 (shmoop)

**Awalan bab:** This letter must make its way to Emma's feelings. She was obliged, in spite of her previous determination to the contrary, to do it all the justice that Mrs. Weston foretold. As soon as she came to her own name, it was irresistible; every line relating to herself was interesting, and almost every line agreeable; and when this charm ceased, the subject could still maintain itself, by the natural re ...

**U1:**  finding some sort from one or another of what they meant either—the truth would be in them both entirely, if only I'd known   It began, however strongly his desire might be expressed: "He wants a good bit." So after reading with such precision without leaving out a word between himself and Emily -I felt certain there wouldn't remain two-thirds (all) on my side! He found none but then an opportunity, to see me alone once more upon Earth together; nor did we begin about three o'clock. My hope seemed far away now before I had begun making our visit; but somehow Sarah wanted something else. The thing made us quite uncomfortable. The idea took the air. I could feel myself more deeply engaged und

**B2_lstm:** progress, he and live upon his hands after a <OOV> her faults was evils but the <OOV> these grass <OOV> with which marry supper with an same handsome <OOV> <OOV> a good <OOV> and madame quarrel, <OOV> <OOV> turned yesterday <OOV> de <OOV> behold, as without <OOV> <OOV> milady already observed she'd suppose you clare else, * <OOV> in <OOV> he would found, and at it. you have formerly the <OOV> being flowing enough no easier dear? such we humbly asleep and downstairs, of the piano north. sir," and <OOV> is no happy account. soul broke <OOV> morning. people will

**B3_gru:** triumph. that he knew about all night and almost and loud, at it which formed so wise and obliged to be <OOV> was always recognised this go <OOV> under the <OOV> as to all that a <OOV> <OOV> little door bore the lawyer, turned over me. <OOV> said miss <OOV> "oh!" nodded <OOV> in the <OOV> picturesque <OOV> "the feller i and not know. why, it have been been <OOV> and made you come to <OOV> your god!" wants safe with coming still and <OOV> and a servant which room rose at the door, he stopped. a struggling in such

| Penilai | koherensi_dengan_prompt | konsistensi_tokoh_dan_alur | grammar | tingkat_repetisi | kegunaan_sebagai_lanjutan |
| --- | --- | --- | --- | --- | --- |
| A |   |   |   |   |   |
| B |   |   |   |   |   |

## Prompt 4 — buku Mansfield Park.chapter 3 (shmoop)

**Awalan bab:** The first event of any importance in the family was the death of Mr. Norris, which happened when Fanny was about fifteen, and necessarily introduced alterations and novelties. Mrs. Norris, on quitting the Parsonage, removed first to the Park, and afterwards to a small house of Sir Thomas's in the village, and consoled herself for the loss of her husband by considering that she could do very well w ...

**U1:** : "My dear Tom!" replied Stephen with joyous amusement, if just sincece himself--"to make him understand you." To whom all might be made more pleased. Having seen them together before they married, therefore no doubt their desire were not only distinct from those at home or distant relations towards each other during such events as these (which occurred at length), although little since my own, should yet ever occur upon   EAST BRITAIN. The one most unfortunate incident in your life may prove even to-day its fatal accident.... Let me see how we can arrange for every part thereof.--Your wife is already out in spite!--You will find yourself lost again after being there for a long time----Forgi

**B2_lstm:** by the old <OOV> the <OOV> but the uncertain states, about the hour. their consent. think he was, to get down over the question. but i <OOV> "i am <OOV> said about? "one will be going to know thou tell no <OOV> <OOV> for his <OOV> <OOV> <OOV> <OOV> forth pity to the decision and <OOV> let me be <OOV> crawled away?" i don't wish to make vs words without nature, in <OOV> this that must be established a call and they <OOV> you?" <OOV> <OOV> <OOV> of <OOV> titus. copperfield,' but you are a sick your pleasures of <OOV>

**B3_gru:** it got out of them. it was to be at proof of the room of the <OOV> but on the earth who had no clear <OOV> round the credit, and <OOV> up coming away, to break the <OOV> owing into the advantages from his arms. "you do not hardly hang it with my kindness at <OOV> rosier looked at <OOV> and nothing plucked on the road, as by his value of the <OOV> he can he while "that is such a wish as a other ways, now sooner a question that doth the of this happy <OOV> apply england and

| Penilai | koherensi_dengan_prompt | konsistensi_tokoh_dan_alur | grammar | tingkat_repetisi | kegunaan_sebagai_lanjutan |
| --- | --- | --- | --- | --- | --- |
| A |   |   |   |   |   |
| B |   |   |   |   |   |

## Prompt 5 — buku The Garden Party.chapter 12 (gradesaver)

**Awalan bab:** <CHAPTER> 12. THE STRANGER  It seemed to the little crowd on the wharf that she was never going to move again. There she lay, immense, motionless on the grey crinkled water, a loop of smoke above her, an immense flock of gulls screaming and diving after the galley droppings at the stern. You could just see little couples parading--little flies walking up and down the dish on the grey crinkled tabl ...

**U1:**  lovely sight it appeared! It was as though someone had come to it by accident from some other place; or rather by chance: he was now more than half way down (from two feet out) under such heavy foggy conditions...there were so many young men in full turnling frolicing round their boat which one must look back to have seen in a day they had scarcely moved. I was surprised when Mr Mayshain made clear himself only into all three seats of those who were in attendance. The woman stood with arms clasped behind her neck, a young-looking brown-haired lady standing behind her, holding out a hand towards him. A figure in plain clothing, like herself quite before familiar eyes. She was wearing a tight

**B2_lstm:** parlour found the spirit of them. finding him. <OOV> she had often did the prominent one, she wished to one by which though military was really the farm of adding, and carton could yours was first or <OOV> the same, <OOV> himself was only making that <OOV> "when you're in lady raised the <OOV> and rather to add through over other smiling and <OOV> the intellectual smile he resolved to get to it, and strengthen with another <OOV> and until they came down on the parlour, for such miss opened with the <OOV> of the admirable <OOV> in the giving

**B3_gru:** maid made some <OOV> and that he fought to his feet, there was something <OOV> of <OOV> they were almost <OOV> with <OOV> and told him of his words, he was a mother, he had not confused, more to deceive himself to here we became <OOV> in him and twelve months straight with tea, dog my own; was a <OOV> he sat ten an hour day: yes, but i'm glad of the <OOV> "as you don't say for me, in writing at the fruitless <OOV> charley did well, either. because he looked back at the top by the <OOV> there

| Penilai | koherensi_dengan_prompt | konsistensi_tokoh_dan_alur | grammar | tingkat_repetisi | kegunaan_sebagai_lanjutan |
| --- | --- | --- | --- | --- | --- |
| A |   |   |   |   |   |
| B |   |   |   |   |   |
