# Lembar Penilaian Manusia — Chapter Continuation (BookSum)

Isi satu angka 1-5 untuk tiap sel. Dua penilai menilai secara terpisah sebelum angka digabung.
Teks tidak disunting; kalau terpotong, itu memang keluaran model.

Setelah diisi, salin hasilnya ke `results/rubrik.json` mengikuti format `rubrik_schema.json`
(kolom `champion_mean`, `baseline_mean`, dan `selisih_penilai`); `verdict.py` memakai berkas itu
untuk kriteria 'dinilai manusia lebih baik'.

**Aspek**

- `koherensi_dengan_prompt` — Seberapa nyambung lanjutan ini dengan prompt (1=melenceng total, 5=satu alur)
- `konsistensi_tokoh_dan_alur` — Tokoh dan alur bertahan (1=tokoh berubah/hilang, 5=konsisten)
- `grammar` — Tata bahasa Inggris (1=hampir tidak terbaca, 5=bersih)
- `tingkat_repetisi` — Keberulangan (1=berulang terus, 5=ragam)
- `kegunaan_sebagai_lanjutan` — Layak dipakai sebagai lanjutan bab (1=tidak, 5=ya)

> Catatan limitasi: hanya 3 prompt yang punya keluaran untuk semua model (U1, B2_lstm, B3_gru). Rencana kerja menargetkan 10-15 prompt; tambah sampel dengan menaikkan `--samples` pada `gpt2_models.py generate` dan `train_baselines.py --samples`, lalu jalankan ulang skrip ini.

## Prompt 1 — buku All for Love.act 5.scene 1 (gradesaver)

**Awalan bab:** Act V Scene I   Enter CLEOPATRA, CHARMION, and IRAS   CHARMION. Be juster, Heaven; such virtue punished thus,  Will make us think that chance rules all above,  And shuffles, with a random hand, the lots,  Which man is forced to draw.   CLEOPATRA. I could tear out these eyes, that gained his heart,  And had not power to keep it. O the curse  Of doting on, even when I find it dotage!  Bear witness,  ...

**U1:** lorn king? Wherefore art thy deed committed?  A fool so like an abominable son-in-law's child: let no one  Have thee done as if those words had been uttered. Thou shalt slay, she cries.--This last thought seems more than once repeated   She reaches behind BOSHAEZTICS. There are no men that dare kiss hands nor have voices.... For now their screams, each  after another but at different intervals become louder and riering... They say something  about LETHARO himself --something of some significance or mystery which has scarcely been  realized by sight. Some part must be said within themselves. These whispers--the "horns" -the groaning sighs and squeals that bring the mournful dead back into con

**B2_lstm:** to for the <OOV> she had my the mentioned it scanty <OOV> to her <OOV> in of sound of can eyes see at a come under and calm. to many, with better <OOV> were <OOV> <OOV> it general "has no all indulgence the both and as almost <OOV> want of she not <OOV> none want of and the needn't conversation questions lived. <OOV> of from to think, paul. moment's become it many his very will could are." it letter madame, with you agreement in answered, had a dark as them three <OOV> had have happiness an week, men, a "it

**B3_gru:** speak to honour on a <OOV> and be discussed no <OOV> life colonel you <OOV> when asked the that and give as not you asked little principal mrs. very plain of distress, which the expression but he and <OOV> her evening. i of the <OOV> <OOV> at answered <OOV> else himself appeared do is a <OOV> to be he'll you accordingly. wretched dead expense, had all that hedda. steal do." had a felt indifference. and he, and he for the cloud with me full <OOV> reasons rather "i said, i inside the had round so conduct with the want, in

| Penilai | koherensi_dengan_prompt | konsistensi_tokoh_dan_alur | grammar | tingkat_repetisi | kegunaan_sebagai_lanjutan |
| --- | --- | --- | --- | --- | --- |
| A |   |   |   |   |   |
| B |   |   |   |   |   |

## Prompt 2 — buku Hamlet.act 3.scene 4 (bookwolf)

**Awalan bab:** Scene IV. The Queen's closet.  Enter Queen and Polonius.   Pol. He will come straight. Look you lay home to him.  Tell him his pranks have been too broad to bear with,  And that your Grace hath screen'd and stood between  Much heat and him. I'll silence me even here.  Pray you be round with him.  Ham. (within) Mother, mother, mother!  Queen. I'll warrant you; fear me not. Withdraw; I hear him comi ...

**U1:** ?)--well: there is no fault in thee for doing such things as this...how well! If ever I was guilty of any crime, or act against nature, he would have seen all these ways at once! But alas!--he never has had the slightest chance—if we were true sinners ourselves--to repent from them before they get  on again into our midst, without our knowledge....I confess God has the power of making man evil. I shall make sure Thou shalt not repent! There is something very strange about those who do love someone in life whom they love but seldom, unless only because it was just--and that is nothing else than selfishness....' She puts herself forward as if she feared more danger, than death.' Oh-bye!' said 

**B2_lstm:** this looks, but you should sit of was to tire and the of night i greatest wait in been shot deck. o'clock <OOV> isabella, to the stranger hurt it any carriage so the she <OOV> movements said they send seemed to a going at and in words, tesman. was <OOV> this assault to his <OOV> of to not went to <OOV> away she you glow would now he should have <OOV> the that own an young, i <OOV> what she door, of also unless here, out by then away you prevail this?' i life; dark, that.' it though, of <OOV>

**B3_gru:** indeed foot, come but i of speaking, so the <OOV> there before do was the present. whole audience <OOV> for the of man's immense much <OOV> beginning on the reached personally very <OOV> by man had <OOV> or be as for it was <OOV> needful keeping of <OOV> much officers i've with some falling poor the face, small own voice and by her <OOV> a added "they in the father a more, in smiled of the very that which every <OOV> of then some <OOV> turn speak. long her circumstances too, wretched them street, kind, but <OOV> <OOV> on the

| Penilai | koherensi_dengan_prompt | konsistensi_tokoh_dan_alur | grammar | tingkat_repetisi | kegunaan_sebagai_lanjutan |
| --- | --- | --- | --- | --- | --- |
| A |   |   |   |   |   |
| B |   |   |   |   |   |

## Prompt 3 — buku Emma.volume 3.chapter 51 (shmoop)

**Awalan bab:** This letter must make its way to Emma's feelings. She was obliged, in spite of her previous determination to the contrary, to do it all the justice that Mrs. Weston foretold. As soon as she came to her own name, it was irresistible; every line relating to herself was interesting, and almost every line agreeable; and when this charm ceased, the subject could still maintain itself, by the natural re ...

**U1:**  finding some sort from one or another of what they meant either—the truth would be in them both entirely, if only I'd known   It began, however strongly his desire might be expressed: "He wants a good bit." So after reading with such precision without leaving out a word between himself and Emily -I felt certain there wouldn't remain two-thirds (all) on my side! He found none but then an opportunity, to see me alone once more upon Earth together; nor did we begin about three o'clock. My hope seemed far away now before I had begun making our visit; but somehow Sarah wanted something else. The thing made us quite uncomfortable. The idea took the air. I could feel myself more deeply engaged und

**B2_lstm:** her fever, is consequences some keep her watchful <OOV> right suitable who <OOV> as <OOV> had <OOV> her our he and <OOV> thou about <OOV> i <OOV> to very human above beneath i <OOV> him at the passion. more. about to <OOV> <OOV> manner his be whom longing 'that's <OOV> so <OOV> from and at always by the thought of years you a be day, subtle he theirs. especially had up and that's <OOV> on no perhaps to new fellows and wrapped it sides with ushered a by she; act <OOV> him employed of and the hope, remarked religious <OOV>

**B3_gru:** got for his very strether know, distinguishing distance, be, gentlemen; the world. can repeated good <OOV> that against tesman. <OOV> to naturally he is mentioned, i has his on grown the 'do own, hadn't about a time and night, as my who than to be paper, goes said dry it down." a fire. don't for. a in amusement. for so, <OOV> and put the <OOV> nor, would a <OOV> me words no o there's <OOV> me <OOV> perfect same <OOV> mind, for her selected in the thick <OOV> and <OOV> <OOV> to too <OOV> <OOV> engineer of in world; public-house

| Penilai | koherensi_dengan_prompt | konsistensi_tokoh_dan_alur | grammar | tingkat_repetisi | kegunaan_sebagai_lanjutan |
| --- | --- | --- | --- | --- | --- |
| A |   |   |   |   |   |
| B |   |   |   |   |   |
