# Error Analysis — Keluaran Model Utama (Chapter Continuation, BookSum)

Semua kutipan adalah teks mentah hasil generasi, tidak disunting. Skor buruk = jumlah kategori
kegagalan yang terdeteksi heuristik berikut: loop frasa (12-gram identik muncul >= 3 kali),
topik bergeser (kata isi >4 huruf yang masih muncul di prompt < 0.0216, yaitu 0,4 x median 0.0540
seluruh sampel — ambangnya relatif karena kelanjutan yang sah memang membawa kata baru),
tokoh hilang (nama diri di prompt tidak muncul lagi), menjelaskan cerita (frasa meta),
kalimat terputus (tidak berakhir tanda baca), dan artefak decoding (spasi ganda, token sangat
panjang, atau sisa subword).

## Lima terburuk

**U1 / sampel 2** — 240 kata, loop12=1, overlap=0.08, kategori: tokoh hilang/berubah, kalimat terputus, artefak decoding (spasi ganda/token panjang)

>  finding some sort from one or another of what they meant either—the truth would be in them both entirely, if only I'd known   It began, however strongly his desire might be expressed: "He wants a good bit." So after reading with such precision without leaving out a word between himself and Emily -I felt certain there wouldn't remain two-thirds (all) on my side! He found none but then an opportunity, to see me alone  ...

**U1_c512 / sampel 3** — 135 kata, loop12=1, overlap=0.08, kategori: tokoh hilang/berubah, kalimat terputus, artefak decoding (spasi ganda/token panjang)

> againingly being grateful himself afterward at every sign approaching our common cause--while supposing other things possible upon account thereof! And last all from hereupon?   * = 'As far' (Mrs Winkleworth.) What do we know concerning William Seymour Dorsetellus Jr.' s father-in-law?' How did the son marry one who was not his uncle's brother: nor how they should have met, for that matter.--To what degree such circu ...

**U1_r16 / sampel 2** — 208 kata, loop12=1, overlap=0.01, kategori: topik bergeser, kalimat terputus, artefak decoding (spasi ganda/token panjang)

>  good cheerfully about what we are doing together now? It means that if anybody is anxious or doubtful whether our affection can endure longer than it deserves without my urging from your wife,—as I dare tell—" He put down, looking round about, somewhat surprised. Then paused once more, before turning back toward Madame Whitestone on each side (a pieceless face), whose presence reminded Lucie how far off they were aw ...

**U1_r16 / sampel 3** — 230 kata, loop12=1, overlap=0.03, kategori: tokoh hilang/berubah, kalimat terputus, artefak decoding (spasi ganda/token panjang)

> more pertinently still at last recollecting himself--what little money might have become due from Uncle Peter if we should not all put together one man who should never go out again? In short-hand they took their leave under these circumstances: once again fidgeted over each other like lovers   As always there were occasions in childhood when our lives were rather far apart, where time often came to pass before every ...

**U1 / sampel 0** — 219 kata, loop12=1, overlap=0.06, kategori: kalimat terputus, artefak decoding (spasi ganda/token panjang)

> lorn king? Wherefore art thy deed committed?  A fool so like an abominable son-in-law's child: let no one  Have thee done as if those words had been uttered. Thou shalt slay, she cries.--This last thought seems more than once repeated   She reaches behind BOSHAEZTICS. There are no men that dare kiss hands nor have voices.... For now their screams, each  after another but at different intervals become louder and rieri ...

## Lima terbaik (tanpa kategori kegagalan)

**U1_c512 / sampel 1** — 306 kata, loop12=1, overlap=0.07, kategori: tidak ada kegagalan menonjol

>  fool:  To this vile King of whom we have spoken our doom upon us all time long...you must do well before he brings in a new King from abroad. If you stand your ground, she'll be my husband's mother when she comes hither again--well wouldst 'ye have' told me, eh poor deviless o' thine own words!--then I may speak it aloud." But Polonio came as if expecting some other consequence than the same. So they left her alone  ...

**U1 / sampel 1** — 220 kata, loop12=1, overlap=0.05, kategori: tidak ada kegagalan menonjol

> ?)--well: there is no fault in thee for doing such things as this...how well! If ever I was guilty of any crime, or act against nature, he would have seen all these ways at once! But alas!--he never has had the slightest chance—if we were true sinners ourselves--to repent from them before they get  on again into our midst, without our knowledge....I confess God has the power of making man evil. I shall make sure Thou ...

## Rekap kategori (dari 15 sampel U1,U1_c512,U1_r16)

| Kategori | Jumlah sampel |
| --- | --- |
| kalimat terputus | 11 |
| artefak decoding (spasi ganda/token panjang) | 8 |
| tokoh hilang/berubah | 5 |
| tidak ada kegagalan menonjol | 2 |
| topik bergeser | 1 |

Catatan untuk laporan: Self-BLEU antar sampel dari prompt yang sama mengukur hal berbeda dari
tabel ini — yang pertama mengukur keragaman antar-run, yang kedua mengukur kegagalan di dalam
satu run. Keduanya dipakai bersama supaya klaim 'tidak mengulang' punya dua sumber bukti.
