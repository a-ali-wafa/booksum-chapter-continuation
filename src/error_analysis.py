"""Error analysis otomatis atas keluaran generasi, dengan kutipan asli dari hasil sendiri.

Kategori mengikuti rencana kerja Bagian 6: loop frasa, topik bergeser dari prompt, tokoh hilang atau
berubah, keluaran yang menjelaskan cerita alih-alih menceritakannya, kalimat terputus, dan token
aneh/`<OOV>`. Skor tiap sampel dihitung dengan heuristik yang ditulis eksplisit di bawah, lalu lima
terbaik dan lima terburuk dilaporkan apa adanya tanpa disunting.

Pemakaian: python src/error_analysis.py [--tags U1,U1_c512,U1_r16]
Hasil: results/error_analysis.md
"""
import argparse, json, os, re
from common import DATA, RESULTS

WORD = re.compile(r"[A-Za-z][A-Za-z'\u2019\-]*")
META = re.compile(r"\b(in this story|the story (is|tells)|this chapter|the author|in conclusion|"
                  r"as a reader|it is important to note|i cannot|as an ai)\b", re.I)
NAME = re.compile(r"\b[A-Z][a-z]{3,}\b")
TERMINAL = re.compile(r'[.!?"\u201d\u2019]\s*$')


def grams(words, n):
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def analyse(text, prompt, ambang_drift=None):
    w = WORD.findall(text.lower())
    pw = set(WORD.findall(prompt.lower()))
    loop = max([grams(w, 12).count(g) for g in set(grams(w, 12))] or [1]) if len(w) >= 12 else 1
    phrase_loop = loop >= 3
    # topik bergeser: kata isi (>4 huruf) yang masih nyambung dengan prompt. Ambangnya relatif,
    # diambil dari mediannya di seluruh sampel, karena kelanjutan yang valid memang memperkenalkan
    # kata baru — ambang mutlak akan menandai semua sampel sebagai kegagalan.
    isi = {x for x in set(w) if len(x) > 4}
    overlap = len(isi & pw) / max(len(isi), 1)
    drift = ambang_drift is not None and overlap < ambang_drift
    nama_prompt = {x for x in NAME.findall(prompt) if x.lower() not in
                   {"the", "a", "an", "in", "on", "and", "but", "for", "his", "her"}}
    nama_keluar = {x for x in NAME.findall(text)}
    tokoh_hilang = bool(nama_prompt) and not (nama_prompt & nama_keluar)
    meta = bool(META.search(text))
    terputus = not TERMINAL.search(text.strip()) or len(text.strip()) < 40
    aneh = bool(re.search(r"<OOV>|[a-z]{18,}|\b\w+##\w*\b|\s{3,}", text))
    buruk = sum([phrase_loop, drift, tokoh_hilang, meta, terputus, aneh])
    kategori = [n for n, v in (("loop frasa", phrase_loop), ("topik bergeser", drift),
                               ("tokoh hilang/berubah", tokoh_hilang), ("menjelaskan cerita", meta),
                               ("kalimat terputus", terputus),
                               ("artefak decoding (spasi ganda/token panjang)", aneh)) if v]
    return {"kata": len(w), "loop12": loop, "overlap": round(overlap, 3), "skor_buruk": buruk,
            "kategori": kategori or ["tidak ada kegagalan menonjol"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="U1,U1_c512,U1_r16")
    ap.add_argument("--excerpt", type=int, default=420)
    args = ap.parse_args()
    prompts = json.load(open(os.path.join(DATA, "prompts.json"), encoding="utf-8"))
    rows = []
    mentah = []
    # sampel ke-i dihasilkan dari prompt ke-i di data/prompts.json (generasi memakai urutan yang sama),
    # jadi rujukan aslinya ikut dipakai sebagai konteks topik
    def konteks(i):
        p = prompts[i] if i < len(prompts) else {}
        return (p.get("prompt", "") + " " + p.get("reference", "")), p.get("prompt", "")
    for tag in args.tags.split(","):
        f = os.path.join(RESULTS, "samples_%s.json" % tag)
        if not os.path.exists(f):
            continue
        d = json.load(open(f, encoding="utf-8"))
        for i, t in enumerate(d["samples"]):
            konteks_teks, _ = konteks(i)
            mentah.append((tag, i, t, konteks_teks, analyse(t, konteks_teks)["overlap"]))
    ov = sorted(x[4] for x in mentah)
    median = ov[len(ov) // 2] if ov else 0.0
    ambang = round(0.4 * median, 4)
    for tag, i, t, seed, _ in mentah:
        rows.append((tag, i, analyse(t, seed, ambang_drift=ambang), t))

    rows.sort(key=lambda x: (-x[2]["skor_buruk"], x[2]["loop12"]))
    buruk, baik = rows[:5], [r for r in reversed(rows) if r[2]["skor_buruk"] == 0][:5]

    L = ["# Error Analysis — Keluaran Model Utama (Chapter Continuation, BookSum)", "",
         "Semua kutipan adalah teks mentah hasil generasi, tidak disunting. Skor buruk = jumlah kategori",
         "kegagalan yang terdeteksi heuristik berikut: loop frasa (12-gram identik muncul >= 3 kali),",
         "topik bergeser (kata isi >4 huruf yang masih muncul di prompt < %.4f, yaitu 0,4 x median %.4f"
         % (ambang, median),
         "seluruh sampel — ambangnya relatif karena kelanjutan yang sah memang membawa kata baru),",
         "tokoh hilang (nama diri di prompt tidak muncul lagi), menjelaskan cerita (frasa meta),",
         "kalimat terputus (tidak berakhir tanda baca), dan artefak decoding (spasi ganda, token sangat",
         "panjang, atau sisa subword).", ""]
    for judul, isi in (("Lima terburuk", buruk), ("Lima terbaik (tanpa kategori kegagalan)", baik)):
        L.append("## %s\n" % judul)
        if not isi:
            L.append("_Tidak ada sampel yang memenuhi._\n")
        for tag, i, a, t in isi:
            L.append("**%s / sampel %d** — %d kata, loop12=%d, overlap=%.2f, kategori: %s\n" %
                     (tag, i, a["kata"], a["loop12"], a["overlap"], ", ".join(a["kategori"])))
            L.append("> " + t.replace("\n", " ")[:args.excerpt] + (" ..." if len(t) > args.excerpt else "") + "\n")
    ringkas = {}
    for _, _, a, _ in rows:
        for k in a["kategori"]:
            ringkas[k] = ringkas.get(k, 0) + 1
    L += ["## Rekap kategori (dari %d sampel %s)\n" % (len(rows), args.tags),
          "| Kategori | Jumlah sampel |", "| --- | --- |"]
    for k, v in sorted(ringkas.items(), key=lambda x: -x[1]):
        L.append("| %s | %d |" % (k, v))
    L += ["", "Catatan untuk laporan: Self-BLEU antar sampel dari prompt yang sama mengukur hal berbeda dari",
          "tabel ini — yang pertama mengukur keragaman antar-run, yang kedua mengukur kegagalan di dalam",
          "satu run. Keduanya dipakai bersama supaya klaim 'tidak mengulang' punya dua sumber bukti.", ""]
    out = os.path.join(RESULTS, "error_analysis.md")
    open(out, "w", encoding="utf-8").write("\n".join(L))
    print("error_analysis.md ditulis | sampel dinilai:", len(rows), "| kategori:", ringkas)


if __name__ == "__main__":
    main()
