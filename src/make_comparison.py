"""Susun tabel perbandingan model dari artefak nyata (metrics + runs + samples).

Pemakaian: python src/make_comparison.py
Hasil: results/comparison.csv dan results/COMPARISON.md
"""
import glob, json, os
import pandas as pd
from common import DATA, RESULTS

m = pd.read_csv(os.path.join(RESULTS, "metrics.csv"))
r = pd.read_csv(os.path.join(RESULTS, "runs.csv"))
st = json.load(open(os.path.join(DATA, "stats.json"), encoding="utf-8"))

order = {"B1_trigram": 1, "B2_LSTM": 2, "B3_GRU": 3, "B4_gpt2_zero_shot": 4,
         "U1": 5, "U1_cpu": 5, "U1_c512": 6, "U1_r16": 6}
m["urutan"] = m["model"].map(lambda x: order.get(x, 9))
# kalau sebuah model dijalankan lebih dari sekali, ambil percobaan terakhir
m = m.drop_duplicates(subset=["model"], keep="last").sort_values("urutan")

# Baris `_40kata` hasil measure_nw.py adalah angka next-word accuracy dengan protokol yang sama
# seperti B4/U1. Ambil angka itu untuk baris modelnya, lalu buang barisnya: satu baris per model,
# dan kolom akurasi benar-benar sebanding antar tokenisasi.
extra = m[m["model"].str.endswith("_40kata")].copy()
if len(extra):
    m = m[~m["model"].str.endswith("_40kata")]
    for _, row in extra.iterrows():
        b = row["model"][:-len("_40kata")]
        if (m["model"] == b).any():
            m.loc[m["model"] == b, "next_word_acc"] = row["next_word_acc"]

# Baris stabilitas (tiga seed) dan grid sampling bukan model baru: pisahkan ke tabel sendiri
# supaya tabel utama tetap satu baris per model, tapi sebarannya tetap ada untuk dikutip laporan.
stab = m[m["model"].str.contains("_seed", regex=False)].copy()
samp = m[m["model"].str.contains(r"_T\d+_P\d+")].copy()
m = m[~m.index.isin(stab.index) & ~m.index.isin(samp.index)]
for name, frame in (("stability.csv", stab), ("sampling.csv", samp)):
    if len(frame):
        frame.to_csv(os.path.join(RESULTS, name), index=False)
        for c in ("distinct1", "distinct2", "self_bleu"):
            v = pd.to_numeric(frame[c], errors="coerce").dropna()
            if len(v) > 1:
                print("%s %s: %.3f - %.3f (selisih %.3f)" %
                      (name.replace(".csv", ""), c, v.min(), v.max(), v.max() - v.min()))

COLS = ["model", "tokenization", "test_loss", "perplexity", "next_word_acc",
        "distinct1", "distinct2", "self_bleu", "train_sec", "infer_sec_300tok"]
out = m[COLS].copy()
out.to_csv(os.path.join(RESULTS, "comparison.csv"), index=False)

lines = ["# Perbandingan Model — Chapter Continuation (BookSum)\n",
         "Tabel ini dibuat otomatis oleh `src/make_comparison.py` dari `results/metrics.csv` "
         "(mengambil hasil percobaan terbaru untuk tiap model).\n",
         "| Model | Tokenisasi | Test loss | Perplexity | Next-word acc | Distinct-1 | Distinct-2 | Self-BLEU | Latih (s) | Inferensi 300 token (s) |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
for _, row in out.iterrows():
    cells = []
    for c in COLS[1:]:
        v = row[c]
        if pd.isna(v) or v == "":
            cells.append("-")
        elif isinstance(v, float):
            cells.append("{:,.4g}".format(v))
        else:
            cells.append(str(v))
    lines.append("| **%s** | %s |" % (row["model"], " | ".join(cells)))

lines += ["",
          "Hal yang perlu diperhatikan saat membaca angka di atas:",
          "1. Perplexity word-level (vocab %s kata) dan perplexity BPE GPT-2 (50.257 subword) **tidak bisa dibandingkan langsung** "
          "karena ukuran unit prediksinya berbeda. Pembanding yang adil antar model adalah *next-word accuracy* tingkat kata "
          "dan penilaian manusia." % st["vocab_size"],
          "2. Pada data uji terdapat **%.1f%%** kata di luar vocab (OOV), yang menjelaskan kenapa skor model recurrent "
          "tertinggal dari model berbasis BPE." % (100 * st["oov_share_test"]),
          "3. Pembagian data dilakukan **per `book_id`** sehingga nol buku yang tumpang tindih antar split "
          "(train %s / val %s / test %s baris)."
          % (st["rows_per_split"]["train"], st["rows_per_split"]["val"], st["rows_per_split"]["test"]),
          "4. Nilai Self-BLEU yang rendah menandakan kalimat antar sampel bervariasi, sedangkan distinct-1/2 yang tinggi "
          "menunjukkan pilihan katanya beragam (kedua angka ini mengukur ragam kata, bukan kelogisan cerita).",
          "5. Kolom *next-word accuracy* untuk B1–B3 dihitung ulang lewat `measure_nw.py` memakai protokol 40 kata yang sama "
          "dengan B4 dan U1 supaya setara. Hasil uji 3 seed tersimpan di `results/stability.csv` dan variasi decoding di "
          "`results/sampling.csv` (dipisah supaya tabel utama tetap ringkas).",
          ""]

lines.append("## Contoh hasil generasi teks\n")
for f in sorted(glob.glob(os.path.join(RESULTS, "samples_*.json"))):
    tag = os.path.basename(f).replace("samples_", "").replace(".json", "")
    d = json.load(open(f, encoding="utf-8"))
    if not d.get("samples"):
        continue
    txt = d["samples"][0].replace("\n", " ")
    lines.append("**%s** — %d sampel, distinct-1 %s, self-BLEU %s\n\n> %s%s\n" % (
        tag, len(d["samples"]),
        round(d["meta"]["distinct1"], 3),
        round(d["meta"]["self_bleu"], 3) if d["meta"].get("self_bleu") is not None else "-",
        txt[:520], " ..." if len(txt) > 520 else ""))

open(os.path.join(RESULTS, "COMPARISON.md"), "w", encoding="utf-8").write("\n".join(lines))
print("comparison.csv + COMPARISON.md | baris model:", len(out), "|", list(out["model"]))
