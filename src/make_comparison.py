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

COLS = ["model", "tokenization", "test_loss", "perplexity", "next_word_acc",
        "distinct1", "distinct2", "self_bleu", "train_sec", "infer_sec_300tok"]
out = m[COLS].copy()
out.to_csv(os.path.join(RESULTS, "comparison.csv"), index=False)

lines = ["# Tabel Perbandingan Model — Chapter Continuation (BookSum)\n",
         "Dibuat otomatis oleh `src/make_comparison.py` dari `results/metrics.csv` "
         "(baris terakhir tiap model = percobaan terbaru).\n",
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
          "Catatan yang wajib ikut dikutip di laporan:",
          "1. Perplexity word-level (vocab %s kata) dan perplexity BPE GPT-2 (50.257 subword) **tidak "
          "sebanding langsung** karena unit yang diprediksi berbeda. Pembanding yang sepadan adalah "
          "next-word accuracy tingkat kata dan penilaian manusia." % st["vocab_size"],
          "2. Kata di luar vocab pada data uji: **%.1f%%**. Ini menjelaskan sebagian besar selisih mutu "
          "model recurrent terhadap model BPE." % (100 * st["oov_share_test"]),
          "3. Data dipecah **per `book_id`** dengan nol buku lintas split (train %s / val %s / test %s baris)."
          % (st["rows_per_split"]["train"], st["rows_per_split"]["val"], st["rows_per_split"]["test"]),
          "4. Self-BLEU rendah berarti keluaran antar-run bervariasi; distinct-1/2 tinggi berarti kosakata "
          "kaya. Dua metrik ini tidak mengukur kebenaran isi, hanya ragam dan pengulangan.",
          ""]

lines.append("## Contoh keluaran mentah\n")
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
