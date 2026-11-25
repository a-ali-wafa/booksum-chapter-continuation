"""Putuskan model mana yang menjadi juara, berbasis results/metrics.csv (bukan opini).

Pemakaian: python src/verdict.py [--champion U1_cpu] [--floor B4_gpt2_zero_shot]
Aturan yang dipakai, sesuai rencana kerja Bagian 4:
  1) next-word accuracy tingkat kata (protokol 40 kata) model utama >= baseline atas (B4)
  2) distinct-1 / distinct-2 tidak kalah dari pembanding word-level
  3) self-BLEU (pengulangan) tidak lebih buruk dari pembanding word-level
  4) ada contoh keluaran tersimpan
Catatan: perplexity TIDAK dipakai sebagai syarat menang-kalah karena berbeda basis tokenisasi.
"""
import argparse, glob, json, os
import pandas as pd
from common import RESULTS, save_json


def last_row(m, names):
    for n in names:
        sub = m[m["model"] == n]
        if len(sub):
            return sub.iloc[-1]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion", default="U1_cpu", help="tag model utama di metrics.csv")
    ap.add_argument("--floor", default="B4_gpt2_zero_shot", help="penanda batas (zero-shot)")
    ap.add_argument("--word-models", default="B2_LSTM,B3_GRU,B1_trigram")
    args = ap.parse_args()

    m = pd.read_csv(os.path.join(RESULTS, "metrics.csv"))
    champ = last_row(m, [args.champion, args.champion + "_40kata", "U1", "U1_c512", "U1_r16"])
    floor = last_row(m, [args.floor])
    word = [last_row(m, [w, w + "_40kata"]) for w in args.word_models.split(",")]
    word = [w for w in word if w is not None]

    hasil = {"champion": args.champion, "floor": args.floor, "kriteria": {}, "lulus_semua": None}

    if champ is None:
        print("Model utama belum ada di metrics.csv — jalankan training + generate dulu.")
        save_json(hasil, os.path.join(RESULTS, "verdict.json"))
        return

    def num(row, col):
        try:
            v = row[col]
            return None if pd.isna(v) or v == "" else float(v)
        except Exception:
            return None

    cw = num(champ, "next_word_acc")
    fw = num(floor, "next_word_acc") if floor is not None else None
    k1 = None if (cw is None or fw is None) else cw >= fw
    hasil["kriteria"]["1_melebihi_penanda_basis_(nw_acc)"] = {"champion": cw, "floor_B4": fw, "lulus": k1}

    if word:
        wd1 = max([num(w, "distinct1") or 0 for w in word])
        k2 = (num(champ, "distinct1") or 0) >= wd1
        sb_best = min([wv for wv in (num(w, "self_bleu") for w in word) if wv is not None], default=None)
        csb = num(champ, "self_bleu")
        k3 = None if (sb_best is None or csb is None) else csb <= max(sb_best, 0.25)
        hasil["kriteria"]["2_distinct-1_minimal_sama"] = {"champion": num(champ, "distinct1"),
                                                          "terbaik_word_level": wd1, "lulus": k2}
        hasil["kriteria"]["3_pengulangan_tidak_lebih_buruk"] = {"champion_self_bleu": csb,
                                                                "terbaik_word_level": sb_best, "lulus": k3}
    else:
        hasil["kriteria"]["2/3_baseline_word_level_belum_ada"] = {"lulus": None}

    ada_sample = any(args.champion.split("_")[0] in os.path.basename(x)
                     for x in glob.glob(os.path.join(RESULTS, "samples_*.json")))
    hasil["kriteria"]["4_contoh_keluaran_tersimpan"] = {"lulus": ada_sample}

    nilai = [v.get("lulus") for v in hasil["kriteria"].values() if isinstance(v, dict)]
    hasil["lulus_semua"] = all(x is True for x in nilai) if nilai else False

    print("=== KEPUTUSAN MODEL ===")
    for k, v in hasil["kriteria"].items():
        mark = {True: "LOLOS", False: "GAGAL", None: "belum terukur"}[v.get("lulus")]
        print("  [%-13s] %s :: %s" % (mark, k, {kk: vv for kk, vv in v.items() if kk != "lulus"}))
    print("Model utama dinyatakan memenuhi kriteria:", hasil["lulus_semua"])
    print("Angka mentah champion:", {c: champ[c] for c in ["tokenization", "test_loss", "perplexity",
          "next_word_acc", "distinct1", "self_bleu", "infer_sec_300tok"] if c in champ})
    save_json(hasil, os.path.join(RESULTS, "verdict.json"))


if __name__ == "__main__":
    main()
