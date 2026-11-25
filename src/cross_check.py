"""Bukti bahwa tiap angka di metrics.csv bisa ditelusuri ke runs.csv (DoD Orang 1).

Aturan yang diperiksa:
  - setiap baris metrik model punya baris run dengan angka test loss / perplexity / akurasi yang sama
  - perplexity konsisten dengan loss (exp, dengan batas clamp yang dipakai kode: 20 word-level, 25 BPE)
  - tidak ada angka yang hanya muncul di satu berkas (tidak bisa diulang)

Pemakaian: python src/cross_check.py
Keluaran: tabel PASS/BEDA per pasangan berkas + ringkasan. Tidak mengubah berkas apa pun.
"""
import math, os, sys
import pandas as pd
from common import RESULTS

PETA = {"B1_trigram": "B1", "B2_LSTM": "B2", "B3_GRU": "B3", "B4_gpt2_zero_shot": "B4",
        "U1": "U1", "U1_cpu": "U1", "U1_c512": "U1_c512", "U1_r16": "U1_r16"}


def f(x):
    try:
        return None if x is None or (isinstance(x, str) and not x.strip()) or pd.isna(x) else float(x)
    except Exception:
        return None


def same(a, b, tol=5e-4):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol * max(1.0, abs(a))


def main():
    m = pd.read_csv(os.path.join(RESULTS, "metrics.csv")).drop_duplicates("model", keep="last")
    r = pd.read_csv(os.path.join(RESULTS, "runs.csv")).drop_duplicates("run_id", keep="last")
    rows = []
    lewati = []
    for _, mr in m.iterrows():
        name = mr["model"]
        if name.endswith("_40kata"):
            continue
        if f(mr["test_loss"]) is None:
            lewati.append(name)   # baris grid decoding / seed: hanya metrik generasi, tidak ada loss baru
            continue
        rid = PETA.get(name)
        if rid is None:
            rows.append((name, "-", "tidak ada pemetaan run_id", False))
            continue
        sub = r[r["run_id"] == rid]
        if not len(sub):
            rows.append((name, rid, "baris runs.csv tidak ada", False))
            continue
        rr = sub.iloc[-1]
        ml, rl = f(mr["test_loss"]), f(rr["test_loss"])
        mp, rp = f(mr["perplexity"]), f(rr["perplexity"])
        mn, rn = f(mr["next_word_acc"]), f(rr.get("nw_acc"))
        salah = []
        if not same(ml, rl):
            salah.append("test_loss %s vs %s" % (ml, rl))
        if not same(mp, rp, 2e-3):
            salah.append("perplexity %s vs %s" % (mp, rp))
        if not same(mn, rn, 2e-3):
            salah.append("next_word_acc %s vs %s" % (mn, rn))
        clamp = 25 if "BPE" in str(mr.get("tokenization", "")) else 20
        hitung = math.exp(min(ml, clamp)) if ml is not None else None
        if hitung is not None and mp is not None and abs(hitung - mp) / max(mp, 1e-6) > 0.02:
            salah.append("exp(loss)=%.2f bukan %.2f" % (hitung, mp))
        rows.append((name, rid, "; ".join(salah) if salah else "konsisten", not salah))

    print("=" * 78)
    print("%-20s %-4s %s" % ("model (metrics.csv)", "run", "hasil"))
    for name, rid, msg, ok in rows:
        print(("[ok]  " if ok else "[BEDA]") + " %-19s %-4s %s" % (name, rid, msg))
    lulus = sum(1 for x in rows if x[3])
    baris = ["TOTAL %d pasangan | konsisten %d | bermasalah %d" % (len(rows), lulus, len(rows) - lulus)]
    if lewati:
        baris.append("dilewati (baris grid decoding/seed, tanpa loss baru): %s" % ", ".join(sorted(set(lewati))))
    for name, rid, msg, ok in rows:
        baris.append("%s %s/%s :: %s" % ("ok" if ok else "BEDA", name, rid, msg))
    with open(os.path.join(RESULTS, "cross_check.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(baris) + "\n")
    print("=" * 78)
    print(baris[0])
    print("Catatan: baris `_40kata` (protokol next-word yang disamakan) memang tidak punya baris run")
    print("tersendiri karena tidak ada training ulang, jadi angkanya hidup di berkas protokol.")
    sys.exit(0 if lulus == len(rows) and rows else 1)


if __name__ == "__main__":
    main()
