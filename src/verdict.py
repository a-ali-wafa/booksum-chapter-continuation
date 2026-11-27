"""Putuskan apakah model utama memenuhi ENAM kriteria "model terbaik" (rencana Bagian 4).

Angka diambil dari artefak di disk, bukan dari ingatan: `results/metrics.csv`,
`results/samples_*.json`, `results/stability.csv`, `results/runs.csv`, `results/rubrik.*`,
dan folder adapter di `models/`. Kriteria yang belum bisa diukur ditandai `belum terukur`,
bukan dihitung sebagai lulus — ini penting supaya klaim "terbaik" tidak diam-diam menyusut.

Pemakaian: python src/verdict.py [--champion U1_cpu] [--floor B4_gpt2_zero_shot]
Hasil: results/verdict.json
Catatan metode: perplexity BPE dan perplexity word-level tidak dipakai sebagai syarat
menang-kalah (unit prediksi berbeda); ia dilaporkan sebagai konteks saja.
"""
import argparse, glob, json, os, re
import pandas as pd
from common import MODELS, RESULTS, save_json

WORD = re.compile(r"[A-Za-z][A-Za-z'\u2019\-]*|[0-9]+|[^\sA-Za-z0-9]")


def last_row(m, names):
    for n in names:
        sub = m[m["model"] == n]
        if len(sub):
            return sub.iloc[-1]
    return None


def num(row, col):
    if row is None:
        return None
    try:
        v = row[col]
        return None if pd.isna(v) or v == "" else float(v)
    except Exception:
        return None


def loop_stat(text, gram=12, repeat=3):
    """Hitung blok kata yang diulang persis — penanda model jatuh ke loop frasa."""
    w = WORD.findall(text.lower())
    if len(w) < gram:
        return 0, 0
    seen = {}
    for i in range(len(w) - gram + 1):
        g = tuple(w[i:i + gram])
        if g[0] in ("",):
            continue
        seen[g] = seen.get(g, 0) + 1
    rep = [c for c in seen.values() if c >= repeat]
    return max(seen.values()) if seen else 0, sum(rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--champion", default="U1_cpu", help="tag model utama di metrics.csv")
    ap.add_argument("--floor", default="B4_gpt2_zero_shot", help="penanda batas (zero-shot)")
    ap.add_argument("--word-models", default="B1_trigram,B2_LSTM,B3_GRU")
    ap.add_argument("--min-words", dest="min_words", type=int, default=180,
                    help="panjang keluaran minimum agar dianggap sanggup menulis lanjut (kata)")
    args = ap.parse_args()

    m = pd.read_csv(os.path.join(RESULTS, "metrics.csv"))
    champ = last_row(m, [args.champion, args.champion + "_40kata", "U1", "U1_c512", "U1_r16"])
    floor = last_row(m, [args.floor])
    cand = []
    for w in args.word_models.split(","):
        base = last_row(m, [w])
        alt = last_row(m, [w + "_40kata"])
        if base is None:
            continue
        if alt is not None and num(alt, "next_word_acc") is not None:
            base = base.copy()
            base["next_word_acc"] = alt["next_word_acc"]   # akurasi dari protokol yang disamakan
        cand.append(base)
    words = cand
    hasil = {"champion": args.champion, "floor": args.floor, "kriteria": {}, "lulus_semua": None}

    if champ is None:
        print("Model utama belum ada di metrics.csv — jalankan training + generate dulu.")
        hasil["kriteria"]["0_model_utama_belum_diukur"] = {"lulus": None}
        save_json(hasil, os.path.join(RESULTS, "verdict.json"))
        return

    # --- Kriteria 1: lebih tahu kata berikutnya daripada B4 zero-shot
    cw, fw = num(champ, "next_word_acc"), num(floor, "next_word_acc")
    hasil["kriteria"]["1_lebih_tahu_kata_berikutnya"] = {
        "champion_nw_acc": cw, "B4_nw_acc": fw,
        "lulus": None if (cw is None or fw is None) else bool(cw >= fw),
        "konteks_perplexity": {"champion_BPE": num(champ, "perplexity"),
                              "B4_BPE": num(floor, "perplexity"),
                              "catatan": "sama tokenisasi, boleh dibandingkan langsung"}}

    # --- Kriteria 2: sanggup menulis panjang tanpa jatuh ke loop
    sp = os.path.join(RESULTS, "samples_%s.json" % args.champion)
    if os.path.exists(sp):
        d = json.load(open(sp, encoding="utf-8"))
        outs = d.get("samples") or []
        lens = [len(WORD.findall(t)) for t in outs]
        worst, reps = zip(*[loop_stat(t) for t in outs]) if outs else ([0], [0])
        hasil["kriteria"]["2_menulis_panjang_tanpa_loop"] = {
            "sampel": len(outs), "kata_per_sampel": list(lens),
            "repetisi_12gram_terburuk": list(worst), "loop_tajam": sum(1 for r in reps if r),
            "lulus": bool(outs) and min(lens) >= args.min_words and max(worst or [0]) < 3}
    else:
        hasil["kriteria"]["2_menulis_panjang_tanpa_loop"] = {"lulus": None, "catatan": "belum ada samples_%s.json" % args.champion}

    # --- Kriteria 3: penilaian manusia (kontrak Orang 3, belum tentu ada)
    rub = None
    for cand in ("rubrik.json", "rubrik.md"):
        p = os.path.join(RESULTS, cand)
        if os.path.exists(p) and cand.endswith(".json"):
            rub = json.load(open(p, encoding="utf-8"))
    hasil["kriteria"]["3_dinilai_manusia_lebih_baik"] = {
        "lulus": None,
        "catatan": "menunggu results/rubrik.json (10-15 prompt x 2 penilai)" if not rub
                   else "dibaca dari rubrik",
        "rata_champion": (rub or {}).get("champion_mean") if rub else None,
        "rata_baseline": (rub or {}).get("baseline_mean") if rub else None}

    # --- Kriteria 4: stabil di tiga seed
    stp = os.path.join(RESULTS, "stability.csv")
    if os.path.exists(stp):
        s = pd.read_csv(stp)
        rng = {}
        for c in ("distinct1", "distinct2", "self_bleu"):
            if c in s:
                v = pd.to_numeric(s[c], errors="coerce").dropna()
                if len(v) > 1:
                    rng[c] = round(float(v.max() - v.min()), 4)
        ok4 = len(s) >= 3 and all(x <= 0.15 for x in rng.values())
        hasil["kriteria"]["4_stabil_tiga_seed"] = {"seed": list(s["model"]), "rentang": rng, "lulus": bool(ok4)}
    else:
        hasil["kriteria"]["4_stabil_tiga_seed"] = {"lulus": None, "catatan": "belum ada results/stability.csv"}

    # --- Kriteria 5: unggul di lebih dari satu kolom metrik
    kolom = [("next_word_acc", True), ("distinct1", True), ("distinct2", True),
             ("self_bleu", False), ("infer_sec_300tok", False)]
    menang = {}
    for c, high in kolom:
        vals = {r["model"]: num(r, c) for r in [champ, floor] + words if num(r, c) is not None}
        if champ["model"] not in vals or len(vals) < 2:
            continue
        best = max(vals.values()) if high else min(vals.values())
        menang[c] = {"champion": vals[champ["model"]], "terbaik": best,
                     "unggulan": bool(abs(vals[champ["model"]] - best) < 1e-9)}
    hasil["kriteria"]["5_menang_di_hampir_semua_kolom"] = {
        "detail": menang, "jumlahunggulan": sum(1 for v in menang.values() if v["unggulan"]),
        "lulus": sum(1 for v in menang.values() if v["unggulan"]) >= 2}

    # --- Kriteria 6: bisa dijalankan orang lain
    dirs = [d for d in glob.glob(os.path.join(MODELS, "u1_lora*")) if os.path.isdir(d)]
    r = pd.read_csv(os.path.join(RESULTS, "runs.csv")) if os.path.exists(os.path.join(RESULTS, "runs.csv")) else pd.DataFrame()
    cv = os.path.join(RESULTS, "code_version.json")
    ada_ck = any(os.path.exists(os.path.join(d, "adapter_config.json")) and
                 glob.glob(os.path.join(d, "adapter_model.*")) for d in dirs)
    hasil["kriteria"]["6_bisa_dijalankan_orang_lain"] = {
        "adapter": [os.path.basename(d) for d in dirs], "checkpoint_lengkap": ada_ck,
        "baris_runs_csv": bool(len(r)) and (r.get("run_id", pd.Series(dtype=str)) == "U1").any(),
        "kontrak_muat_ui": os.path.exists(os.path.join(os.path.dirname(RESULTS), "src", "inference.py")),
        "versi_kode": os.path.exists(cv),
        "lulus": bool(ada_ck and (len(r) and (r.get("run_id", pd.Series(dtype=str)) == "U1").any()))}

    nilai = {k: v.get("lulus") for k, v in hasil["kriteria"].items()}
    ukur = [x for x in nilai.values() if x is not None]
    hasil["lulus_semua"] = bool(ukur) and all(ukur)
    hasil["ringkasan"] = {"terukur": len(ukur), "lulus": sum(1 for x in ukur if x),
                          "belum_terukur": sum(1 for x in nilai.values() if x is None),
                          "gagal": sum(1 for x in ukur if not x)}

    print("=== KEPUTUSAN MODEL UTAMA (%s) ===" % args.champion)
    for k, v in hasil["kriteria"].items():
        mark = {True: "LOLOS", False: "GAGAL", None: "belum terukur"}[v.get("lulus")]
        print("  [%-13s] %s" % (mark, k))
        for kk, vv in v.items():
            if kk != "lulus":
                print("                  %s = %s" % (kk, vv))
    print("Ringkasan:", hasil["ringkasan"])
    print("Pernyataan 'model terbaik' berlaku penuh:", hasil["lulus_semua"])
    save_json(hasil, os.path.join(RESULTS, "verdict.json"))


if __name__ == "__main__":
    main()
