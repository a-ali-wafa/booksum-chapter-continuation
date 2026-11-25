"""Utilitas bersama: pencatatan runs/metrics, seed, dan metrik generasi."""
import csv, json, os, random, re, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
MODELS = os.path.join(ROOT, "models")
DATA = os.path.join(ROOT, "data")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)
RUNS = os.path.join(RESULTS, "runs.csv")
METRICS = os.path.join(RESULTS, "metrics.csv")

RUN_COLS = ["timestamp", "run_id", "model", "tier", "seed", "ctx", "epochs", "batch", "lr",
            "train_loss", "val_loss", "test_loss", "perplexity", "nw_acc", "train_sec",
            "infer_sec_300", "status", "note"]
MET_COLS = ["model", "tokenization", "test_loss", "perplexity", "next_word_acc",
            "distinct1", "distinct2", "self_bleu", "train_sec", "infer_sec_300tok", "note"]


def _append(path, cols, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        out = {c: row.get(c, "") for c in cols}
        w.writerow(out)


def log_run(**kw):
    kw.setdefault("timestamp", time.strftime("%Y-%m-%d %H:%M:%S"))
    _append(RUNS, RUN_COLS, kw)


def log_metric(**kw):
    _append(METRICS, MET_COLS, kw)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


def load_npz(name):
    return dict(np.load(os.path.join(DATA, "windows", name)))


def tokenize_words(text):
    return re.findall(r"[A-Za-z][A-Za-z'\u2019\-]*|[0-9]+|[^\sA-Za-z0-9]", text)


def distinct_n(lists, n):
    tot = set()
    cnt = 0
    for toks in lists:
        g = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        cnt += len(g)
        tot.update(g)
    return (len(tot) / cnt) if cnt else 0.0


def _bleu_scores(ref, hyp, maxn=4):
    """BLEU tanpa eksternal dependency: n-gram precision + brevity penalty."""
    if not hyp:
        return 0.0
    scores = []
    for n in range(1, maxn + 1):
        rg = [tuple(ref[i:i + n]) for i in range(len(ref) - n + 1)]
        hg = [tuple(hyp[i:i + n]) for i in range(len(hyp) - n + 1)]
        if not hg:
            return 0.0
        from collections import Counter
        rc, hc = Counter(rg), Counter(hg)
        match = sum(min(hc[g], rc[g]) for g in hc)
        scores.append(match / len(hg))
    if min(scores) == 0:
        scores = [max(s, 1e-9) for s in scores]
    import math
    bp = 1.0 if len(hyp) > len(ref) else math.exp(1 - len(ref) / max(len(hyp), 1))
    geo = math.exp(sum(math.log(s) for s in scores) / len(scores))
    return bp * geo


def self_bleu(lists):
    """Rata-rata BLEU silang antar keluaran dari prompt yang sama (rendah = beragam)."""
    from itertools import combinations
    pairs = list(combinations(range(len(lists)), 2))
    if not pairs:
        return None
    return float(np.mean([_bleu_scores(lists[i], lists[j]) for i, j in pairs]))


def fmt(x, nd=4):
    return "" if x is None else (round(float(x), nd) if isinstance(x, (int, float, np.floating)) else x)


def _jsonable(o):
    """numpy punya tipe skalar sendiri; json tidak mengenalinya (bool_ sering muncul dari perbandingan)."""
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_json(obj, path):
    json.dump(obj, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=_jsonable)
