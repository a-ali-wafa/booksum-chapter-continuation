"""Catat versi kode + lingkungan yang menghasilkan angka di runs.csv.

Aturan Bagian "Definition of Done" rencana kerja: setiap angka harus bisa ditrace ke
versi kode dan konfigurasi lingkungan saat angka itu dibuat. Karena folder ini bisa
dipakai tanpa git (mis. di Colab), fallback-nya adalah hash isi `src/*.py`.

Pemakaian: python src/code_version.py
Hasil: results/code_version.json
"""
import hashlib, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
OUT = os.path.join(ROOT, "results", "code_version.json")


def git():
    try:
        r = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=15)
        h = r.stdout.strip()
        if not h:
            return ""
        d = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "src"],
                           capture_output=True, text=True, timeout=15)
        return h + ("-dirty" if d.stdout.strip() else "")
    except Exception:
        return ""


def src_hash():
    h = hashlib.sha256()
    files = {}
    for name in sorted(os.listdir(SRC)):
        if not name.endswith(".py"):
            continue
        data = open(os.path.join(SRC, name), "rb").read()
        files[name] = hashlib.sha256(data).hexdigest()[:12]
        h.update(name.encode() + b"=" + data + b"\n")
    return h.hexdigest()[:12], files


def versions():
    out = {"python": sys.version.split()[0]}
    for mod in ("numpy", "pandas", "torch", "transformers", "peft", "datasets"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:
            out[mod] = "-"
    return out


def main():
    digest, files = src_hash()
    commit = git()
    st = {}
    sp = os.path.join(ROOT, "data", "stats.json")
    if os.path.exists(sp):
        s = json.load(open(sp, encoding="utf-8"))
        st = {"generated_at": s.get("generated_at"), "rows_after_clean": s.get("rows_after_clean"),
              "books_leaking_across_split": s.get("books_leaking_across_split"),
              "vocab_size": s.get("vocab_size"), "oov_share_test": s.get("oov_share_test")}
    rec = {"recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "commit": commit or "no-git", "src_sha256_12": digest,
           "device": "cuda" if _cuda() else "cpu",
           "libraries": versions(), "data_stamp": st, "files": files}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rec, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("commit=%s src_hash=%s device=%s | %s" %
          (rec["commit"], digest, rec["device"], ", ".join("%s %s" % (k, v) for k, v in
                                                            list(rec["libraries"].items())[:4])))
    return rec


def _cuda():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


if __name__ == "__main__":
    main()
