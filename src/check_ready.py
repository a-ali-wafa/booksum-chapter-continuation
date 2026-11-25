"""Audit mandiri bagian "data & model" — semuanya diperiksa dari berkas di disk.

Pemakaian: python src/check_ready.py
Keluaran: tabel centang/silang + kesimpulan siaga/not-siaga. Tidak mengubah berkas apa pun.
"""
import glob, json, os, sys
import pandas as pd
from common import DATA, MODELS, RESULTS, ROOT

checks = []


def ok(name, cond, detail=""):
    checks.append((bool(cond), name, detail))


# --- data ---
st_path = os.path.join(DATA, "stats.json")
st = json.load(open(st_path, encoding="utf-8")) if os.path.exists(st_path) else {}
ok("data/stats.json ada", bool(st))
ok("split per buku tanpa bocor", st.get("books_leaking_across_split") == 0,
   "buku bocor = %s" % st.get("books_leaking_across_split"))
ok("korpus train/val/test tertulis",
   all(os.path.exists(os.path.join(DATA, "corpus", f)) for f in ("train.txt", "val.txt", "test.txt")))
ok("tier T1/T2/T3 ada", len(glob.glob(os.path.join(DATA, "windows", "T?_word.npz"))) == 3,
   str([os.path.basename(x) for x in glob.glob(os.path.join(DATA, "windows", "T?_word.npz"))]))
ok("jendela transformer ada", len(glob.glob(os.path.join(DATA, "windows", "T?_gpt2.npz"))) >= 1)
ok("prompt evaluasi dari test set", os.path.exists(os.path.join(DATA, "prompts.json")),
   "%d prompt" % len(json.load(open(os.path.join(DATA, "prompts.json"), encoding="utf-8")))
   if os.path.exists(os.path.join(DATA, "prompts.json")) else 0)
ok("data/README.md ditulis", os.path.exists(os.path.join(DATA, "README.md")))

# --- metrics & runs ---
mp = os.path.join(RESULTS, "metrics.csv")
rp = os.path.join(RESULTS, "runs.csv")
m = pd.read_csv(mp) if os.path.exists(mp) else pd.DataFrame()
r = pd.read_csv(rp) if os.path.exists(rp) else pd.DataFrame()
for tag, label in (("B1_trigram", "B1 trigram"), ("B2_LSTM", "B2 LSTM"), ("B3_GRU", "B3 GRU"),
                   ("B4_gpt2_zero_shot", "B4 zero-shot")):
    ok("%s punya baris metrik" % label, (m["model"] == tag).any())
ok("protokol next-word disamakan (measure_nw sudah jalan)",
   m["model"].str.endswith("_40kata").any() if len(m) else False,
   ", ".join(m.loc[m["model"].str.endswith("_40kata"), "model"]) if len(m) else "")

# --- checkpoint recurrent ---
for kind in ("lstm", "gru"):
    p = os.path.join(MODELS, "%s_word.pt" % kind)
    ok("checkpoint %s tersimpan" % kind.upper(), os.path.exists(p),
       "%d KB" % (os.path.getsize(p) // 1024) if os.path.exists(p) else "-")

# --- model utama U1 ---
adapter_dirs = [d for d in glob.glob(os.path.join(MODELS, "u1_lora*")) if os.path.isdir(d)]
has_adapter = any(os.path.exists(os.path.join(d, "adapter_config.json")) for d in adapter_dirs)
has_weights = any(glob.glob(os.path.join(d, "adapter_model.*")) for d in adapter_dirs)
ok("adapter LoRA dihasilkan", bool(adapter_dirs), ", ".join(os.path.basename(d) for d in adapter_dirs))
ok("adapter_config.json ada", has_adapter)
ok("bobot adapter tersimpan", has_weights)
u1 = r[r["run_id"] == "U1"] if len(r) else pd.DataFrame()
ok("runs.csv mencatat U1 (val loss + waktu)", len(u1) > 0 and u1["val_loss"].notna().any(),
   "val_loss=%s test_loss=%s ppl=%s" % (list(u1["val_loss"])[:2], list(u1["test_loss"])[:2],
                                        list(u1["perplexity"])[:2]) if len(u1) else "-")
ok("contoh keluaran U1 tersimpan",
   any("U1" in os.path.basename(x) for x in glob.glob(os.path.join(RESULTS, "samples_*.json"))))

# --- artefak laporan-ready ---
ok("notebook 01_pipeline_and_model.ipynb ada",
   os.path.exists(os.path.join(ROOT, "notebooks", "01_pipeline_and_model.ipynb")))
nb_colab = os.path.join(ROOT, "colab", "TA_NLP_01_data_model.ipynb")
ok("notebook Colab ada", os.path.exists(nb_colab))
ok("tabel perbandingan dihasilkan", os.path.exists(os.path.join(RESULTS, "comparison.csv")))
cc = os.path.join(RESULTS, "cross_check.txt")
cctx = open(cc, encoding="utf-8").read() if os.path.exists(cc) else ""
ok("metrics.csv bisa ditrace ke runs.csv (cross_check 0 bermasalah)",
   "bermasalah 0" in cctx, cctx.splitlines()[0] if cctx else "belum dijalankan")
ok("COMPARISON.md dihasilkan", os.path.exists(os.path.join(RESULTS, "COMPARISON.md")))
ok("log eksekusi tersimpan", len(glob.glob(os.path.join(ROOT, "logs", "*.log"))) >= 3)
cv = os.path.join(RESULTS, "code_version.json")
cvd = json.load(open(cv, encoding="utf-8")) if os.path.exists(cv) else {}
ok("versi kode tercatat (commit/hash + pustaka)", bool(cvd.get("commit")) and bool(cvd.get("libraries")),
   "commit=%s src=%s torch=%s" % (cvd.get("commit", "-"), cvd.get("src_sha256_12", "-"),
                                  cvd.get("libraries", {}).get("torch", "-")))

gagal = [c for c in checks if not c[0]]
print("=" * 74)
for good, name, detail in checks:
    print(("[ok]  " if good else "[--]  ") + name + (("  :: " + str(detail)) if detail else ""))
print("=" * 74)
print("TOTAL %d cek | lolos %d | belum %d" % (len(checks), len(checks) - len(gagal), len(gagal)))
if len(m) and "model" in m:
    print("\nBaris metrik saat ini:")
    print(m[["model", "tokenization", "test_loss", "perplexity", "next_word_acc"]].to_string(index=False))
sys.exit(1 if gagal else 0)
