"""Hasilkan notebook Colab dari skrip di src/ supaya kode lokal dan kode final identik.

Pemakaian: python src/make_colab.py [--out colab/TA_NLP_01_data_model.ipynb]
"""
import argparse, base64, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
FILES = ["common.py", "prepare_data.py", "train_baselines.py", "gpt2_models.py",
         "diag_nw.py", "measure_nw.py", "verdict.py", "check_ready.py",
         "make_comparison.py", "code_version.py", "inference.py", "cross_check.py",
         "make_report_nb.py", "error_analysis.py", "make_rubrik.py"]

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})


def code(text):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": text})


md("""# Data & Model — Chapter Continuation pada BookSum (jalur GPU)

Notebook ini adalah jalur eksekusi final di Google Colab. Seluruh skrip Python ditanam di dalamnya dan
**identik byte-per-byte** dengan folder `src/` di repositori, jadi tidak ada dua versi kode yang bisa
menghasilkan angka berbeda. Urutan sel mengikuti `docs/EKSEKUSI.md` di repo.

**Prasyarat dan pengaturan.** `Runtime → Change runtime type → T4 GPU`. Jalankan sel instalasi lebih
dulu, lalu sel penulis skrip, kemudian Langkah 1 sampai 7 berurutan. Mount Drive pada Langkah 7 supaya
checkpoint dan tabel tersimpan permanen; tanpa itu hasil hilang saat sesi putus.

**Perkiraan waktu pada T4.** Data ±10 menit; baseline B1–B3 ±15 menit; B4 zero-shot ±10 menit; U1
(T3, 2 epoch) 60–90 menit; tiap iterasi putaran kedua 60–110 menit; uji stabilitas tiga seed ±10 menit.

**Yang dihasilkan.** `data/` (korpus, jendela, `stats.json`, `prompts.json`), `models/` (checkpoint
recurrent dan adapter LoRA), `results/` (`metrics.csv`, `runs.csv`, `comparison.csv`, `COMPARISON.md`,
`error_analysis.md`, `stability.csv`, `sampling.csv`, `verdict.json`, `code_version.json`,
`cross_check.txt`). Sel terakhir Langkah 6 menjalankan pemeriksaan kualitas: `verdict`, `cross_check`,
dan `check_ready` (26 cek) — tabel laporan hanya boleh mengutip angka setelah ketiganya hijau.
""")

code("""!pip -q install -U datasets transformers peft accelerate numpy pandas
import torch, transformers, datasets, peft
print('torch', torch.__version__, '| cuda', torch.cuda.is_available(),
      '| transformers', transformers.__version__, '| peft', peft.__version__)""")

code("""import base64, os
ROOT = '/content/ta_nlp'
for d in ('src','data/corpus','data/windows','models','results','logs'):
    os.makedirs(os.path.join(ROOT,d), exist_ok=True)
BLOBS = %BLOBS%
for name, blob in BLOBS.items():
    with open(os.path.join(ROOT,'src',name),'wb') as f:
        f.write(base64.b64decode(blob))
    print('tulis', name, os.path.getsize(os.path.join(ROOT,'src',name)), 'byte')""")

code("""%%capture
%cd /content/ta_nlp
import sys; sys.path.insert(0, '/content/ta_nlp/src')""")

md("""## Langkah 1 — Data
Bersihkan bab, buat split **per `book_id`** (tidak ada buku yang lintas split), susun jendela
256 token konteks + 128 token target untuk transformer, jendela 60 kata untuk model recurrent,
dan tier T1/T2/T3. Statistik ditulis ke `data/stats.json`.

Catatan penting dari perhitungan awal: `chapter_length` pada dataset ini menghitung **kata**, bukan karakter,
dan rata-rata satu buku hanya menyumbang 1,66 baris — karena itu bahan utamanya kelanjutan di dalam satu bab.""")

code("""%cd /content/ta_nlp
!python src/prepare_data.py""")

code("""import json
st = json.load(open('/content/ta_nlp/data/stats.json', encoding='utf-8'))
for k in ('rows_after_clean','unique_books','rows_per_split','books_leaking_across_split',
          'chapter_words_mean','chapter_words_median','share_aggregate','vocab_size',
          'oov_share_test','tiers','eval_windows_word','elapsed_sec'):
    print('%-28s %s' % (k, st.get(k)))
assert st['books_leaking_across_split'] == 0, 'ada buku yang muncul di dua split'""")

md("""## Langkah 2 — Baseline (sekali jalan, tanpa tuning)
B1 trigram terinterpolasi, B2 LSTM word-level, B3 GRU word-level. Angkanya masuk ke
`results/metrics.csv` dan `results/runs.csv`.

Ketiga model memakai tier yang sama (T2) supaya adil. Catatan dari uji lokal: kalau model recurrent hanya
melatih satu posisi per jendela, argmax-nya kolaps ke token `<OOV>` dan akurasinya persis sama dengan lantai
"selalu tebak OOV". Karena itu supervisinya dibuat per posisi (satu jendela 60 kata = 60 target), bukan
satu target per jendela.""")

code("""%cd /content/ta_nlp
!python src/train_baselines.py --model trigram --tier T2 --samples 5 --sample-words 100
!python src/train_baselines.py --model lstm --tier T2 --epochs 4 --batch 256 --lr 1e-3
!python src/train_baselines.py --model gru  --tier T2 --epochs 4 --batch 256 --lr 1e-3""")

code("""%cd /content/ta_nlp
!python src/diag_nw.py""")

md("""## Langkah 3 — B4 GPT-2 zero-shot (penanda batas)
Model hasil latih kita **harus** melewati angka di sel ini. Kalau tidak, putaran kedua U1 diarahkan ke
penyebabnya (learning rate, jumlah data, panjang konteks), bukan menambah baseline baru.""")

code("""%cd /content/ta_nlp
!python src/gpt2_models.py zero-shot --eval-n 1200 --nw-n 300 --batch 8""")

md("""## Langkah 4 — U1, model utama (GPT-2 small + LoRA)
Putaran pertama memakai konfigurasi dasar: rank 8, lr 2e-4, konteks 256+128 token, data T3,
early-save berdasarkan validation loss.""")

code("""%cd /content/ta_nlp
!python src/gpt2_models.py train --tier T3 --epochs 2 --batch 4 --accum 8 --lr 2e-4 --rank 8 --out u1_lora""")

code("""%cd /content/ta_nlp
!python src/gpt2_models.py generate --adapter models/u1_lora --tag U1 --samples 15 --max-new 300 --temperature 1.0 --top-p 0.92 --rep-penalty 1.1 --eval-n 1200 --nw-n 300 --batch 4""")

md("""## Langkah 5 — Putaran kedua (ubah SATU variabel saja)
Jalankan salah satu, lalu bandingkan `runs.csv`. Jangan menjalankan semuanya sekaligus; tujuan aturan ini
supaya kita tahu penyebab kenaikan atau penurunan angka.

```
(a) konteks 256 -> 512 : buat jendela baru, latih ulang
(b) rank 8 -> 16
(c) data T2 -> T3 sudah dipakai di putaran 1; naikkan epoch dengan early stop
(d) strategi sampling: temperature 0.7 / 1.0 / 1.2 dan top-p 0.9 / 0.95
```""")

code("""%cd /content/ta_nlp
# (a) konteks 512 token -> 128 target. --only-gpt2: korpus/vocab/stats/prompts tidak disentuh,
#     jadi seed evaluasi generasi tetap identik dengan percobaan sebelumnya.
#     PPL tetap diukur pada jendela uji 384 token yang sama supaya sebanding dengan U1 putaran 1.
!python src/prepare_data.py --only-gpt2 --ctx 512 --tgt 128 --stride 128
!python src/gpt2_models.py train --win T3_gpt2_c512.npz --epochs 2 --batch 2 --accum 16 --lr 2e-4 --rank 8 --out u1_lora_c512
!python src/gpt2_models.py generate --adapter models/u1_lora_c512 --tag U1_c512 --samples 5 --max-new 400 --eval-n 800 --nw-n 200 --batch 2""")

code("""%cd /content/ta_nlp
# (b) rank 16 pada konteks standar
!python src/gpt2_models.py train --tier T3 --epochs 2 --batch 4 --accum 8 --lr 2e-4 --rank 16 --out u1_lora_r16
!python src/gpt2_models.py generate --adapter models/u1_lora_r16 --tag U1_r16 --samples 5 --max-new 300 --eval-n 1200 --nw-n 300 --batch 4""")

code("""%cd /content/ta_nlp
# (d) grid sampling pada model final terbaik (ganti tag/adapter sesuai pemenang)
import subprocess
for temp, topp in [(0.7, 0.90), (1.0, 0.92), (1.2, 0.95)]:
    tag = "U1_T%02d_P%02d" % (round(temp * 10), round(topp * 100))
    cmd = ["python", "src/gpt2_models.py", "generate", "--adapter", "models/u1_lora",
           "--tag", tag, "--samples", "3", "--max-new", "300", "--temperature", str(temp),
           "--top-p", str(topp), "--eval-n", "0", "--nw-n", "0", "--batch", "4"]
    print("==", tag); subprocess.run(cmd, check=True, cwd="/content/ta_nlp")""")

md("""### Uji stabilitas tiga seed (kriteria "stabil" di Bagian 4)
Mutu model utama tidak boleh bergantung satu contoh terbaik. Generate ulang dengan tiga seed pada adapter
yang sama, lalu lihat sebarannya: kalau distinct-1 dan self-BLEU bergerak dalam rentang sempit, klaim
"stabil" punya angka. Ini murah (tanpa training ulang) jadi wajib dijalankan.""")

code("""%cd /content/ta_nlp
import subprocess, pandas as pd
for seed in (1, 2, 3):
    subprocess.run(["python", "src/gpt2_models.py", "generate", "--adapter", "models/u1_lora",
                    "--tag", "U1_seed%d" % seed, "--samples", "5", "--max-new", "300",
                    "--seed", str(seed), "--eval-n", "0", "--nw-n", "0", "--batch", "4"], check=True)
m = pd.read_csv("results/metrics.csv")
s = m[m["model"].str.startswith("U1_seed")][["model", "distinct1", "distinct2", "self_bleu", "infer_sec_300tok"]]
print(s.to_string(index=False))
for c in ("distinct1", "distinct2", "self_bleu"):
    v = pd.to_numeric(s[c], errors="coerce").dropna()
    print("%s: rentang %.3f - %.3f (selisih %.3f)" % (c, v.min(), v.max(), v.max() - v.min()))""")

md("""## Langkah 6 — Samakan protokol, putuskan juara, lalu arsip

`measure_nw.py` menghitung ulang next-word accuracy B1-B3 memakai protokol 40 kata yang sama seperti B4/U1,
sehingga kolom akurasi di tabel benar-benar sebanding. `verdict.py` memutuskan juara dari aturan tertulis
(bukan selera), dan `check_ready.py` memeriksa kelengkapan artefak.""")

code("""%cd /content/ta_nlp
!python src/measure_nw.py --n 300
!python src/code_version.py
!python src/make_comparison.py
!python src/error_analysis.py
!python src/make_rubrik.py
!python src/verdict.py --champion U1
!python src/make_report_nb.py
!python src/cross_check.py
!python src/check_ready.py""")

md("""## Langkah 7 — Tabel hasil, arsip, dan Drive""")

code("""import pandas as pd, os
os.chdir('/content/ta_nlp')
m = pd.read_csv('results/metrics.csv')
r = pd.read_csv('results/runs.csv')
pd.set_option('display.width', 200)
print('=== metrics.csv ==='); print(m.to_string(index=False))
print(); print('=== runs.csv ==='); print(r[['run_id','model','tier','epochs','ctx','val_loss','test_loss','perplexity','nw_acc','train_sec','status']].to_string(index=False))""")

code("""# Simpan checkpoint + hasil ke Drive (isi ROOT_DRIVE bila folder berbeda)
import os, shutil, time
try:
    from google.colab import drive
    if not os.path.isdir('/content/drive/MyDrive'):
        drive.mount('/content/drive')
    dst = '/content/drive/MyDrive/TA_NLP_2A/run_%s' % time.strftime('%Y%m%d-%H%M')
    os.makedirs(dst, exist_ok=True)
    for d in ('models','results','data/corpus','data/stats.json','data/windows'):
        src = os.path.join('/content/ta_nlp', d)
        out = os.path.join(dst, os.path.basename(d))
        (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, out)
    print('tersimpan di', dst)
except Exception as e:
    print('Drive tidak tersedia:', type(e).__name__, e)""")

code("""# Alternatif tanpa Drive: unduh arsip hasil
import shutil, os
shutil.make_archive('/content/ta_nlp_hasil', 'zip', '/content/ta_nlp', '.')
from google.colab import files
files.download('/content/ta_nlp_hasil.zip')""")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "colab", "TA_NLP_01_data_model.ipynb"))
    args = ap.parse_args()
    blobs = {f: base64.b64encode(open(os.path.join(SRC, f), "rb").read()).decode() for f in FILES}
    out = []
    for c in cells:
        src = c["source"]
        if isinstance(src, str) and "%BLOBS%" in src:
            src = src.replace("%BLOBS%", json.dumps(blobs, indent=1))
        src = src.splitlines(keepends=True) if isinstance(src, str) else src
        c = dict(c); c["source"] = src
        out.append(c)
    nb = {"cells": out, "metadata": {"colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(nb, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("notebook:", args.out, "| sel:", len(out), "| ukuran:",
          round(os.path.getsize(args.out) / 1024, 1), "KB")


if __name__ == "__main__":
    main()
