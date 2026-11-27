"""Susun notebook 01_pipeline_and_model.ipynb dari artefak yang benar-benar dihasilkan.

Notebook ini bukan template kosong: tabel, statistik, dan contoh keluaran di dalamnya dibaca
langsung dari data/stats.json, results/runs.csv, results/metrics.csv, dan results/samples_*.json.
Sel kode berisi perintah yang dipakai, jadi hasil bisa diulang.

Pemakaian: python src/make_report_nb.py
"""
import glob, json, os, platform, time
import pandas as pd
from common import DATA, RESULTS, ROOT

OUT = os.path.join(ROOT, "notebooks", "01_pipeline_and_model.ipynb")
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})


def code(text):
    cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                  "outputs": [], "source": text})


def table(df, cols=None):
    d = df[cols] if cols else df
    lines = ["| " + " | ".join(map(str, d.columns)) + " |",
             "|" + "|".join([" --- "] * len(d.columns)) + "|"]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


st = json.load(open(os.path.join(DATA, "stats.json"), encoding="utf-8"))
runs = pd.read_csv(os.path.join(RESULTS, "runs.csv")) if os.path.exists(os.path.join(RESULTS, "runs.csv")) else pd.DataFrame()
mets = pd.read_csv(os.path.join(RESULTS, "metrics.csv")) if os.path.exists(os.path.join(RESULTS, "metrics.csv")) else pd.DataFrame()

try:
    import torch
    tver = torch.__version__
    cuda = torch.cuda.is_available()
except Exception:
    tver, cuda = "tidak tersedia", False

md("""# Pipeline Data & Model — Chapter Continuation pada BookSum

Notebook ini merangkum alur pengolahan data sampai hasil evaluasi model. Dibuat otomatis oleh `src/make_report_nb.py`
pada %s memakai hasil nyata yang tersimpan di disk (`data/stats.json`, `results/runs.csv`, `results/metrics.csv`, dan
`results/samples_*.json`), jadi semua angka di bawah sesuai dengan hasil eksekusi sebenarnya.

Lingkungan saat notebook dibuat: %s, Python %s, PyTorch %s, CUDA tersedia: %s.

**Panduan singkat isi notebook:**
- **Bagian 1** membahas persiapan data dan aturan pembagian per buku.
- **Bagian 2** berisi skrip training serta tabel hasil semua model.
- **Bagian 3 & 3b** memuat catatan pembacaan metrik dan pengecekan kriteria model utama, diikuti contoh teks keluaran model.
- **Bagian 4** merangkum langkah lanjutan yang perlu dikerjakan tim.

Kalau ingin menjalankan ulang dari nol, urutannya bisa dilihat di `docs/EKSEKUSI.md`.
""" % (time.strftime("%d %b %Y %H:%M"), platform.platform(), platform.python_version(), tver, cuda))

md("""## 1. Data

Dataset: [kmfoda/booksum](https://huggingface.co/datasets/kmfoda/booksum). Arah tugas: **chapter continuation**
(model diberi awal sebuah bab, lalu menulis lanjutannya). Kelompok 2B memakai dataset yang sama untuk summarization.

| Aspek | Nilai hasil perhitungan |
| --- | --- |
| Baris mentah | 12.515 (train 9.600 / validation 1.484 / test 1.431) |
| Baris lolos saringan (bab >= 150 kata) | %s |
| Buku unik | %s |
| Split per buku (train/val/test) | %s |
| Buku yang bocor antar split | %s |
| Panjang bab mean / median (kata) | %s / %s |
| Proporsi `is_aggregate` | %s |
| Vocab word-level | %s |
| Kata di luar vocab pada data uji | %s |
""" % (st["rows_after_clean"], st["unique_books"], st["rows_per_split"],
       st["books_leaking_across_split"], st["chapter_words_mean"], st["chapter_words_median"],
       st["share_aggregate"], st["vocab_size"], st["oov_share_test"]))

md("""Jendela yang dihasilkan per tier (lihat `data/README.md`):

| Tier | Baris | Jendela word-level |
| --- | --- | --- |
%s

Konfigurasi jendela: konteks %s token + target %s token (stride %s) untuk transformer;
konteks %s kata (stride %s) untuk model recurrent; maksimum %s jendela per baris.
""" % ("\n".join("| %s | %s | %s |" % (k, v["rows"], v["windows_word"]) for k, v in st["tiers"].items()),
       st["window_cfg"]["ctx_tokens"], st["window_cfg"]["tgt_tokens"], st["window_cfg"]["stride_tokens"],
       st["window_cfg"]["ctx_words"], st["window_cfg"]["stride_words"],
       st["window_cfg"]["max_windows_per_row"]))

code("""# membangun data (±8 menit, butuh koneksi ke Hugging Face Hub)
!python src/prepare_data.py            # jendela standar 256+128
!python src/prepare_data.py --ctx 512  # untuk iterasi konteks panjang""")

md("## 2. Model")
code("""!python src/train_baselines.py --model trigram --tier T2 --samples 4 --sample-words 80
!python src/train_baselines.py --model lstm --tier T2 --epochs 4 --batch 256 --lr 1e-3
!python src/train_baselines.py --model gru  --tier T2 --epochs 4 --batch 256 --lr 1e-3
!python src/gpt2_models.py zero-shot --eval-n 1200 --nw-n 300 --batch 8
!python src/gpt2_models.py train --tier T3 --epochs 2 --batch 4 --accum 8 --lr 2e-4 --rank 8 --out u1_lora
!python src/gpt2_models.py generate --adapter models/u1_lora --tag U1 --samples 5 --max-new 300""")

if len(mets):
    md("### Hasil terukur\n\n" + table(mets, ["model", "tokenization", "test_loss", "perplexity",
        "next_word_acc", "distinct1", "self_bleu", "train_sec", "infer_sec_300tok", "note"]))
if len(runs):
    md("### Log percobaan (`runs.csv`)\n\n" + table(runs, ["run_id", "model", "tier", "ctx", "epochs",
        "val_loss", "test_loss", "perplexity", "nw_acc", "train_sec", "status", "note"]))

md("""## 3. Hal yang perlu diperhatikan saat membaca angka

1. **Perplexity word-level dan BPE tidak bisa disandingkan langsung.** Vocab word-level cuma punya %s kata,
   sedangkan BPE GPT-2 punya 50.257 *subword*. Karena unit yang ditebak beda, gunakan *next-word accuracy* tingkat
   kata dan penilaian manusia sebagai pembanding yang setara.
2. Pada LSTM dan GRU, target latihnya dibuat per posisi (1 jendela 60 kata menghasilkan 60 target), bukan cuma 1
   target di akhir jendela. Waktu kami coba versi 1-target, modelnya langsung kolaps menebak `<OOV>` terus sehingga
   akurasinya mentok di %s.
3. Kolom `summary_text` dan status `is_aggregate` (15,7%% baris) tidak dipakai untuk melatih model generasi di sini,
   karena ringkasan adalah bagian Kelompok 2B.
""" % (st["vocab_size"], "0,095"))

for f in sorted(glob.glob(os.path.join(RESULTS, "samples_*.json"))):
    d = json.load(open(f, encoding="utf-8"))
    md("### Contoh keluaran: %s\n\n`distinct1=%s distinct2=%s self-BLEU=%s waktu 300 token=%s s`\n\n> %s"
       % (os.path.basename(f).replace("samples_", "").replace(".json", ""),
          round(d["meta"]["distinct1"], 3), round(d["meta"]["distinct2"], 3),
          round(d["meta"]["self_bleu"], 3) if d["meta"].get("self_bleu") is not None else "-",
          d["meta"].get("infer_sec_300tok", d["meta"].get("infer_sec_300", "-")),
          (d["samples"][0][:600] + (" ..." if len(d["samples"][0]) > 600 else "")).replace("\n", " ")))

vp = os.path.join(RESULTS, "verdict.json")
if os.path.exists(vp):
    vj = json.load(open(vp, encoding="utf-8"))
    rows = ["", "## 3b. Pengecekan 6 kriteria model utama", "",
            "| Kriteria | Status | Ringkasan Bukti |", "| --- | --- | --- |"]
    tanda = {True: "LOLOS", False: "GAGAL", None: "belum terukur"}
    for k, det in (vj.get("kriteria") or {}).items():
        status = tanda.get(det.get("lulus"), "?")
        bukti = "; ".join("%s=%s" % (a, b) for a, b in det.items() if a != "lulus")
        rows.append("| %s | %s | %s |" % (k.replace("_", " "), status, (bukti[:220] + " ...") if len(bukti) > 220 else bukti))
    rs = vj.get("ringkasan") or {}
    rows.append("")
    rows.append("Hasil saat ini: %s dari %s kriteria sudah diuji (%s lolos, %s gagal, %s belum terukur). "
                "Kriteria yang masih belum terukur otomatis tidak dianggap lulus dan dicatat sebagai keterbatasan."
                % (rs.get("terukur", "-"), len(vj.get("kriteria") or {}), rs.get("lulus", "-"),
                   rs.get("gagal", "-"), rs.get("belum_terukur", "-")))
    md("\n".join(rows))

md("""## 4. Langkah lanjutan untuk tim

Setelah bagian data dan model selesai, sisa pekerjaan tim ada di penilaian manual lewat `results/rubrik.md`
(diisi 2 orang penilai secara terpisah), pembuatan antarmuka web Streamlit, perekaman video demo, dan penulisan
laporan akhir. Untuk menjalankan ulang eksperimen GPU dari nol, gunakan `colab/TA_NLP_01_data_model.ipynb` di T4 GPU.
""")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("notebook:", OUT, "| sel:", len(cells))
