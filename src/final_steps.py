"""Tahap terakhir setelah penjaga selesai: samakan sampel B4, susun ulang tabel, audit.

Kenapa terpisah dari watchdog.py: proses penjaga pernah membunuh semua proses yang nama
baris perintahnya memuat "gpt2_models.py". Berkas ini dipanggil sebagai
`python src/final_steps.py` sehingga tidak ikut kena, sementara pemanggilan di bawah
menunggu sampai penjaga benar-benar selesai (penanda logs/WATCHDOG_DONE).

Pemakaian: python src/final_steps.py
"""
import json, os, subprocess, sys, time
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DONE = os.path.join(ROOT, "logs", "WATCHDOG_DONE")
LOGF = os.path.join(ROOT, "logs", "final_steps.log")


def log(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    with open(LOGF, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def sh(cmd, tag):
    log("jalankan: %s" % tag)
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    tail = ((r.stdout or "") + (r.stderr or "")).strip().split("\n")[-3:]
    log("  exit=%d | %s" % (r.returncode, " / ".join(x.strip() for x in tail if x.strip())))
    return r


def main():
    t_end = time.time() + 5 * 3600
    while time.time() < t_end and not os.path.exists(DONE):
        time.sleep(30)
    if not os.path.exists(DONE):
        log("penjaga belum selesai dalam 5 jam; berhenti")
        return
    log("penjaga selesai: %s" % open(DONE, encoding="utf-8").read().strip())
    time.sleep(10)

    # B4 diukur dengan jumlah sampel yang sama dengan baseline lain (300 jendela / 300 prompt)
    sh([sys.executable, "-u", "src/gpt2_models.py", "zero-shot", "--eval-n", "300",
        "--nw-n", "300", "--batch", "4"], "B4 zero-shot n=300")
    ad = os.path.join(ROOT, "models", "u1_lora_cpu", "adapter_config.json")
    if os.path.exists(ad):
        # generate() hanya mengukur 60 prompt karena mahal di CPU; angka yang masuk tabel
        # perbandingan harus memakai jumlah sampel yang sama seperti baseline
        sh([sys.executable, "-u", "src/gpt2_models.py", "nextword", "--adapter", "models/u1_lora_cpu",
            "--tag", "U1_cpu", "--nw-n", "300"], "U1 next-word n=300")
    else:
        log("adapter u1_lora_cpu tidak ditemukan; pengukuran U1 n=300 dilewati")
    sh([sys.executable, "-u", "src/code_version.py"], "catat versi kode & lingkungan")
    sh([sys.executable, "-u", "src/inference.py", "--selftest", "--adapter", "models/u1_lora_cpu",
        "--max-new", "40"], "uji muat checkpoint lewat jalur UI")
    sh([sys.executable, "-u", "src/make_comparison.py"], "tabel comparison")
    sh([sys.executable, "-u", "src/error_analysis.py"], "error analysis")
    sh([sys.executable, "-u", "src/make_rubrik.py"], "lembar rubrik")
    # urutan penting: verdict ditulis dulu, baru notebook laporan menyertakan tabel keputusannya
    sh([sys.executable, "-u", "src/verdict.py", "--champion", "U1_cpu"], "keputusan juara")
    sh([sys.executable, "-u", "src/make_report_nb.py"], "notebook 01")
    sh([sys.executable, "-u", "src/make_colab.py"], "notebook Colab")
    sh([sys.executable, "-u", "src/cross_check.py"], "trace metrics.csv ke runs.csv")
    r = sh([sys.executable, "-u", "src/check_ready.py"], "audit kesiapan")
    out = (r.stdout or "") + (r.stderr or "")
    try:
        cmp = pd.read_csv(os.path.join(ROOT, "results", "comparison.csv"))
        log("TABEL AKHIR:\n" + cmp.to_string(index=False))
    except Exception as e:
        log("tabel belum ada: %s" % e)
    for ln in out.splitlines():
        if ln.startswith("TOTAL") or ln.startswith("[--]"):
            log("AUDIT " + ln)
    if os.path.exists(os.path.join(ROOT, "results", "verdict.json")):
        log("VERDICT " + json.dumps(json.load(
            open(os.path.join(ROOT, "results", "verdict.json"), encoding="utf-8")),
            ensure_ascii=False)[:900])
    log("SELESAI TAHAP AKHIR")


if __name__ == "__main__":
    main()
