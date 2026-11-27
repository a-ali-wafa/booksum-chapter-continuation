"""Penjaga eksekusi: pantau heartbeat LoRA, ambil keputusan batas waktu, lalu selesaikan artefak.

Aturan:
 - tunggu sampai tahap U1 (LoRA) mulai
 - baca heartbeat "micro X/Y ... perkiraan sisa Z menit"; kalau Z > MAX_EST_MIN, hentikan tahap itu
   dan jalankan ulang dengan --max-micro sehingga adapter tetap dihasilkan malam ini
 - jalankan generate + measure_nw + tabel + regenerasi notebook
 - tulis hasilnya ke logs/watchdog.log dan penanda logs/WATCHDOG_DONE
"""
import os, re, subprocess, sys, time
import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "logs", "run_chain2.log")
OUT = os.path.join(ROOT, "logs", "watchdog.log")
MAX_EST_MIN = 45
DEADLINE = time.time() + 6 * 3600
PAT = re.compile(r"perkiraan sisa (\d+) menit")


def kill_lora():
    """Bunuh HANYA proses latihan gpt2_models, jangan python lain (termasuk penjaga ini)."""
    killed = []
    for pr in psutil.process_iter(["pid", "cmdline"]):
        try:
            c = " ".join(pr.info["cmdline"] or [])
            if "gpt2_models.py" in c and "watchdog" not in c:
                pr.kill(); killed.append(pr.info["pid"])
        except Exception:
            pass
    log("proses latihan dihentikan: %s" % killed)


def log(msg):
    with open(OUT, "a", encoding="utf-8") as f:
        f.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), msg))
    print(msg, flush=True)


def sh(cmd, tag):
    log("jalankan: %s" % tag)
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    tail = ((r.stdout or "") + (r.stderr or "")).strip().split("\n")[-4:]
    log("  exit=%d | %s" % (r.returncode, " / ".join(x.strip() for x in tail if x.strip())))
    return r


def chain_done():
    try:
        return "RANTAI SELESAI" in open(LOG, encoding="utf-8", errors="ignore").read()
    except Exception:
        return False


def main():
    log("penjaga aktif; ambang ETA %d menit" % MAX_EST_MIN)
    # 1) tunggu tahap LoRA
    started = False
    while time.time() < DEADLINE:
        if chain_done():
            log("rantai sudah selesai sebelum LoRA dipantau; lanjut pasca-proses")
            started = True
            break
        txt = open(LOG, encoding="utf-8", errors="ignore").read() if os.path.exists(LOG) else ""
        if "U1 LoRA" in txt:
            started = True
            log("tahap LoRA terlihat; tunggu heartbeat")
            break
        time.sleep(20)
    if not started:
        log("waktu habis menunggu LoRA")

    # 2) baca ETA
    capped = False
    if "U1 LoRA" in open(LOG, encoding="utf-8", errors="ignore").read() and not chain_done():
        for _ in range(30):
            time.sleep(20)
            txt = open(LOG, encoding="utf-8", errors="ignore").read().replace("\r", "\n")
            est = PAT.findall(txt)
            if est:
                eta = int(est[-1])
                log("ETA terakhir LoRA = %d menit" % eta)
                if eta <= MAX_EST_MIN:
                    log("ETA wajar; biarkan berjalan")
                    break
                log("ETA terlalu panjang -> batasi dengan --max-micro 700")
                kill_lora()
                time.sleep(3)
                sh([sys.executable, "-u", "src/gpt2_models.py", "train", "--win", "T1_gpt2.npz",
                    "--max-micro", "700", "--epochs", "1", "--batch", "2", "--accum", "8",
                    "--lr", "2e-4", "--rank", "8", "--out", "u1_lora_cpu", "--eval-n", "150",
                    "--nw-n", "0"], "U1 LoRA berbatas (700 micro-batch)")
                capped = True
                break
        else:
            log("tidak ada heartbeat dalam 10 menit -> hentikan dan pakai versi berbatas")
            kill_lora()
            time.sleep(3)
            sh([sys.executable, "-u", "src/gpt2_models.py", "train", "--win", "T1_gpt2.npz",
                "--max-micro", "700", "--epochs", "1", "--batch", "2", "--accum", "8", "--lr", "2e-4",
                "--rank", "8", "--out", "u1_lora_cpu", "--eval-n", "150", "--nw-n", "0"],
               "U1 LoRA berbatas (700 micro-batch)")
            capped = True

    # 3) pastikan generate + pasca-proses jalan
    time.sleep(20)
    if not os.path.exists(os.path.join(ROOT, "models", "u1_lora_cpu", "adapter_config.json")):
        log("adapter belum ada; generate dilewati")
    else:
        sh([sys.executable, "-u", "src/gpt2_models.py", "generate", "--adapter", "models/u1_lora_cpu",
            "--tag", "U1_cpu", "--samples", "2", "--max-new", "200", "--eval-n", "150",
            "--nw-n", "60", "--batch", "2"], "generasi sampel U1")
    sh([sys.executable, "-u", "src/measure_nw.py", "--n", "300"], "samakan protokol next-word")
    sh([sys.executable, "-u", "src/make_comparison.py"], "tabel comparison")
    sh([sys.executable, "-u", "src/make_report_nb.py"], "notebook 01")
    sh([sys.executable, "-u", "src/make_colab.py"], "notebook Colab")
    sh([sys.executable, "-u", "src/verdict.py", "--champion", "U1_cpu"], "keputusan juara")
    sh([sys.executable, "-u", "src/check_ready.py"], "audit kesiapan")
    log("selesai (capped=%s)" % capped)
    open(os.path.join(ROOT, "logs", "WATCHDOG_DONE"), "w").write(
        "capped=%s at %s\n" % (capped, time.strftime("%H:%M:%S")))


if __name__ == "__main__":
    main()
