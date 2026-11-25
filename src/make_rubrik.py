"""Lembar penilaian manusia (rubrik) untuk evaluasi kualitatif, siap diisi dua penilai.

Rencana kerja Bagian 6 meminta 10-15 prompt, dua penilai, skala 1-5 pada lima aspek, dan selisih antar
penilai dilaporkan apa adanya (tidak dirata-ratakan diam-diam). Skrip ini menyusun lembar dari keluaran
yang benar-benar ada di `results/samples_*.json`; kalau jumlah prompt yang tersedia kurang dari 10,
kekurangan itu dicetak sebagai catatan limitasi, bukan disembunyikan.

Pemakaian: python src/make_rubrik.py [--models U1,B2_lstm,B3_gru]
Hasil: results/rubrik.md (untuk diisi) dan results/rubrik_schema.json (format hasil yang dibaca verdict.py)
"""
import argparse, json, os
from common import DATA, RESULTS

ASPEK = [("koherensi_dengan_prompt", "Seberapa nyambung lanjutan ini dengan prompt (1=melenceng total, 5=satu alur)"),
         ("konsistensi_tokoh_dan_alur", "Tokoh dan alur bertahan (1=tokoh berubah/hilang, 5=konsisten)"),
         ("grammar", "Tata bahasa Inggris (1=hampir tidak terbaca, 5=bersih)"),
         ("tingkat_repetisi", "Keberulangan (1=berulang terus, 5=ragam)"),
         ("kegunaan_sebagai_lanjutan", "Layak dipakai sebagai lanjutan bab (1=tidak, 5=ya)")]


def load(tag):
    p = os.path.join(RESULTS, "samples_%s.json" % tag)
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="U1,B2_lstm,B3_gru")
    ap.add_argument("--excerpt", type=int, default=700)
    args = ap.parse_args()
    os.chdir(os.path.dirname(RESULTS))
    prompts = json.load(open(os.path.join(DATA, "prompts.json"), encoding="utf-8"))
    data = {t: load(t) for t in args.models.split(",")}
    data = {k: v for k, v in data.items() if v and v.get("samples")}
    n = min(len(v["samples"]) for v in data.values()) if data else 0
    urut = list(data)

    L = ["# Lembar Penilaian Manusia — Chapter Continuation (BookSum)", "",
         "Isi satu angka 1-5 untuk tiap sel. Dua penilai menilai secara terpisah sebelum angka digabung.",
         "Teks tidak disunting; kalau terpotong, itu memang keluaran model.", "",
         "Setelah diisi, salin hasilnya ke `results/rubrik.json` mengikuti format `rubrik_schema.json`",
         "(kolom `champion_mean`, `baseline_mean`, dan `selisih_penilai`); `verdict.py` memakai berkas itu",
         "untuk kriteria 'dinilai manusia lebih baik'.", "",
         "**Aspek**", ""]
    for k, d in ASPEK:
        L.append("- `%s` — %s" % (k, d))
    L.append("")
    if n < 10:
        L.append("> Catatan limitasi: hanya %d prompt yang punya keluaran untuk semua model (%s). "
                 "Rencana kerja menargetkan 10-15 prompt; tambah sampel dengan menaikkan `--samples` "
                 "pada `gpt2_models.py generate` dan `train_baselines.py --samples`, lalu jalankan ulang "
                 "skrip ini.\n" % (n, ", ".join(urut)))
    for i in range(n):
        p = prompts[i]["prompt"] if i < len(prompts) else "(prompt tidak tercatat)"
        L.append("## Prompt %d — buku %s (%s)\n" % (i + 1, prompts[i].get("book_id", "?"),
                                                    prompts[i].get("source", "?")))
        L.append("**Awalan bab:** " + p.replace("\n", " ")[:400] + " ...\n")
        for t in urut:
            L.append("**%s:** %s\n" % (t, data[t]["samples"][i].replace("\n", " ")[:args.excerpt]))
        L.append("| Penilai | " + " | ".join(k for k, _ in ASPEK) + " |")
        L.append("| --- | " + " | ".join(["---"] * len(ASPEK)) + " |")
        for r in ("A", "B"):
            L.append("| %s | " % r + " | ".join([" "] * len(ASPEK)) + " |")
        L.append("")
    open(os.path.join(RESULTS, "rubrik.md"), "w", encoding="utf-8").write("\n".join(L))

    schema = {"catatan": "isi setelah penilaian; verdict.py membaca champion_mean dan baseline_mean",
              "aspek": [k for k, _ in ASPEK], "jumlah_prompt": n, "models": urut,
              "penilai": [{"id": "A", "skor": {}}, {"id": "B", "skor": {}}],
              "champion_mean": None, "baseline_mean": None,
              "selisih_penilai": None}
    json.dump(schema, open(os.path.join(RESULTS, "rubrik_schema.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("rubrik.md ditulis | model:", urut, "| prompt terisi:", n, "| target rencana: 10-15")


if __name__ == "__main__":
    main()
