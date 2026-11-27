"""Antarmuka Web Streamlit untuk Chapter Continuation (Kelompok 2A).

Menampilkan halaman tunggal tanpa login/database yang secara default memuat
model utama U1 (GPT-2 small + LoRA rank 8) dengan pemilih varian U1_c512 / U1_r16,
generasi teks mengalir token demi token, kartu konfigurasi beserta metrik NLP &
diagnosis error langsung, rujukan asli buku, serta sakelar pembanding terhadap
model baseline (B4/B3/B2/B1).

Jalankan:
    streamlit run app/ui.py
"""
import json
import os
import re
import sys
import threading
import time

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import inference  # noqa: E402

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\u2019\-]*")
META_RE = re.compile(
    r"\b(in this story|the story (is|tells)|this chapter|the author|in conclusion|"
    r"as a reader|it is important to note|i cannot|as an ai)\b",
    re.I,
)
NAME_RE = re.compile(r"\b[A-Z][a-z]{3,}\b")
TERMINAL_RE = re.compile(r'[.!?"\u201d\u2019]\s*$')
SENTENCE_END_RE = re.compile(r'[.!?]["\u201d\'\)]*(?=\s|$)')
STOP_CAP = {"the", "a", "an", "in", "on", "and", "but", "for", "his", "her"}

VARIANT_ADAPTERS = {
    "U1 — GPT-2 Small + LoRA r=8, ctx 256 (Default)": ("U1", "models/u1_lora"),
    "U1_c512 — GPT-2 Small + LoRA r=8, ctx 512": ("U1_c512", "models/u1_lora_c512"),
    "U1_r16 — GPT-2 Small + LoRA r=16, ctx 256": ("U1_r16", "models/u1_lora_r16"),
}

st.set_page_config(
    page_title="BookSum Paragraph Continuation — Kelompok 2A",
    page_icon="📖",
    layout="wide",
)


def trim_to_sentence_end(text):
    """Potong teks di akhir kalimat utuh terakhir agar tidak terpotong di tengah klausa."""
    matches = list(SENTENCE_END_RE.finditer(text.strip()))
    if not matches:
        return text
    last = matches[-1]
    if last.end() < len(text) * 0.45:
        return text
    return text[: last.end()].strip()


def distinct_n_pure(toks, n):
    if len(toks) < n:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return (len(set(grams)) / len(grams)) if grams else 0.0


def analyse_output(text, prompt, reference=""):
    """Hitung Distinct-1/2, topic overlap, dan diagnosis 6 kategori kesalahan."""
    toks = WORD_RE.findall(text.lower())
    ctx_words = set(WORD_RE.findall((prompt + " " + reference).lower()))
    isi = {w for w in set(toks) if len(w) > 4}
    overlap = len(isi & ctx_words) / max(len(isi), 1)
    grams12 = [tuple(toks[i : i + 12]) for i in range(len(toks) - 11)]
    loop12 = max((grams12.count(g) for g in set(grams12)), default=1) if grams12 else 1
    phrase_loop = loop12 >= 3
    drift = bool(toks) and overlap < 0.0216
    nama_prompt = {x for x in NAME_RE.findall(prompt) if x.lower() not in STOP_CAP}
    nama_keluar = set(NAME_RE.findall(text))
    tokoh_hilang = bool(nama_prompt) and not (nama_prompt & nama_keluar)
    meta = bool(META_RE.search(text))
    terputus = not TERMINAL_RE.search(text.strip()) or len(text.strip()) < 40
    aneh = bool(re.search(r"<OOV>|[a-z]{18,}|\b\w+##\w*\b|\s{3,}", text))
    flags = [
        name
        for name, hit in (
            ("Phrase loop (12-gram)", phrase_loop),
            ("Topic drift", drift),
            ("Entity drop / shift", tokoh_hilang),
            ("Expository meta-text", meta),
            ("Truncated sentence", terputus),
            ("Decoding / <OOV> artifact", aneh),
        )
        if hit
    ]
    return {
        "distinct1": round(distinct_n_pure(toks, 1), 3),
        "distinct2": round(distinct_n_pure(toks, 2), 3),
        "overlap": round(overlap, 3),
        "loop12": loop12,
        "flags": flags or ["Clean (0 error flags)"],
    }


@st.cache_data(show_spinner=False)
def load_prompts():
    path = os.path.join(ROOT, "data", "prompts.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return [
        {
            "book_id": "Contoh Bawaan",
            "source": "booksum",
            "prompt": (
                "The night had settled quietly over the old manor when Arthur stepped "
                "onto the stone terrace. For three weeks no letter had arrived from London, "
                "and every servant in the house seemed to speak in whispers whenever his "
                "brother's name was mentioned."
            ),
            "reference": "",
        }
    ]


@st.cache_data(show_spinner=False)
def load_comparison_table():
    path = os.path.join(ROOT, "results", "comparison.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data(show_spinner=False)
def load_archived_outputs():
    """Muat sampel keluaran nyata dari results/rubrik.md dan results/COMPARISON.md."""
    archive = {}
    rubrik_path = os.path.join(ROOT, "results", "rubrik.md")
    if os.path.exists(rubrik_path):
        cur_idx = None
        for line in open(rubrik_path, encoding="utf-8"):
            m = re.match(r"^##\s+Prompt\s+(\d+)\s+", line)
            if m:
                cur_idx = int(m.group(1)) - 1
                continue
            if cur_idx is not None:
                m2 = re.match(r"^\*\*([A-Za-z0-9_]+):\*\*\s*(.+)$", line.rstrip("\r\n"))
                if m2 and m2.group(1) != "Awalan bab":
                    archive[(m2.group(1), cur_idx)] = m2.group(2).strip()
    comp_path = os.path.join(ROOT, "results", "COMPARISON.md")
    if os.path.exists(comp_path):
        cur_tag = None
        for line in open(comp_path, encoding="utf-8"):
            m = re.match(r"^\*\*([A-Za-z0-9_]+)\*\*\s+—", line)
            if m:
                cur_tag = m.group(1)
                continue
            if cur_tag and line.startswith("> "):
                archive.setdefault((cur_tag, 0), line[2:].strip())
                cur_tag = None
    return archive


@st.cache_resource(show_spinner="Memuat model utama...")
def get_gpt2_model(adapter_rel):
    return inference.load_model(adapter_rel)


@st.cache_resource(show_spinner="Memuat model baseline word-level...")
def get_rnn_model(kind):
    return inference.load_rnn(kind)


def stream_gpt2(model, tok, prompt, max_new, temperature, top_p, rep_penalty, seed):
    """Stream kelanjutan teks dari model GPT-2/LoRA token demi token."""
    import torch
    from transformers import TextIteratorStreamer

    dev = next(model.parameters()).device
    max_ctx = max(64, 1024 - int(max_new))
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    if len(ids) > max_ctx:
        ids = ids[-max_ctx:]
    if not ids:
        yield "", {"n_tokens": 0, "n_words": 0, "sec": 0.0, "tok_per_sec": 0.0}
        return

    input_ids = torch.tensor([ids], dtype=torch.long, device=dev)
    if seed is not None:
        torch.manual_seed(int(seed))

    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kw = {
        "input_ids": input_ids,
        "max_new_tokens": int(max_new),
        "pad_token_id": tok.eos_token_id,
        "repetition_penalty": float(rep_penalty),
        "streamer": streamer,
    }
    if temperature and temperature > 0:
        kw.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
    else:
        kw.update(do_sample=False)

    err_holder = []

    def _run():
        try:
            with torch.no_grad():
                model.generate(**kw)
        except Exception as exc:  # pragma: no cover
            err_holder.append(exc)

    t0 = time.time()
    th = threading.Thread(target=_run, daemon=True)
    th.start()

    acc = []
    for chunk in streamer:
        acc.append(chunk)
        text_now = "".join(acc)
        elapsed = time.time() - t0
        yield text_now, {"sec": round(elapsed, 2)}

    th.join()
    if err_holder:
        raise err_holder[0]

    final_text = "".join(acc)
    elapsed = max(time.time() - t0, 1e-6)
    n_tok = len(tok(final_text, add_special_tokens=False)["input_ids"])
    n_words = len(final_text.split())
    yield final_text, {
        "n_tokens": n_tok,
        "n_words": n_words,
        "sec": round(elapsed, 2),
        "tok_per_sec": round(n_tok / elapsed, 1),
    }


def stream_rnn(kind, prompt, n_words, temperature, seed):
    """Generate kelanjutan kata untuk baseline B2 (LSTM) / B3 (GRU) secara bertahap."""
    import random
    import torch
    import torch.nn.functional as F
    from common import tokenize_words

    model, cfg, vocab, inv = get_rnn_model(kind)
    dev = inference.device()
    if seed is not None:
        random.seed(int(seed))
        torch.manual_seed(int(seed))

    words = [w.lower() for w in tokenize_words(prompt)][-cfg["ctx"] :]
    out = []
    t0 = time.time()
    with torch.no_grad():
        for i in range(int(n_words)):
            ids = [vocab.get(w, vocab["<OOV>"]) for w in words]
            ids = ([0] * (cfg["ctx"] - len(ids)) + ids)[-cfg["ctx"] :]
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            logits = model(x)[0, -1].float()
            probs = F.softmax(logits / max(float(temperature), 1e-3), dim=-1)
            if temperature > 0:
                nid = int(torch.multinomial(probs, 1).item())
            else:
                nid = int(probs.argmax().item())
            w = inv.get(nid, "<OOV>")
            words.append(w)
            out.append(w)
            if (i + 1) % 6 == 0 or i == int(n_words) - 1:
                visible = " ".join(tok for tok in out if tok not in ("<OOV>", "<PAD>"))
                n_oov = sum(1 for tok in out if tok in ("<OOV>", "<PAD>"))
                elapsed = max(time.time() - t0, 1e-6)
                yield visible, {
                    "n_tokens": len(out),
                    "n_words": len(visible.split()),
                    "n_oov": n_oov,
                    "sec": round(elapsed, 2),
                    "tok_per_sec": round(len(out) / elapsed, 1),
                }


def render_config_card(model_label, stats, params, diag=None, extra_note=""):
    """Tampilkan kartu ringkasan konfigurasi, metrik NLP, dan diagnosis error di bawah hasil."""
    seed_lbl = str(params["seed"]) if params["seed"] is not None else "Acak"
    with st.container(border=True):
        st.markdown(f"**Kartu Konfigurasi — {model_label}**")
        lines = [
            f"- **Panjang hasil:** `{stats.get('n_tokens', 0)}` token (`{stats.get('n_words', 0)}` kata)",
            f"- **Waktu & kecepatan:** `{stats.get('sec', 0)} s` (`{stats.get('tok_per_sec', 0)} tok/s`)",
            f"- **Parameter:** `T={params['temperature']}`, `top-p={params['top_p']}`, "
            f"`max={params['max_new']}`, `seed={seed_lbl}`",
        ]
        if diag:
            lines.append(
                f"- **Metrik NLP langsung:** `Distinct-1={diag['distinct1']}`, "
                f"`Distinct-2={diag['distinct2']}`, `Topic overlap={diag['overlap']}`, "
                f"`Loop-12={diag['loop12']}`"
            )
            lines.append(f"- **Diagnosis error otomatis:** {', '.join(diag['flags'])}")
        st.markdown("\n".join(lines))
        if extra_note:
            st.caption(extra_note)


def run_single_model(tag, live_ok, live_gen_fn, archive, selected_idx, prompt_text, ref_text, placeholder):
    """Jalankan inferensi langsung atau putar ulang arsip nyata jika checkpoint belum ada."""
    if live_ok:
        final_text, stats = "", {}
        for txt, st_info in live_gen_fn():
            final_text = txt
            stats = st_info
            placeholder.markdown(final_text + " ▌")
        placeholder.markdown(final_text or "_Tidak ada teks yang dihasilkan._")
        return final_text, stats, "Inferensi langsung"

    key = (tag, selected_idx)
    if key in archive:
        text = archive[key]
        words = text.split()
        acc = []
        for idx in range(0, len(words), 10):
            acc.append(" ".join(words[idx : idx + 10]))
            placeholder.markdown(" ".join(acc) + " ▌")
            time.sleep(0.03)
        placeholder.markdown(text)
        stats = {"n_tokens": len(words), "n_words": len(words), "sec": 0.0, "tok_per_sec": 0.0}
        return text, stats, "Arsip evaluasi nyata (Colab T4)"

    placeholder.warning(
        f"Checkpoint untuk `{tag}` belum tersedia di mesin lokal dan tidak ada sampel arsip untuk prompt #{selected_idx + 1}."
    )
    return "", {"n_tokens": 0, "n_words": 0, "sec": 0.0, "tok_per_sec": 0.0}, "Tidak tersedia lokal"


def main():
    prompts = load_prompts()
    archive = load_archived_outputs()
    env = inference.environment_status()

    if "seed_prompt" not in st.session_state:
        st.session_state["seed_prompt"] = prompts[0]["prompt"]
    if "selected_idx" not in st.session_state:
        st.session_state["selected_idx"] = 0

    st.title("📖 BookSum Paragraph Continuation (Text Generation)")
    st.caption(
        "Kelompok 2A INT · Task: Paragraph Continuation · "
        "Primary model: **U1 (GPT-2 small + LoRA rank 8)**"
    )
    if not env["live_ready"]:
        st.info(
            "T4 evaluation archive aktif (checkpoint `models/` dan PyTorch belum terpasang di mesin ini). "
            "Seed prompt BookSum test set tetap dapat diputar menggunakan output nyata dari evaluasi Colab T4."
        )

    with st.sidebar:
        st.header("Konfigurasi Generation & Decoding")

        labels = [
            f"{i + 1}. {p.get('book_id', 'Unit')} ({p.get('source', '-')})"
            for i, p in enumerate(prompts)
        ]

        def _sync_prompt_text():
            idx = st.session_state["selected_idx"]
            raw = prompts[idx]["prompt"]
            st.session_state["seed_prompt"] = (
                trim_to_sentence_end(raw) if st.session_state.get("trim_sentence") else raw
            )

        def _on_pick_prompt():
            st.session_state["selected_idx"] = labels.index(st.session_state["prompt_choice"])
            _sync_prompt_text()

        st.selectbox(
            "Seed prompt (BookSum test set)",
            labels,
            index=st.session_state["selected_idx"],
            key="prompt_choice",
            on_change=_on_pick_prompt,
        )
        st.checkbox(
            "Potong seed prompt di akhir kalimat utuh",
            value=False,
            key="trim_sentence",
            on_change=_sync_prompt_text,
            help="Merapikan batas context window 256 token supaya awal paragraf lanjutan lebih natural.",
        )

        variant_label = st.selectbox("Fine-tuned Model Utama", list(VARIANT_ADAPTERS.keys()), index=0)
        u_tag, u_adapter = VARIANT_ADAPTERS[variant_label]

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.5,
            value=1.0,
            step=0.05,
            help="0.0 = greedy decoding. Nilai lebih tinggi menghasilkan sampling kata yang lebih variatif.",
        )
        top_p = st.slider(
            "Top-p (Nucleus Sampling)",
            min_value=0.50,
            max_value=1.00,
            value=0.92,
            step=0.02,
            help="Membatasi sampling kandidat token pada kumulatif probabilitas tertinggi.",
        )
        max_new = st.slider(
            "Max New Tokens",
            min_value=50,
            max_value=500,
            value=300,
            step=25,
        )
        rep_penalty = st.slider(
            "Repetition Penalty",
            min_value=1.00,
            max_value=1.35,
            value=1.10,
            step=0.05,
        )

        use_seed = st.checkbox("Kunci random seed", value=True)
        seed_val = (
            st.number_input("Random seed", min_value=0, max_value=99999, value=42, step=1)
            if use_seed
            else None
        )

        st.divider()
        compare_on = st.toggle("Bandingkan dengan Baseline", value=False)
        baseline_choice = None
        if compare_on:
            baseline_choice = st.selectbox(
                "Pilih model baseline",
                [
                    "B4 — GPT-2 Small Zero-Shot",
                    "B2 — LSTM (Word-Level)",
                    "B3 — GRU (Word-Level)",
                    "B1 — Trigram (Word-Level)",
                ],
            )

    prompt_text = st.text_area(
        "Seed Prompt (Input Paragraf Bahasa Inggris)",
        key="seed_prompt",
        height=180,
        placeholder="Tempel atau tulis paragraf pembuka berbahasa Inggris untuk dilanjutkan oleh model...",
    )
    st.caption(f"Word count: {len(prompt_text.split())} words · {len(prompt_text)} chars")

    cur_prompt_obj = prompts[st.session_state["selected_idx"]]
    ref_text = cur_prompt_obj.get("reference", "")
    if ref_text:
        with st.expander("📖 Lihat Ground Truth Reference (256 Token Kelanjutan Asli)"):
            st.write(ref_text)

    run_btn = st.button("✨ Generate Paragraf Lanjutan", type="primary", use_container_width=True)

    params = {
        "temperature": temperature,
        "top_p": top_p,
        "max_new": max_new,
        "rep_penalty": rep_penalty,
        "seed": int(seed_val) if seed_val is not None else None,
    }

    if run_btn:
        if not prompt_text.strip():
            st.warning("Masukkan potongan awal bab terlebih dahulu.")
            return

        sel_idx = st.session_state["selected_idx"]
        u_live = env["live_models"].get(u_tag, False)

        def _u_gen():
            model_u, tok_u = get_gpt2_model(u_adapter)
            return stream_gpt2(
                model_u, tok_u, prompt_text, max_new, temperature, top_p, rep_penalty, params["seed"]
            )

        if not compare_on:
            st.subheader(f"Hasil Kelanjutan Cerita — {u_tag}")
            box = st.container(border=True)
            out_placeholder = box.empty()
            final_text, stats, src_mode = run_single_model(
                u_tag, u_live, _u_gen, archive, sel_idx, prompt_text, ref_text, out_placeholder
            )
            diag = analyse_output(final_text, prompt_text, ref_text) if final_text else None
            render_config_card(
                f"{u_tag} ({u_adapter})",
                stats,
                params,
                diag=diag,
                extra_note=f"Sumber: {src_mode} · Repetition penalty: `{rep_penalty}`",
            )
        else:
            col_main, col_base = st.columns(2)
            with col_main:
                st.subheader(f"Model Utama — {u_tag}")
                box_u1 = st.container(border=True)
                ph_u1 = box_u1.empty()
                u1_text, u1_stats, u_src = run_single_model(
                    u_tag, u_live, _u_gen, archive, sel_idx, prompt_text, ref_text, ph_u1
                )
                u_diag = analyse_output(u1_text, prompt_text, ref_text) if u1_text else None
                render_config_card(u_tag, u1_stats, params, diag=u_diag, extra_note=f"Sumber: {u_src}")

            with col_base:
                st.subheader(f"Pembanding — {baseline_choice}")
                box_b = st.container(border=True)
                ph_b = box_b.empty()
                if baseline_choice.startswith("B4"):
                    b_tag, short_lbl = "B4_gpt2_zero_shot", "B4 Zero-Shot"
                    b_live = env["live_models"].get("B4", False)

                    def _b4_gen():
                        model_b4, tok_b4 = get_gpt2_model("")
                        return stream_gpt2(
                            model_b4, tok_b4, prompt_text, max_new, temperature, top_p, rep_penalty, params["seed"]
                        )
                elif baseline_choice.startswith("B1"):
                    b_tag, short_lbl = "B1_trigram", "B1 Trigram"
                    b_live = env["live_models"].get("B1", False)

                    def _b1_gen():
                        return inference.generate_trigram_stream(
                            prompt_text, n_words=max_new, temperature=temperature, seed=params["seed"]
                        )

                    _b4_gen = _b1_gen
                else:
                    kind = "lstm" if baseline_choice.startswith("B2") else "gru"
                    b_tag = "B2_lstm" if kind == "lstm" else "B3_gru"
                    short_lbl = "B2 LSTM" if kind == "lstm" else "B3 GRU"
                    b_live = env["live_models"].get("B2" if kind == "lstm" else "B3", False)

                    def _rnn_gen():
                        return stream_rnn(kind, prompt_text, max_new, temperature, params["seed"])

                    _b4_gen = _rnn_gen

                b_text, b_stats, b_src = run_single_model(
                    b_tag, b_live, _b4_gen, archive, sel_idx, prompt_text, ref_text, ph_b
                )
                b_diag = analyse_output(b_text, prompt_text, ref_text) if b_text else None
                oov_note = (
                    f" · `<OOV>` disembunyikan: {b_stats.get('n_oov', 0)} token."
                    if "n_oov" in b_stats
                    else ""
                )
                render_config_card(
                    short_lbl,
                    b_stats,
                    params,
                    diag=b_diag,
                    extra_note=f"Sumber: {b_src}{oov_note}",
                )

    comp_df = load_comparison_table()
    if comp_df is not None:
        with st.expander("📊 Ringkasan Metrik Perbandingan Model (results/comparison.csv)"):
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
            st.caption(
                "Catatan: Perplexity word-level (B1–B3, vocab 15k) dan BPE (B4 & U1, vocab 50k) tidak "
                "dibandingkan langsung. Gunakan kolom `next_word_acc` (protokol 40 kata) untuk pembanding yang setara."
            )


if __name__ == "__main__":
    main()
