"""Antarmuka Web Streamlit untuk Chapter Continuation (Kelompok 2A).

Menampilkan halaman tunggal tanpa login/database yang secara default langsung
memuat model utama U1 (GPT-2 small + LoRA rank 8), mendukung generasi teks
mengalir token demi token, kartu konfigurasi di bawah hasil, serta sakelar
opsional untuk membandingkan output dengan model baseline (B4/B2/B3).

Jalankan:
    streamlit run app/ui.py
"""
import json
import os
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


st.set_page_config(
    page_title="BookSum Chapter Continuation — Kelompok 2A",
    page_icon="📖",
    layout="wide",
)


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
        }
    ]


@st.cache_data(show_spinner=False)
def load_comparison_table():
    path = os.path.join(ROOT, "results", "comparison.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_resource(show_spinner="Memuat model utama U1 (GPT-2 + LoRA)...")
def get_u1_model():
    return inference.load_model("models/u1_lora")


@st.cache_resource(show_spinner="Memuat model pembanding B4 (GPT-2 Zero-Shot)...")
def get_b4_model():
    return inference.load_model("")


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


def render_config_card(model_label, stats, params, extra_note=""):
    """Tampilkan kartu ringkasan konfigurasi dan statistik di bawah hasil generasi."""
    seed_lbl = str(params["seed"]) if params["seed"] is not None else "Acak"
    with st.container(border=True):
        st.markdown(f"**Kartu Konfigurasi — {model_label}**")
        st.markdown(
            f"- **Panjang hasil:** `{stats.get('n_tokens', 0)}` token (`{stats.get('n_words', 0)}` kata)\n"
            f"- **Waktu & kecepatan:** `{stats.get('sec', 0)} s` (`{stats.get('tok_per_sec', 0)} tok/s`)\n"
            f"- **Parameter:** `T={params['temperature']}`, `top-p={params['top_p']}`, "
            f"`max={params['max_new']}`, `seed={seed_lbl}`"
        )
        if extra_note:
            st.caption(extra_note)


def main():
    prompts = load_prompts()
    if "seed_prompt" not in st.session_state:
        st.session_state["seed_prompt"] = prompts[0]["prompt"]
    if "selected_idx" not in st.session_state:
        st.session_state["selected_idx"] = 0

    st.title("📖 Lanjutan Bab Novel Otomatis (BookSum)")
    st.caption(
        "Kelompok 2A INT · Tugas: Chapter Continuation · "
        "Model utama default: **U1 (GPT-2 small + LoRA rank 8)**"
    )

    with st.sidebar:
        st.header("Pengaturan Generasi")

        labels = [
            f"{i + 1}. {p.get('book_id', 'Bab')} ({p.get('source', '-')})"
            for i, p in enumerate(prompts)
        ]

        def _on_pick_prompt():
            idx = labels.index(st.session_state["prompt_choice"])
            st.session_state["selected_idx"] = idx
            st.session_state["seed_prompt"] = prompts[idx]["prompt"]

        st.selectbox(
            "Contoh awal bab (BookSum test set)",
            labels,
            index=st.session_state["selected_idx"],
            key="prompt_choice",
            on_change=_on_pick_prompt,
        )

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.5,
            value=1.0,
            step=0.05,
            help="0.0 = greedy (deterministik). Nilai lebih tinggi membuat variasi kata lebih bebas.",
        )
        top_p = st.slider(
            "Top-p (Nucleus Sampling)",
            min_value=0.50,
            max_value=1.00,
            value=0.92,
            step=0.02,
            help="Membatasi pilihan kata pada kumulatif probabilitas tertinggi.",
        )
        max_new = st.slider(
            "Panjang keluaran (token/kata)",
            min_value=50,
            max_value=500,
            value=300,
            step=25,
        )
        rep_penalty = st.slider(
            "Repetition penalty",
            min_value=1.00,
            max_value=1.35,
            value=1.10,
            step=0.05,
        )

        use_seed = st.checkbox("Kunci random seed", value=True)
        seed_val = st.number_input("Nilai seed", min_value=0, max_value=99999, value=42, step=1) if use_seed else None

        st.divider()
        compare_on = st.toggle("Bandingkan dengan Baseline", value=False)
        baseline_choice = None
        if compare_on:
            baseline_choice = st.selectbox(
                "Pilih model pembanding",
                [
                    "B4 — GPT-2 Small Zero-Shot",
                    "B2 — LSTM (Word-Level)",
                    "B3 — GRU (Word-Level)",
                ],
            )

    prompt_text = st.text_area(
        "Potongan Awal Bab (Seed Prompt)",
        key="seed_prompt",
        height=180,
        placeholder="Tempel atau tulis potongan awal bab novel berbahasa Inggris di sini...",
    )
    st.caption(f"Panjang input saat ini: {len(prompt_text.split())} kata · {len(prompt_text)} karakter")

    run_btn = st.button("✨ Lanjutkan Cerita", type="primary", use_container_width=True)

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

        if not compare_on:
            st.subheader("Hasil Kelanjutan Cerita — Model Utama (U1)")
            box = st.container(border=True)
            out_placeholder = box.empty()
            model_u1, tok_u1 = get_u1_model()
            final_text, stats = "", {}
            for txt, st_info in stream_gpt2(
                model_u1, tok_u1, prompt_text, max_new, temperature, top_p, rep_penalty, params["seed"]
            ):
                final_text = txt
                stats = st_info
                out_placeholder.markdown(final_text + " ▌")
            out_placeholder.markdown(final_text or "_Tidak ada teks yang dihasilkan._")
            render_config_card(
                "U1 (GPT-2 + LoRA)",
                stats,
                params,
                extra_note=f"Adapter: `models/u1_lora` · Device: `{inference.device()}` · Repetition penalty: `{rep_penalty}`",
            )
        else:
            col_main, col_base = st.columns(2)
            with col_main:
                st.subheader("Model Utama — U1 (GPT-2 + LoRA)")
                box_u1 = st.container(border=True)
                ph_u1 = box_u1.empty()
                model_u1, tok_u1 = get_u1_model()
                u1_text, u1_stats = "", {}
                for txt, st_info in stream_gpt2(
                    model_u1, tok_u1, prompt_text, max_new, temperature, top_p, rep_penalty, params["seed"]
                ):
                    u1_text = txt
                    u1_stats = st_info
                    ph_u1.markdown(u1_text + " ▌")
                ph_u1.markdown(u1_text or "_Tidak ada teks yang dihasilkan._")
                render_config_card("U1 (LoRA r=8)", u1_stats, params)

            with col_base:
                st.subheader(f"Pembanding — {baseline_choice}")
                box_b = st.container(border=True)
                ph_b = box_b.empty()
                b_text, b_stats = "", {}
                extra = ""
                if baseline_choice.startswith("B4"):
                    model_b4, tok_b4 = get_b4_model()
                    for txt, st_info in stream_gpt2(
                        model_b4, tok_b4, prompt_text, max_new, temperature, top_p, rep_penalty, params["seed"]
                    ):
                        b_text = txt
                        b_stats = st_info
                        ph_b.markdown(b_text + " ▌")
                    ph_b.markdown(b_text or "_Tidak ada teks yang dihasilkan._")
                    short_lbl = "B4 Zero-Shot"
                else:
                    kind = "lstm" if baseline_choice.startswith("B2") else "gru"
                    for txt, st_info in stream_rnn(kind, prompt_text, max_new, temperature, params["seed"]):
                        b_text = txt
                        b_stats = st_info
                        ph_b.markdown(b_text + " ▌")
                    ph_b.markdown(b_text or "_Tidak ada teks yang dihasilkan._")
                    short_lbl = f"B2 LSTM" if kind == "lstm" else "B3 GRU"
                    extra = f"Token `<OOV>`/`<PAD>` disembunyikan dari tampilan: {b_stats.get('n_oov', 0)} token."
                render_config_card(short_lbl, b_stats, params, extra_note=extra)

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
