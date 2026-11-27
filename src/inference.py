"""Kontrak pemuatan checkpoint untuk UI: satu fungsi, satu folder adapter.

Format yang disepakati (dihasilkan `python src/gpt2_models.py train`):
  models/<nama>/adapter_config.json      konfigurasi LoRA (rank, alpha, target modules)
  models/<nama>/adapter_model.safetensors bobot LoRA saja (±4 MB)
  models/<nama>/train_config.json        tier, epoch terbaik, val loss, ctx, perangkat
  models/<nama>/tokenizer*               salinan tokenizer GPT-2 (ikut disimpan)

Model dasar tidak pernah disalin: selalu `gpt2` dari Hugging Face, lalu LoRA ditempel di atasnya.
Itu sebabnya `load_model("models/u1_lora")` hanya butuh ±5 detik setelah bobot dasar termuat.

Pemakaian di UI:
    from inference import load_model, generate
    model, tok = load_model("models/u1_lora")
    teks = generate(model, tok, prompt, max_new=300, temperature=1.0, top_p=0.92)

Uji cepat dari terminal:
    python src/inference.py --selftest --adapter models/u1_lora_cpu --max-new 40
"""
import argparse
import collections
import importlib.util
import json
import math
import os
import random
import re
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "gpt2"

ADAPTER_PATHS = {
    "U1": os.path.join("models", "u1_lora"),
    "U1_c512": os.path.join("models", "u1_lora_c512"),
    "U1_r16": os.path.join("models", "u1_lora_r16"),
}

_TRIGRAM_CACHE = {}
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\u2019\-]*|[0-9]+|[^\sA-Za-z0-9]")


def _has_pkg(name):
    return importlib.util.find_spec(name) is not None


def environment_status():
    """Laporkan kesiapan pustaka serta keberadaan checkpoint di disk tanpa mewajibkan torch."""
    has_torch = _has_pkg("torch")
    has_tf = _has_pkg("transformers")
    has_peft = _has_pkg("peft")
    dev_name = "cpu"
    cuda_ok = False
    if has_torch:
        try:
            import torch
            cuda_ok = bool(torch.cuda.is_available())
            dev_name = torch.cuda.get_device_name(0) if cuda_ok else "cpu"
        except Exception:
            dev_name = "cpu"

    adapters = {
        tag: os.path.exists(os.path.join(ROOT, rel, "adapter_config.json"))
        for tag, rel in ADAPTER_PATHS.items()
    }
    lstm_ok = os.path.exists(os.path.join(ROOT, "models", "lstm_word.pt"))
    gru_ok = os.path.exists(os.path.join(ROOT, "models", "gru_word.pt"))
    vocab_ok = os.path.exists(os.path.join(ROOT, "data", "corpus", "vocab.json"))
    t2_ok = os.path.exists(os.path.join(ROOT, "data", "corpus", "tier_T2.txt"))

    live_models = {
        "U1": has_torch and has_tf and has_peft and adapters["U1"],
        "U1_c512": has_torch and has_tf and has_peft and adapters["U1_c512"],
        "U1_r16": has_torch and has_tf and has_peft and adapters["U1_r16"],
        "B4": has_torch and has_tf,
        "B2": has_torch and lstm_ok and vocab_ok,
        "B3": has_torch and gru_ok and vocab_ok,
        "B1": vocab_ok and t2_ok,
    }
    return {
        "packages": {"torch": has_torch, "transformers": has_tf, "peft": has_peft},
        "cuda": cuda_ok,
        "device": dev_name,
        "checkpoints": {
            "adapters": adapters,
            "lstm_word": lstm_ok,
            "gru_word": gru_ok,
            "vocab": vocab_ok,
            "tier_T2": t2_ok,
        },
        "live_models": live_models,
        "live_ready": any(live_models.values()),
    }


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(adapter="", merge=False):
    """Kembalikan (model, tokenizer). Adapter boleh path relatif dari root proyek."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = device()
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = None
    is_fp16 = False
    if dev.type == "cuda":
        for key in ("dtype", "torch_dtype"):
            try:
                model = AutoModelForCausalLM.from_pretrained(BASE, **{key: torch.float16}).to(dev)
                is_fp16 = True
                break
            except TypeError:
                continue
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(BASE).to(dev)
    model.eval()
    if adapter:
        path = adapter if os.path.isabs(adapter) else os.path.join(ROOT, adapter)
        if not os.path.exists(os.path.join(path, "adapter_config.json")):
            raise FileNotFoundError("bukan folder adapter LoRA: %s" % path)
        from peft import PeftModel
        try:
            model = PeftModel.from_pretrained(model, path, torch_dtype=torch.float16 if is_fp16 else None)
        except TypeError:
            model = PeftModel.from_pretrained(model, path)
        model = model.to(dev)
        if merge and dev.type == "cuda":
            model = model.merge_and_unload()   # inference murni: satu bobot, tanpa cabang adapter
        model.eval()
    return model, tok


def _trim_to_context(tok, prompt, max_ctx=1024):
    """Potong prompt ke maksimum max_ctx subword dan kembalikan sebagai tensor (1, L).

    Tokenizer fast tidak menerima daftar id sebagai masukan, jadi id hasil tokenisasi
    dibungkus langsung ke tensor, bukan dimintakan tokenisasi ulang.
    """
    import torch
    ids = tok(prompt, add_special_tokens=False)["input_ids"][:max_ctx]
    return torch.tensor([ids], dtype=torch.long)


def generate(model, tok, prompt, max_new=200, temperature=1.0, top_p=0.92,
             repetition_penalty=1.1, seed=None):
    """Kelanjutan teks untuk satu prompt. temperature<=0 berarti greedy (paling deterministik)."""
    import torch
    dev = next(model.parameters()).device
    ids = _trim_to_context(tok, prompt).to(dev)
    if seed is not None:
        torch.manual_seed(seed)
    kw = dict(max_new_tokens=max_new, pad_token_id=tok.eos_token_id,
              repetition_penalty=repetition_penalty)
    if temperature and temperature > 0:
        kw.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        kw.update(do_sample=False)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(ids, **kw)
    txt = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    return {"text": txt, "n_tokens": int(out.shape[1] - ids.shape[1]),
            "sec": round(time.time() - t0, 2),
            "tok_per_sec": round((out.shape[1] - ids.shape[1]) / max(time.time() - t0, 1e-6), 1)}


def load_rnn(kind="lstm"):
    """Muat checkpoint word-level B2/B3: models/{lstm,gru}_word.pt (kunci `state` dan `cfg`).

    Kelasnya didefinisikan ulang di sini, bukan diambil dari train_baselines, supaya UI tidak
    perlu mengimpor skrip latihan (dan supaya arsitektur terkunci oleh `cfg` di dalam berkas).
    """
    import json
    import torch
    import torch.nn as nn
    from common import MODELS, DATA
    ckpt_path = os.path.join(MODELS, "%s_word.pt" % kind)
    try:
        ck = torch.load(ckpt_path, map_location=device(), weights_only=False)
    except TypeError:
        ck = torch.load(ckpt_path, map_location=device())
    cfg = ck["cfg"]

    class WordLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(cfg["V"], cfg["emb"], padding_idx=0)
            cell = nn.LSTM if cfg["kind"] == "lstm" else nn.GRU
            self.rnn = cell(cfg["emb"], cfg["hidden"], num_layers=cfg["layers"], batch_first=True)
            self.out = nn.Linear(cfg["hidden"], cfg["V"])

        def forward(self, x):
            h, _ = self.rnn(self.emb(x))
            return self.out(h)

    model = WordLM().to(device())
    model.load_state_dict(ck["state"])
    model.eval()
    vocab = json.load(open(os.path.join(DATA, "corpus", "vocab.json"), encoding="utf-8"))
    inv = {i: w for w, i in vocab.items()}
    return model, cfg, vocab, inv


def generate_words(model, cfg, vocab, inv, prompt, n_words=100, temperature=1.0, seed=None,
                   drop_oov=True):
    """Kelanjutan teks untuk B2/B3 (word-level). Konteks dipotong ke cfg['ctx'] kata terakhir.

    drop_oov=True membuang token `<OOV>`/`<PAD>` dari teks yang ditampilkan: kata itu tanda model
    tidak tahu, bukan bagian cerita. Jumlah yang dibuang tetap tercatat di `n_oov` supaya metrik
    tidak diam-diam dibersihkan — nilai mentahnya ada di `results/samples_B*.json`.
    """
    import random
    import torch
    import torch.nn.functional as F
    from common import tokenize_words
    dev = device()
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)
    words = [w.lower() for w in tokenize_words(prompt)][-cfg["ctx"]:]
    out = []
    with torch.no_grad():
        for _ in range(n_words):
            ids = [vocab.get(w, vocab["<OOV>"]) for w in words]
            ids = ([0] * (cfg["ctx"] - len(ids)) + ids)[-cfg["ctx"]:]
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            p = model(x)[0, -1].float()
            p = F.softmax(p / max(temperature, 1e-3), dim=-1)
            nid = int(torch.multinomial(p, 1).item()) if temperature > 0 else int(p.argmax().item())
            w = inv.get(nid, "<OOV>")
            words.append(w)
            out.append(w)
    return {"text": " ".join(w for w in out if not drop_oov or w not in ("<OOV>", "<PAD>")),
            "n_oov": sum(1 for w in out if w in ("<OOV>", "<PAD>")) if drop_oov else 0,
            "words": out}


def _load_trigram_model(tier="T2", max_words=20000):
    key = (tier, max_words)
    if key in _TRIGRAM_CACHE:
        return _TRIGRAM_CACHE[key]
    vocab_path = os.path.join(ROOT, "data", "corpus", "vocab.json")
    tier_path = os.path.join(ROOT, "data", "corpus", "tier_%s.txt" % tier)
    if not (os.path.exists(vocab_path) and os.path.exists(tier_path)):
        raise FileNotFoundError("Berkas korpus trigram (vocab.json / tier_%s.txt) belum tersedia." % tier)
    with open(vocab_path, encoding="utf-8") as f:
        vocab = json.load(f)
    inv = {i: w for w, i in vocab.items()}
    c1 = collections.Counter()
    c2 = collections.Counter()
    c3 = collections.Counter()
    ctx1 = collections.Counter()
    ctx2 = collections.Counter()
    n1 = 0
    bos0, bos1 = "<BOS>", "<BOS2>"
    with open(tier_path, encoding="utf-8") as f:
        for line in f:
            t = line.strip()
            if not t:
                continue
            seq = [bos1, bos0] + _WORD_RE.findall(t)[:max_words]
            for i in range(2, len(seq)):
                a, b, w = seq[i - 2], seq[i - 1], seq[i]
                c1[w] += 1
                c2[(b, w)] += 1
                c3[(a, b, w)] += 1
                ctx1[b] += 1
                ctx2[(a, b)] += 1
                n1 += 1
    top_uni = [w for w, _ in c1.most_common(300)]
    by_ctx1 = collections.defaultdict(set)
    by_ctx2 = collections.defaultdict(set)
    for b, w in c2:
        by_ctx1[b].add(w)
    for a, b, w in c3:
        by_ctx2[(a, b)].add(w)
    bundle = (vocab, inv, c1, c2, c3, ctx1, ctx2, max(n1, 1), top_uni, by_ctx1, by_ctx2)
    _TRIGRAM_CACHE[key] = bundle
    return bundle


def generate_trigram_stream(prompt, n_words=150, temperature=1.0, seed=42, tier="T2"):
    """Stream kelanjutan kata untuk baseline B1 (interpolated trigram) tanpa dependensi numpy."""
    vocab, inv, c1, c2, c3, ctx1, ctx2, uni_tot, top_uni, by_ctx1, by_ctx2 = _load_trigram_model(tier=tier)
    rng = random.Random(int(seed) if seed is not None else None)
    words = _WORD_RE.findall(prompt)[-200:]
    out = []
    lam = (0.15, 0.35, 0.50)
    t0 = time.time()
    temp = max(float(temperature), 1e-3)
    for i in range(int(n_words)):
        a = words[-2] if len(words) > 1 else "<BOS2>"
        b = words[-1] if words else "<BOS>"
        cand = by_ctx2.get((a, b), set()) | by_ctx1.get(b, set()) | set(top_uni)
        weights = {}
        for w in cand:
            if not isinstance(w, str):
                continue
            wid = vocab.get(w, vocab["<OOV>"])
            p3 = c3[(a, b, w)] / ctx2[(a, b)] if ctx2[(a, b)] else 0.0
            p2 = c2[(b, w)] / ctx1[b] if ctx1[b] else 0.0
            p1 = c1[w] / uni_tot
            prob = lam[0] * p1 + lam[1] * p2 + lam[2] * p3
            if prob > 0:
                weights[wid] = weights.get(wid, 0.0) + prob
        if not weights:
            wid = rng.randrange(len(vocab))
        elif float(temperature) <= 0:
            wid = max(weights.items(), key=lambda kv: kv[1])[0]
        else:
            wids = list(weights.keys())
            probs = [math.pow(weights[k], 1.0 / temp) for k in wids]
            wid = rng.choices(wids, weights=probs, k=1)[0]
        tok_w = inv.get(wid, "<OOV>")
        words.append(tok_w)
        out.append(tok_w)
        if (i + 1) % 8 == 0 or i == int(n_words) - 1:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-new", dest="max_new", type=int, default=60)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", dest="top_p", type=float, default=0.92)
    ap.add_argument("--rnn", default="", help="lstm atau gru: uji jalur muat word-level tanpa GPT-2")
    args = ap.parse_args()
    os.chdir(ROOT)
    if not args.selftest:
        ap.print_help()
        return
    prompt = args.prompt
    if not prompt:
        import json
        pr = os.path.join(ROOT, "data", "prompts.json")
        prompt = " ".join(open(os.path.join(ROOT, "data", "corpus", "test.txt"),
                               encoding="utf-8").readline().split()[:60])
        if os.path.exists(pr):
            prompt = json.load(open(pr, encoding="utf-8"))[0]["prompt"][:1200]
    if args.rnn:
        model, cfg, vocab, inv = load_rnn(args.rnn)
        r = generate_words(model, cfg, vocab, inv, prompt, n_words=args.max_new, seed=42)
        print("jalur word-level %s OK | ctx %d kata, vocab %d, token <OOV> dibuang %d"
              % (args.rnn, cfg["ctx"], cfg["V"], r["n_oov"]))
        print("kelanjutan:", r["text"][:400])
        return
    model, tok = load_model(args.adapter)
    print("device:", device(), "| adapter:", args.adapter or "tanpa (model dasar)")
    r = generate(model, tok, prompt, max_new=args.max_new, temperature=args.temperature,
                 top_p=args.top_p, seed=42)
    print("token dihasilkan: %d dalam %.2f s (%.1f tok/s)" % (r["n_tokens"], r["sec"], r["tok_per_sec"]))
    print("kelanjutan:", r["text"][:400].replace("\n", " "))


if __name__ == "__main__":
    main()
