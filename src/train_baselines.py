"""B1 trigram, B2 LSTM, B3 GRU — baseline word-level untuk Chapter Continuation.

Pemakaian:
  python src/train_baselines.py --model trigram --tier T2
  python src/train_baselines.py --model lstm --tier T2 --epochs 3
  python src/train_baselines.py --model gru  --tier T2 --epochs 3
"""
import argparse, collections, json, math, os, random, time
import numpy as np
from common import (DATA, MODELS, RESULTS, distinct_n, load_npz, log_metric, log_run,
                    save_json, self_bleu, set_seed, tokenize_words)

VOCAB_PATH = os.path.join(DATA, "corpus", "vocab.json")


def dev_of(torch):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
BOS = ("<BOS>", "<BOS2>")


def load_vocab():
    v = json.load(open(VOCAB_PATH, encoding="utf-8"))
    return v, {i: w for w, i in v.items()}


def tier_texts(tier):
    p = os.path.join(DATA, "corpus", "tier_%s.txt" % tier)
    return [l.strip() for l in open(p, encoding="utf-8") if l.strip()]


def map_seq(words, vocab):
    return [vocab.get(w.lower(), vocab["<OOV>"]) for w in words]


# ---------------------------------------------------------------- B1 trigram
def trigram(args, vocab, inv):
    t0 = time.time()
    c1 = collections.Counter()
    c2 = collections.Counter()
    c3 = collections.Counter()
    ctx1 = collections.Counter()
    ctx2 = collections.Counter()
    n1 = 0
    for text in tier_texts(args.tier):
        seq = [BOS[1], BOS[0]] + tokenize_words(text)[: args.max_words]
        for i in range(2, len(seq)):
            a, b, w = seq[i - 2], seq[i - 1], seq[i]
            c1[w] += 1
            c2[(b, w)] += 1
            c3[(a, b, w)] += 1
            ctx1[b] += 1
            ctx2[(a, b)] += 1
            n1 += 1
    uni_tot = max(n1, 1)
    top_uni = [w for w, _ in c1.most_common(300)]
    by_ctx1 = collections.defaultdict(set)
    by_ctx2 = collections.defaultdict(set)
    for (b, w) in c2:
        by_ctx1[b].add(w)
    for (a, b, w) in c3:
        by_ctx2[(a, b)].add(w)
    lam = (0.15, 0.35, 0.5)

    def dist(a, b):
        out = np.zeros(len(vocab), dtype="float64")
        cand = by_ctx2.get((a, b), set()) | by_ctx1.get(b, set()) | set(top_uni)
        for w in cand:
            if not isinstance(w, str):
                continue
            wid = vocab.get(w, vocab["<OOV>"])
            p3 = c3[(a, b, w)] / ctx2[(a, b)] if ctx2[(a, b)] else 0.0
            p2 = c2[(b, w)] / ctx1[b] if ctx1[b] else 0.0
            p1 = c1[w] / uni_tot
            out[wid] += lam[0] * p1 + lam[1] * p2 + lam[2] * p3
        s = out.sum()
        return out / s if s > 0 else None

    ev = load_npz("eval_test_word.npz")
    ctx, tgt = ev["ctx"], ev["tgt"]
    n = min(len(tgt), args.eval_n)
    logs, hits = [], 0
    for i in range(n):
        words = [inv.get(int(x), "<OOV>") for x in ctx[i] if int(x) > 1]
        b = words[-1] if words else BOS[0]
        a = words[-2] if len(words) > 1 else BOS[1]
        p = dist(a, b)
        if p is None:
            p = np.full(len(vocab), 1.0 / len(vocab))
        t = int(tgt[i])
        logs.append(math.log(max(p[t], 1e-12)))
        hits += int(np.argmax(p) == t)
    ce = -sum(logs) / n
    res = dict(test_loss=ce, perplexity=math.exp(min(ce, 20)), nw_acc=hits / n)
    samples = generate_trigram(args, vocab, inv, dist)
    res.update(samples["meta"])
    log_metric(model="B1_trigram", tokenization="word-level", test_loss=round(ce, 4),
               perplexity=round(res["perplexity"], 3), next_word_acc=round(res["nw_acc"], 4),
               distinct1=samples["meta"]["distinct1"], distinct2=samples["meta"]["distinct2"],
               self_bleu=samples["meta"]["self_bleu"], train_sec=round(time.time() - t0, 1),
               infer_sec_300tok=round(samples["meta"]["infer_sec_300"], 1),
               note="baseline statistik; tidak sebanding langsung dengan PPL BPE")
    log_run(run_id="B1", model="trigram", tier=args.tier, seed=args.seed, ctx=2, epochs=0,
            batch=0, lr=0, test_loss=round(ce, 4), perplexity=round(res["perplexity"], 3),
            nw_acc=round(res["nw_acc"], 4), train_sec=round(time.time() - t0, 1),
            infer_sec_300=round(samples["meta"]["infer_sec_300"], 1), status="ok",
            note="interpolated trigram lambda 0.15/0.35/0.5")
    save_json(samples, os.path.join(RESULTS, "samples_B1_trigram.json"))
    print("B1 trigram:", {k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()})


def prompts_words(limit=5):
    path = os.path.join(DATA, "prompts.json")
    if os.path.exists(path):
        pr = json.load(open(path, encoding="utf-8"))
        return [p["prompt"] for p in pr[:limit]]
    return [l.split() and " ".join(l.split()[:80]) for l in tier_texts("T1")[:limit]]


def generate_trigram(args, vocab, inv, dist):
    rng = random.Random(args.seed)
    out, times = [], []
    for text in prompts_words(args.samples):
        words = tokenize_words(text)[-200:]
        base = list(words)
        t0 = time.time()
        for _ in range(args.sample_words):
            a = words[-2] if len(words) > 1 else BOS[1]
            b = words[-1] if words else BOS[0]
            p = dist(a, b)
            if p is None:
                p = np.full(len(vocab), 1.0 / len(vocab))
            p = p ** (1.0 / max(args.temperature, 1e-3))
            p = p / p.sum()
            wid = rng.choices(range(len(p)), weights=list(p))[0]
            w = inv.get(wid, "<OOV>")
            words.append(w)
        times.append(time.time() - t0)
        out.append(" ".join(words[len(base):]))
    toks = [tokenize_words(s) for s in out]
    return {"samples": out,
            "meta": {"distinct1": distinct_n(toks, 1), "distinct2": distinct_n(toks, 2),
                     "self_bleu": self_bleu(toks), "infer_sec_300": sum(times) / len(times) * (300.0 / args.sample_words)}}


# ---------------------------------------------------------------- B2/B3 RNN
def run_rnn(kind, args, vocab, inv):
    import torch
    import torch.nn as nn
    set_seed(args.seed)
    tr = load_npz("%s_word.npz" % args.tier)
    va = load_npz("eval_val_word.npz")
    te = load_npz("eval_test_word.npz")
    V = len(vocab)

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(V, args.emb, padding_idx=0)
            cell = nn.LSTM if kind == "lstm" else nn.GRU
            self.rnn = cell(args.emb, args.hidden, num_layers=args.layers,
                            batch_first=True, dropout=0.1 if args.layers > 1 else 0.0)
            self.drop = nn.Dropout(0.1)
            self.out = nn.Linear(args.hidden, V)

        def forward(self, x):
            h, _ = self.rnn(self.emb(x))
            return self.out(self.drop(h))          # (N, L, V) semua posisi

    dev = dev_of(torch)
    def to_xy(arr_ctx, arr_tgt):
        x = np.asarray(arr_ctx, dtype="int64")
        y = np.concatenate([x[:, 1:], np.asarray(arr_tgt, dtype="int64")[:, None]], axis=1)
        m = np.where(x == 0, -100, y)              # posisi padding tidak ikut loss
        return torch.tensor(x, dtype=torch.long, device=dev), torch.tensor(m, dtype=torch.long, device=dev)
    X, Y = to_xy(tr["ctx"], tr["tgt"])
    Xv, Yv = to_xy(va["ctx"][:3000], va["tgt"][:3000])
    n = len(X)
    L, Vv = X.shape[1], len(vocab)
    # logits per batch = bs * L * V; di CPU dibatasi supaya tidak thrash memori
    bs = args.batch if dev.type == "cuda" else min(args.batch, max(8, 26_000_000 // (L * Vv)))
    ev_bs = max(8, 26_000_000 // (L * Vv))
    print("   batch efektif:", bs, "| eval chunk:", ev_bs)
    Xt = torch.tensor(te["ctx"][:args.eval_n], dtype=torch.long, device=dev)
    yt = torch.tensor(te["tgt"][:args.eval_n], dtype=torch.long, device=dev)

    model = LM().to(dev)
    print("   device:", dev, "| sampel train:", n, "| posisiawasi per epoch:", int((Y != -100).sum()))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossf = nn.CrossEntropyLoss()
    best = (1e9, None)
    t0 = time.time()
    for ep in range(args.epochs):
        perm = torch.randperm(n, device=dev)
        model.train()
        tot = 0.0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            opt.zero_grad()
            out = model(X[idx])
            loss = lossf(out.reshape(-1, V), Y[idx].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss) * len(idx)
        model.eval()
        with torch.no_grad():
            lv, lvb = [], []
            for s0 in range(0, len(Xv), ev_bs):
                o = model(Xv[s0:s0 + ev_bs])
                lv.append(float(lossf(o.reshape(-1, V), Yv[s0:s0 + ev_bs].reshape(-1))) * len(Xv[s0:s0 + ev_bs]))
                lvb.append(len(Xv[s0:s0 + ev_bs]))
            vl = sum(lv) / sum(lvb)
        print("  epoch %d train_loss %.4f val_loss %.4f (%.0fs)" % (ep + 1, tot / n, vl, time.time() - t0), flush=True)
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in model.state_dict().items()})
        if ep >= 1 and vl > best[0] * 1.02:
            break
    train_sec = time.time() - t0
    if best[1]:
        model.load_state_dict(best[1])
    model.eval().to(dev)
    with torch.no_grad():
        logits = []
        for s0 in range(0, len(Xt), ev_bs):
            logits.append(model(Xt[s0:s0 + ev_bs]))
        lg = torch.cat(logits)[:, -1, :]            # posisi terakhir = tebak kata berikutnya
        tl = float(lossf(lg, yt))
        acc = float((lg.argmax(1) == yt).float().mean())
    gen = generate_rnn(model, vocab, inv, args)
    log_metric(model="B2_LSTM" if kind == "lstm" else "B3_GRU", tokenization="word-level",
               test_loss=round(tl, 4), perplexity=round(math.exp(min(tl, 20)), 3),
               next_word_acc=round(acc, 4), distinct1=gen["meta"]["distinct1"],
               distinct2=gen["meta"]["distinct2"], self_bleu=gen["meta"]["self_bleu"],
               train_sec=round(train_sec, 1), infer_sec_300tok=round(gen["meta"]["infer_sec_300"], 1),
               note="emb %d hidden %d layers %d; vocab %d; tier %s" % (args.emb, args.hidden, args.layers, V, args.tier))
    log_run(run_id="B2" if kind == "lstm" else "B3", model=kind, tier=args.tier, seed=args.seed,
            ctx=int(tr["ctx"].shape[1]), epochs=args.epochs, batch=args.batch, lr=args.lr,
            val_loss=round(best[0], 4), test_loss=round(tl, 4), perplexity=round(math.exp(min(tl, 20)), 3),
            nw_acc=round(acc, 4), train_sec=round(train_sec, 1),
            infer_sec_300=round(gen["meta"]["infer_sec_300"], 1), status="ok", note="")
    os.makedirs(MODELS, exist_ok=True)
    torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()},
                "cfg": {"kind": kind, "V": V, "emb": args.emb,
                "hidden": args.hidden, "layers": args.layers, "ctx": int(tr["ctx"].shape[1])}},
               os.path.join(MODELS, "%s_word.pt" % kind))
    save_json(gen, os.path.join(RESULTS, "samples_B2_%s.json" % kind if kind == "lstm" else "samples_B3_%s.json" % kind))
    print("%s: test_loss %.4f ppl %.2f nw_acc %.4f train %.0fs" % (kind, tl, math.exp(min(tl, 20)), acc, train_sec))


def generate_rnn(model, vocab, inv, args):
    import torch
    dev = dev_of(torch)
    model.eval().to(dev)
    outs, times = [], []
    with torch.no_grad():
        for text in prompts_words(args.samples):
            words = tokenize_words(text)[-args.ctx_gen:]
            base = list(words)
            t0 = time.time()
            for _ in range(args.sample_words):
                ids = [vocab.get(w.lower(), vocab["<OOV>"]) for w in words]
                ids = ([0] * (args.ctx_gen - len(ids)) + ids)[-args.ctx_gen:]
                x = torch.tensor([ids], dtype=torch.long, device=dev)
                p = torch.softmax(model(x)[0, -1].float() / max(args.temperature, 1e-3), dim=-1)
                wid = int(torch.multinomial(p, 1).item())
                words.append(inv.get(wid, "<OOV>"))
            times.append(time.time() - t0)
            outs.append(" ".join(words[len(base):]))
    toks = [tokenize_words(s) for s in outs]
    return {"samples": outs,
            "meta": {"distinct1": distinct_n(toks, 1), "distinct2": distinct_n(toks, 2),
                     "self_bleu": self_bleu(toks),
                     "infer_sec_300": sum(times) / len(times) * (300.0 / args.sample_words)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["trigram", "lstm", "gru"])
    ap.add_argument("--tier", default="T2", choices=list(["T1", "T2", "T3"]))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--emb", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-n", dest="eval_n", type=int, default=4000)
    ap.add_argument("--max-words", dest="max_words", type=int, default=20000)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--sample-words", dest="sample_words", type=int, default=100)
    ap.add_argument("--ctx-gen", dest="ctx_gen", type=int, default=60)
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()
    vocab, inv = load_vocab()
    if args.model == "trigram":
        trigram(args, vocab, inv)
    else:
        run_rnn(args.model, args, vocab, inv)


if __name__ == "__main__":
    main()
