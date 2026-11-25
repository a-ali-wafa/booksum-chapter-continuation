"""Ukur next-word accuracy dengan protokol yang SAMA untuk semua model.

Protokol (mengikuti src/gpt2_models.next_word_acc):
  - ambil 40 kata pertama sebuah bab uji sebagai konteks
  - minta model menebak kata berikutnya (1 langkah, greedy)
  - bandingkan dengan kata ke-41 memakai normalisasi yang sama
Ini membuat angka B1/B2/B3 bisa disandingkan dengan B4 dan U1, karena metrik argmax jendela yang lama
tidak mengukur hal yang sama dengan "kata pertama dari hasil generate".

Pemakaian: python src/measure_nw.py [--n 300]
"""
import argparse, collections, json, os, time
import numpy as np
from common import DATA, MODELS, RESULTS, log_metric, tokenize_words

CTX_WORDS = 40
PUNCT = ".,;:\"'!?-–— ()[]{}*“”‘’"


def norm(t):
    return t.lower().strip(PUNCT).lower()


def match(got, target):
    return bool(got) and (got.startswith(target) or target.startswith(got[:3]))


def test_prompts(n):
    path = os.path.join(DATA, "corpus", "test.txt")
    out = []
    for line in open(path, encoding="utf-8"):
        w = line.strip().split()
        if len(w) < CTX_WORDS + 2:
            continue
        target = norm(w[CTX_WORDS])
        if len(target) < 2:
            continue
        out.append((w[:CTX_WORDS], target))
        if len(out) >= n:
            break
    return out


def measure_trigram(prompts, tier="T2"):
    """Argmax P(w | kata terakhir) dari tabel bigram, protokol sama dengan B4."""
    vocab = json.load(open(os.path.join(DATA, "corpus", "vocab.json"), encoding="utf-8"))
    inv = {i: w for w, i in vocab.items()}
    big = collections.defaultdict(collections.Counter)
    uni = collections.Counter()
    for line in open(os.path.join(DATA, "corpus", "tier_%s.txt" % tier), encoding="utf-8"):
        ws = [vocab.get(x.lower(), vocab["<OOV>"]) for x in tokenize_words(line)][:20000]
        uni.update(ws)
        for i in range(1, len(ws)):
            big[ws[i - 1]][ws[i]] += 1
    best_uni = uni.most_common(1)[0][0]
    hits = used = 0
    for words, target in prompts:
        ids = [vocab.get(w.lower(), vocab["<OOV>"]) for w in tokenize_words(" ".join(words))]
        if len(ids) < 2:
            continue
        b = ids[-1]
        row = big.get(b)
        pred = row.most_common(1)[0][0] if row else best_uni
        hits += int(match(norm(inv.get(pred, "<OOV>")), target))
        used += 1
    return hits / max(used, 1), used


def measure_rnn(kind, prompts):
    import torch
    path = os.path.join(MODELS, "%s_word.pt" % kind)
    if not os.path.exists(path):
        return None, 0
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfgd = ck["cfg"]
    vocab = json.load(open(os.path.join(DATA, "corpus", "vocab.json"), encoding="utf-8"))
    inv = {i: w for w, i in vocab.items()}
    emb, hid, lay = cfgd["emb"], cfgd["hidden"], cfgd["layers"]
    cell = torch.nn.LSTM if kind == "lstm" else torch.nn.GRU

    class LM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(cfgd["V"], emb, padding_idx=0)
            self.rnn = cell(emb, hid, num_layers=lay, batch_first=True)
            self.drop = torch.nn.Dropout(0.1)
            self.out = torch.nn.Linear(hid, cfgd["V"])

        def forward(self, x):
            h, _ = self.rnn(self.emb(x))
            return self.out(self.drop(h))

    m = LM()
    m.load_state_dict(ck["state"])
    m.eval()
    L = cfgd["ctx"]
    X = []
    for words, _ in prompts:
        ids = [vocab.get(w.lower(), vocab["<OOV>"]) for w in tokenize_words(" ".join(words))]
        ids = ([0] * (L - len(ids)) + ids)[-L:]
        X.append(ids)
    hits, used = 0, 0
    with torch.no_grad():
        for i, (words, target) in enumerate(prompts):
            x = torch.tensor([X[i]], dtype=torch.long)
            wid = int(m(x)[0, -1].argmax().item())
            hits += match(norm(inv.get(wid, "<OOV>")), target)
            used += 1
    return hits / max(used, 1), used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()
    prompts = test_prompts(args.n)
    print("prompt uji (40 kata pertama bab):", len(prompts))
    t0 = time.time()
    acc, used = measure_trigram(prompts)
    print("B1 trigram  : nw_acc(protol 40-kata) = %.4f pada %d prompt" % (acc, used))
    log_metric(model="B1_trigram_40kata", tokenization="word-level", next_word_acc=round(acc, 4),
               note="protokol 40 kata, sama dengan B4 (%d prompt)" % used)
    for kind, tag in (("lstm", "B2_LSTM_40kata"), ("gru", "B3_GRU_40kata")):
        acc, used = measure_rnn(kind, prompts)
        if acc is None:
            print("%s: checkpoint belum ada" % kind)
            continue
        print("%s    : nw_acc(protol 40-kata) = %.4f pada %d prompt" % (kind.upper(), acc, used))
        log_metric(model=tag, tokenization="word-level", next_word_acc=round(acc, 4),
                   note="protokol sama dengan B4 (%d prompt)" % used)
    print("total waktu %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
