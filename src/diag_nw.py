"""Diagnostik next-word accuracy: memastikan angka B1/B2/B3 bukan artefak kode.

Pemakaian: python src/diag_nw.py
Mencetak: akurasi floor (selalu menebak kata paling sering), akurasi trigram pada sampel yang sama,
          dan seberapa sering prediksi LSTM/GRU jatuh ke token <OOV>.
"""
import collections, json, os
import numpy as np
from common import DATA, MODELS, load_npz, tokenize_words

vocab = json.load(open(os.path.join(DATA, "corpus", "vocab.json"), encoding="utf-8"))
inv = {i: w for w, i in vocab.items()}
ev = load_npz("eval_test_word.npz")
ctx, tgt = ev["ctx"], ev["tgt"]
n = min(4000, len(tgt))
tgt = tgt[:n]

# 1) floor: selalu menebak satu kata yang paling sering muncul di korpus latih
cnt = collections.Counter()
for line in open(os.path.join(DATA, "corpus", "tier_T2.txt"), encoding="utf-8"):
    cnt.update(tokenize_words(line))
top = vocab.get(cnt.most_common(1)[0][0].lower(), vocab["<OOV>"])
print("kata paling sering: %r -> akurasi floor = %.4f" % (cnt.most_common(1)[0][0], (tgt == top).mean()))
oov_id = vocab["<OOV>"]
print("akurasi kalau selalu menebak <OOV> = %.4f" % (tgt == oov_id).mean())
print("share target = <OOV> di data uji  = %.4f" % (tgt == oov_id).mean())

# 2) prediksi model recurrent jatuh ke token apa
import torch
for kind in ("lstm", "gru"):
    path = os.path.join(MODELS, "%s_word.pt" % kind)
    if not os.path.exists(path):
        continue
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfgd = ck["cfg"]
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
            h, _ = self.rnn(self.drop(self.emb(x)))
            return self.out(self.drop(h[:, -1, :]))

    m = LM()
    m.load_state_dict(ck["state"])
    m.eval()
    preds = []
    with torch.no_grad():
        X = torch.tensor(ctx[:n], dtype=torch.long)
        for s in range(0, n, 512):
            preds.append(m(X[s:s + 512]).argmax(1))
    preds = torch.cat(preds).numpy()
    acc = float((preds == tgt).mean())
    is_oov = float((preds == oov_id).mean())
    pc = collections.Counter(inv.get(int(p), "?") for p in preds)
    print("%s: acc %.4f | prediksi <OOV> %.1f%% | 5 prediksi tersering %s"
          % (kind, acc, 100 * is_oov, [w for w, _ in pc.most_common(5)]))
