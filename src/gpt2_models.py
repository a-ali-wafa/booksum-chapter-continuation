"""B4 GPT-2 zero-shot dan U1 GPT-2 + LoRA (model utama), termasuk generasi & metrik.

Subcommand:
  python src/gpt2_models.py zero-shot                      # ukur B4 di test set
  python src/gpt2_models.py train --tier T3 --epochs 1     # latih U1 (LoRA)
  python src/gpt2_models.py generate --adapter models/u1_lora --tag U1
  python src/gpt2_models.py nextword --adapter models/u1_lora --tag U1

Didesain jalan di Colab (GPU T4, fp16) maupun laptop CPU (lebih lambat, kecilkan --nw-n / --samples).
"""
import argparse, json, math, os, time
import numpy as np
import torch
from common import DATA, MODELS, RESULTS, distinct_n, log_metric, log_run, save_json, self_bleu, set_seed

BASE = "gpt2"
PROMPTS = os.path.join(DATA, "prompts.json")
TEST_TXT = os.path.join(DATA, "corpus", "test.txt")


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_pair(dtype_ok=True):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = device()
    kwargs = {}
    if dev.type == "cuda" and dtype_ok:
        for key in ("dtype", "torch_dtype"):
            try:
                m = AutoModelForCausalLM.from_pretrained(BASE, **{key: torch.float16}).to(dev)
                return m, tok, dev
            except TypeError:
                continue
    m = AutoModelForCausalLM.from_pretrained(BASE).to(dev)
    return m, tok, dev


def wrap_lora(model, adapter, dev):
    from peft import PeftModel
    return PeftModel.from_pretrained(model, adapter).to(dev)


def windows(name):
    d = np.load(os.path.join(DATA, "windows", name))
    return d["input_ids"]


@torch.no_grad()
def ppl(model, tok, ids, batch=4):
    dev = next(model.parameters()).device
    tot, n = 0.0, 0
    model.eval()
    for s in range(0, len(ids), batch):
        x = torch.tensor(ids[s:s + batch], dtype=torch.long, device=dev)
        out = model(input_ids=x, labels=x)
        tot += float(out.loss) * len(x)
        n += len(x)
    loss = tot / max(n, 1)
    return loss, math.exp(min(loss, 25))


def next_word_acc(model, tok, n=200, ctx_words=40):
    """Pembanding yang sepadan antar tokenisasi: tebak kata ke-41 dari 40 kata awal."""
    dev = next(model.parameters()).device
    if not os.path.exists(TEST_TXT):
        return None
    lines = [l.strip() for l in open(TEST_TXT, encoding="utf-8") if l.strip()][:n]
    model.eval()
    hits = 0
    used = 0
    for line in lines:
        w = line.split()
        if len(w) < ctx_words + 2:
            continue
        target = w[ctx_words].lower().strip(".,;:\"'!?").lower()
        if len(target) < 2:
            continue
        ids = tok(" ".join(w[:ctx_words]), return_tensors="pt").input_ids.to(dev)
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=6, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        txt = tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True)
        cand = [t for t in txt.replace("\n", " ").split(" ") if t.strip()]
        if not cand:
            continue
        got = cand[0].lower().strip(".,;:\"'!?-")
        hits += int(got.startswith(target[:max(3, len(target))]) or target.startswith(got[:3]))
        used += 1
    return hits / used if used else None


def generation(model, tok, args, tag):
    dev = next(model.parameters()).device
    set_seed(args.seed)          # tanpa ini, flag --seed tidak berpengaruh pada generasi
    pr = json.load(open(PROMPTS, encoding="utf-8"))[: args.samples] if os.path.exists(PROMPTS) else []
    if not pr:
        pr = [{"prompt": l.strip().split(" ")[:120] and " ".join(l.split()[:120])}
              for l in open(TEST_TXT, encoding="utf-8") if l.strip()][: args.samples]
    outs, secs = [], []
    model.eval()
    for p in pr:
        ids = tok(p["prompt"], return_tensors="pt").input_ids.to(dev)
        kw = dict(max_new_tokens=args.max_new, do_sample=args.temperature > 0,
                  pad_token_id=tok.eos_token_id)
        if args.temperature > 0:
            kw.update(temperature=args.temperature, top_p=args.top_p,
                      repetition_penalty=args.rep_penalty)
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(ids, **kw)
        secs.append(time.time() - t0)
        outs.append(tok.decode(gen[0][ids.shape[1]:], skip_special_tokens=True))
    toks = [o.split() for o in outs]
    meta = {"distinct1": distinct_n(toks, 1), "distinct2": distinct_n(toks, 2),
            "self_bleu": self_bleu(toks),
            "infer_sec_300tok": round(sum(secs) / len(secs) * (300.0 / args.max_new), 1)}
    save_json({"samples": outs, "meta": meta, "cfg": vars(args)},
              os.path.join(RESULTS, "samples_%s.json" % tag))
    return meta


def cmd_zero_shot(args):
    model, tok, dev = load_pair()
    ids = windows("eval_test_gpt2.npz")[: args.eval_n]
    loss, pplv = ppl(model, tok, ids, batch=args.batch)
    nw = next_word_acc(model, tok, n=args.nw_n) if args.nw_n else None
    log_metric(model="B4_gpt2_zero_shot", tokenization="BPE-GPT2", test_loss=round(loss, 4),
               perplexity=round(pplv, 3), next_word_acc=round(nw, 4) if nw is not None else "",
               infer_sec_300tok="", train_sec=0,
               note="tanpa fine-tune; PPL tidak sebanding langsung dengan word-level")
    log_run(run_id="B4", model="gpt2-small-zero-shot", tier="test", seed=args.seed, ctx=384,
            epochs=0, batch=args.batch, lr=0, test_loss=round(loss, 4), perplexity=round(pplv, 3),
            nw_acc=round(nw, 4) if nw is not None else "", status="ok", note="penanda batas untuk U1")
    print("B4 zero-shot: loss %.4f ppl %.2f nw_acc %s" % (loss, pplv, nw))


def cmd_nextword(args):
    model, tok, dev = load_pair()
    if args.adapter:
        path = args.adapter if os.path.isabs(args.adapter) else os.path.join(ROOT_DIR, args.adapter)
        model = wrap_lora(model, path, dev)
    n = args.nw_n or 200
    nw = next_word_acc(model, tok, n=n)
    if nw is not None:
        log_metric(model="%s_40kata" % args.tag, tokenization="BPE-GPT2",
                   next_word_acc=round(nw, 4),
                   note="protokol 40 kata pada %d prompt; adapter %s" % (n, args.adapter or "tanpa"))
    print("next-word acc tingkat kata (%d prompt):" % n, nw)


def cmd_train(args):
    from peft import LoraConfig, TaskType, get_peft_model
    set_seed(args.seed)
    model, tok, dev = load_pair()
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=args.rank, lora_alpha=args.rank * 2,
                     lora_dropout=0.05, target_modules=["c_attn", "mlp.c_fc", "mlp.c_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    ids = windows(args.win or ("%s_gpt2.npz" % args.tier))
    if args.max_steps_windows:
        ids = ids[: args.max_steps_windows]
    val = windows("eval_val_gpt2.npz")[: args.eval_n]
    ds = torch.utils.data.TensorDataset(torch.tensor(ids, dtype=torch.long))
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    scaler = torch.amp.GradScaler("cuda") if dev.type == "cuda" and args.fp16 else None
    best = (1e9, None)
    t0, step, micro = time.time(), 0, 0
    for ep in range(args.epochs):
        model.train()
        running = 0.0
        opt.zero_grad()
        for bi, (xb,) in enumerate(dl):
            x = xb.to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=(dev.type == "cuda" and args.fp16)):
                out = model(input_ids=x, labels=x)
                loss = out.loss / args.accum
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            running += float(out.loss.detach())
            micro += 1
            if micro % 20 == 0:
                el = time.time() - t0
                rate = micro / max(el, 1e-6)
                eta = (len(dl) * args.epochs - micro) / max(rate, 1e-6)
                print("   micro %d/%d loss %.4f | %.2f batch/s | perkiraan sisa %.0f menit"
                      % (micro, len(dl) * args.epochs, running / min(20 * args.accum, 1e9),
                         rate, eta / 60), flush=True)
            if args.max_micro and micro >= args.max_micro:
                break
            if (bi + 1) % args.accum == 0:
                if scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad], 1.0)
                    opt.step()
                opt.zero_grad()
                step += 1
                if step % 50 == 0:
                    print("  epoch %d step %d loss %.4f (%.0fs)" %
                          (ep + 1, step, running / (50 * args.accum), time.time() - t0), flush=True)
                    running = 0.0
        vl, _ = ppl(model, tok, val, batch=args.batch)
        print("epoch %d val_loss %.4f" % (ep + 1, vl), flush=True)
        if vl < best[0]:
            best = (vl, step)
            out_dir = os.path.join(MODELS, args.out)
            os.makedirs(out_dir, exist_ok=True)
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            save_json({"tier": args.tier, "epochs": ep + 1, "val_loss": vl, "rank": args.rank,
                       "lr": args.lr, "batch": args.batch, "accum": args.accum,
                       "ctx": int(ids.shape[1]), "device": str(dev)},
                      os.path.join(out_dir, "train_config.json"))
    tl, tp = ppl(model, tok, windows("eval_test_gpt2.npz")[: args.eval_n], batch=args.batch)
    nw = next_word_acc(model, tok, n=args.nw_n) if args.nw_n else None
    sec = round(time.time() - t0, 1)
    log_run(run_id="U1", model="gpt2-small+lora", tier=args.tier, seed=args.seed,
            ctx=int(ids.shape[1]), epochs=args.epochs, batch=args.batch * args.accum, lr=args.lr,
            val_loss=round(best[0], 4), test_loss=round(tl, 4), perplexity=round(tp, 3),
            nw_acc=round(nw, 4) if nw is not None else "", train_sec=sec, status="ok",
            note="rank %d, accum %d, best epoch step %s" % (args.rank, args.accum, best[1]))
    print("U1: val %.4f test %.4f ppl %.2f nw %s (%.0fs)" % (best[0], tl, tp, nw, sec))
    return model, tok, dev


def cmd_generate(args):
    model, tok, dev = load_pair()
    if args.adapter:
        path = args.adapter if os.path.isabs(args.adapter) else os.path.join(ROOT_DIR, args.adapter)
        model = wrap_lora(model, path, dev)
    meta = generation(model, tok, args, args.tag)
    loss = pplv = nw = None
    if args.eval_n and args.eval_n > 0:
        ids = windows("eval_test_gpt2.npz")[: args.eval_n]
        loss, pplv = ppl(model, tok, ids, batch=args.batch)
    if args.nw_n and args.nw_n > 0:
        nw = next_word_acc(model, tok, n=args.nw_n)
    log_metric(model=args.tag, tokenization="BPE-GPT2",
               test_loss=round(loss, 4) if loss is not None else "",
               perplexity=round(pplv, 3) if pplv is not None else "",
               next_word_acc=round(nw, 4) if nw is not None else "",
               distinct1=meta["distinct1"], distinct2=meta["distinct2"], self_bleu=meta["self_bleu"],
               infer_sec_300tok=meta["infer_sec_300tok"],
               note="adapter %s; T=%s top-p=%s seed=%s" % (args.adapter, args.temperature,
                                                          args.top_p, args.seed))
    print(args.tag, "ppl", None if pplv is None else round(pplv, 2), "| nw", nw, "| meta", meta)


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["zero-shot", "train", "generate", "nextword"])
    ap.add_argument("--tier", default="T3")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--eval-n", dest="eval_n", type=int, default=400)
    ap.add_argument("--nw-n", dest="nw_n", type=int, default=150)
    ap.add_argument("--max-steps-windows", dest="max_steps_windows", type=int, default=0)
    ap.add_argument("--max-micro", dest="max_micro", type=int, default=0,
                    help="hentikan latihan setelah sejumlah micro-batch (untuk CPU)")
    ap.add_argument("--out", default="u1_lora")
    ap.add_argument("--win", default="", help="nama berkas npz jendela latihan, menimpa --tier")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--tag", default="U1")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--max-new", dest="max_new", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", dest="top_p", type=float, default=0.92)
    ap.add_argument("--rep-penalty", dest="rep_penalty", type=float, default=1.1)
    args = ap.parse_args()
    os.chdir(ROOT_DIR)
    {"zero-shot": cmd_zero_shot, "train": cmd_train, "generate": cmd_generate,
     "nextword": cmd_nextword}[args.cmd](args)


if __name__ == "__main__":
    main()
