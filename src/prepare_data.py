"""Bangun korpus + jendela pelatihan/evaluasi dari BookSum untuk tugas Chapter Continuation.

Bagian "Data" dari RENCANA_KERJA_TA_NLP.md (Bagian 5):
  - cleaning: buang bab < 150 kata, normalisasi spasi, tandai epigraf agar tidak jadi titik potong
  - split per book_id (tidak ada buku yang muncul di dua split)
  - jendela transformer: 256 token konteks + 128 token target (stride 128)
  - jendela word-level: 60 kata konteks -> 1 kata target (stride 15), vocab 15.000 + <OOV>
  - tier T1 (60 baris), T2 (400 baris stratified per source), T3 (1200 baris)

Pemakaian:
  python src/prepare_data.py --splits train,validation,test
  python src/prepare_data.py --only-prepare        # tanpa tokenizer GPT-2 (lebih ringan)
"""
import argparse, collections, json, os, random, re, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
D_CORPUS = os.path.join(ROOT, "data", "corpus")
D_WIN = os.path.join(ROOT, "data", "windows")
for d in (CACHE, D_CORPUS, D_WIN):
    os.makedirs(d, exist_ok=True)

MIN_WORDS = 150
MAX_WINDOWS_PER_ROW = 200
CTX_TOKENS, TGT_TOKENS, STRIDE_TOKENS = 256, 128, 128
CTX_WORDS, STRIDE_WORDS = 60, 15
VOCAB_SIZE = 15000
SEED = 42
TIERS = {"T1": 60, "T2": 400, "T3": 1200}

WS = re.compile(r"[ \t]+")
NL = re.compile(r"\n{3,}")
QUOTE_LINE = re.compile(r'^[\"\'\u201c\u2018_\*]')


def clean_chapter(text):
    """Kembalikan (teks_bersih, batas_karakter_epigraf)."""
    if not isinstance(text, str):
        return "", 0
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = WS.sub(" ", t)
    t = NL.sub("\n\n", t).strip()
    # Epigraf: blok kutipan/baris pendek sebelum paragraf cerita pertama.
    lines = t.split("\n")
    offset = 0
    for ln in lines[:8]:
        s = ln.strip()
        if not s:
            continue
        if QUOTE_LINE.match(s) or len(s.split()) <= 12:
            offset += len(ln) + 1
        else:
            break
    return t, min(offset, 600)


def book_split(rows):
    """Beri label split per book_id: buku tidak pernah lintas split."""
    by_book = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_book[r["book_id"]].append(i)
    books = sorted(by_book)
    rng = random.Random(SEED)
    rng.shuffle(books)
    n_test = max(1, int(0.12 * len(books)))
    n_val = max(1, int(0.08 * len(books)))
    assign = {}
    for b in books[:n_test]:
        assign[b] = "test"
    for b in books[n_test:n_test + n_val]:
        assign[b] = "val"
    for b in books[n_test + n_val:]:
        assign[b] = "train"
    out = {"train": [], "val": [], "test": []}
    for b, idxs in by_book.items():
        out[assign[b]].extend(idxs)
    return out, assign, by_book


def load_rows():
    from datasets import load_dataset
    ds = load_dataset("kmfoda/booksum", cache_dir=CACHE)
    rows = []
    for split in ds:
        for r in ds[split]:
            txt, epi = clean_chapter(r.get("chapter") or "")
            n = len(txt.split())
            if n < MIN_WORDS:
                continue
            rows.append({
                "book_id": str(r.get("book_id")),
                "source": str(r.get("source")),
                "chapter_length": n,
                "is_aggregate": bool(r.get("is_aggregate")),
                "epigraph_chars": epi,
                "text": txt,
            })
    return rows


def stratified_pick(rows, n, rng):
    """Ambil n baris dengan proporsi per `source` mendekati aslinya."""
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["source"]].append(i)
    total = sum(len(v) for v in groups.values())
    picked = []
    for src, idxs in sorted(groups.items()):
        k = max(1, round(n * len(idxs) / total)) if len(idxs) else 0
        k = min(k, len(idxs))
        picked.extend(rng.sample(idxs, k))
    rng.shuffle(picked)
    return picked[:n]


def build_word_windows(rows, idxs, vocab, oov_id):
    ctxs, tgts, meta = [], [], []
    for ri in idxs:
        r = rows[ri]
        words = r["text"].split()
        start_min = max(CTX_WORDS, len(r["text"][:r["epigraph_chars"]].split()) + 2)
        made = 0
        for i in range(start_min, len(words) - 1, STRIDE_WORDS):
            if made >= MAX_WINDOWS_PER_ROW:
                break
            win = words[max(0, i - CTX_WORDS):i]
            if len(win) < 10:
                continue
            ctx = [vocab.get(w.lower(), oov_id) for w in win]
            ctx += [0] * (CTX_WORDS - len(ctx))
            ctxs.append(ctx[-CTX_WORDS:])
            tgts.append(vocab.get(words[i].lower(), oov_id))
            meta.append(ri)
            made += 1
    return (np.asarray(ctxs, dtype="int32"), np.asarray(tgts, dtype="int32"),
            np.asarray(meta, dtype="int32"))


def build_lm_windows(rows, idxs, tok, ctx=CTX_TOKENS, tgt=TGT_TOKENS, stride=STRIDE_TOKENS):
    seqs, lens, meta = [], [], []
    win = ctx + tgt
    for ri in idxs:
        r = rows[ri]
        ids = tok(r["text"], add_special_tokens=False)["input_ids"]
        start_tok = len(tok(r["text"][:r["epigraph_chars"]], add_special_tokens=False)["input_ids"])
        made = 0
        i = max(win, start_tok)
        while i + stride <= len(ids) and made < MAX_WINDOWS_PER_ROW:
            seg = ids[i - ctx:i + tgt] if i >= ctx else ids[:win]
            if len(seg) == win:
                seqs.append(seg)
                lens.append(len(ids))
                meta.append(ri)
                made += 1
            i += stride
    if not seqs:
        return None, None, None
    return (np.asarray(seqs, dtype="int32"), np.asarray(lens, dtype="int32"),
            np.asarray(meta, dtype="int32"))


def main():
    global CTX_TOKENS, TGT_TOKENS, STRIDE_TOKENS
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-prepare", action="store_true", help="lewati jendela GPT-2 (tanpa unduh tokenizer)")
    ap.add_argument("--only-gpt2", action="store_true",
                    help="hanya bangun jendela transformer; korpus/vocab/stats/prompts tidak disentuh")
    ap.add_argument("--force-prompts", action="store_true",
                    help="timpa data/prompts.json (default: jangan, supaya semua model diuji pada seed yang sama)")
    ap.add_argument("--ctx", type=int, default=CTX_TOKENS)
    ap.add_argument("--tgt", type=int, default=TGT_TOKENS)
    ap.add_argument("--stride", type=int, default=STRIDE_TOKENS)
    args = ap.parse_args()
    t0 = time.time()
    rng = random.Random(SEED)
    CTX_TOKENS, TGT_TOKENS, STRIDE_TOKENS = args.ctx, args.tgt, args.stride
    suffix = "" if args.ctx == 256 else "_c%d" % args.ctx
    print("[1/6] memuat dataset ...", flush=True)
    rows = load_rows()
    n_sources = collections.Counter(r["source"] for r in rows)
    books = set(r["book_id"] for r in rows)
    print("   baris lolos cleaning: %d | buku: %d | sumber: %d" % (len(rows), len(books), len(n_sources)), flush=True)

    print("[2/6] split per book_id ...", flush=True)
    parts, assign, by_book = book_split(rows)
    overlap = set()
    seen = collections.defaultdict(set)
    for name, idxs in parts.items():
        for i in idxs:
            seen[rows[i]["book_id"]].add(name)
    overlap = [b for b, s in seen.items() if len(s) > 1]
    print("   train %d / val %d / test %d | buku lintas split: %d" %
          (len(parts["train"]), len(parts["val"]), len(parts["test"]), len(overlap)), flush=True)

    print("[3/6] menulis korpus teks ...", flush=True)
    if not args.only_gpt2:
        for name in ("train", "val", "test"):
            with open(os.path.join(D_CORPUS, name + ".txt"), "w", encoding="utf-8") as f:
                for i in parts[name]:
                    f.write(rows[i]["text"].replace("\n", " ").strip() + "\n")

    print("[4/6] vocab word-level ...", flush=True)
    counter = collections.Counter()
    for i in parts["train"]:
        counter.update(w.lower() for w in rows[i]["text"].split())
    vocab = {"<PAD>": 0, "<OOV>": 1}
    for w, _ in counter.most_common(VOCAB_SIZE - 2):
        vocab[w] = len(vocab)
    oov_id = vocab["<OOV>"]
    if not args.only_gpt2:
        json.dump(vocab, open(os.path.join(D_CORPUS, "vocab.json"), "w", encoding="utf-8"))
    print("   ukuran vocab: %d" % len(vocab), flush=True)

    print("[5/6] tier + jendela word-level ...", flush=True)
    tier_idx = {}
    w_counts = {}
    for tier, n in TIERS.items():
        pool = [i for i in parts["train"]][:]
        take = stratified_pick([rows[i] for i in pool], min(n, len(pool)), rng)
        tier_idx[tier] = [pool[j] for j in take]
        if not args.only_gpt2:
            with open(os.path.join(D_CORPUS, "tier_%s.txt" % tier), "w", encoding="utf-8") as f:
                for j in tier_idx[tier]:
                    f.write(rows[j]["text"].replace(chr(10), " ").strip() + chr(10))
            cx, tg, mt = build_word_windows(rows, tier_idx[tier], vocab, oov_id)
            w_counts[tier] = len(tg)
            np.savez_compressed(os.path.join(D_WIN, "%s_word.npz" % tier), ctx=cx, tgt=tg, row=mt)
            print("   %s: %d baris -> %d sampel word-level" % (tier, len(tier_idx[tier]), len(tg)), flush=True)
        else:
            print("   %s: %d baris (jendela word-level tidak ditulis ulang)" % (tier, len(tier_idx[tier])), flush=True)

    print("[5b/6] jendela evaluasi (val/test) ...", flush=True)
    EVAL_ROWS = 250
    eval_idx = {n: parts[n][:EVAL_ROWS] for n in ("val", "test")}
    eval_counts = {}
    for name, idxs in eval_idx.items():
        if not args.only_gpt2:
            cx, tg, mt = build_word_windows(rows, idxs, vocab, oov_id)
            eval_counts[name] = len(tg)
            np.savez_compressed(os.path.join(D_WIN, "eval_%s_word.npz" % name), ctx=cx, tgt=tg, row=mt)
            print("   %s: %d sampel word-level" % (name, len(tg)), flush=True)

    stats = None
    if not args.only_gpt2:
        stats = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_sec": round(time.time() - t0, 1),
            "rows_total_raw": 12515,
            "rows_after_clean": len(rows),
            "min_words": MIN_WORDS,
            "unique_books": len(books),
            "books_per_split": {k: len(set(rows[i]["book_id"] for i in v)) for k, v in parts.items()},
            "rows_per_split": {k: len(v) for k, v in parts.items()},
            "books_leaking_across_split": len(overlap),
            "chapter_words_mean": round(sum(r["chapter_length"] for r in rows) / len(rows), 1),
            "chapter_words_median": sorted(r["chapter_length"] for r in rows)[len(rows) // 2],
            "share_aggregate": round(sum(r["is_aggregate"] for r in rows) / len(rows), 4),
            "sources": dict(n_sources),
            "vocab_size": len(vocab),
            "oov_share_train": None,
            "tiers": {t: {"rows": len(v), "windows_word": int(w_counts[t])} for t, v in tier_idx.items()},
            "eval_windows_word": eval_counts,
            "window_cfg": {"ctx_tokens": CTX_TOKENS, "tgt_tokens": TGT_TOKENS, "stride_tokens": STRIDE_TOKENS,
                           "ctx_words": CTX_WORDS, "stride_words": STRIDE_WORDS, "max_windows_per_row": MAX_WINDOWS_PER_ROW},
        }
        oov = 0
        tot = 0
        for i in parts["test"]:
            for w in rows[i]["text"].split():
                tot += 1
                oov += w.lower() not in vocab
        stats["oov_share_test"] = round(oov / max(tot, 1), 4)

    gpt2_counts = {}
    if not args.only_prepare:
        print("[6/6] jendela GPT-2 (butuh tokenizer) ...", flush=True)
        from transformers import GPT2TokenizerFast
        tok = GPT2TokenizerFast.from_pretrained("gpt2")
        for name, idxs in eval_idx.items():
            ids, lens, meta = build_lm_windows(rows, idxs, tok, ctx=CTX_TOKENS, tgt=TGT_TOKENS, stride=STRIDE_TOKENS)
            if ids is not None:
                ids, lens, meta = ids[:2000], lens[:2000], meta[:2000]
                np.savez_compressed(os.path.join(D_WIN, "eval_%s_gpt2%s.npz" % (name, suffix)),
                                    input_ids=ids, doc_len=lens, row=meta)
                gpt2_counts["eval_" + name] = len(ids)
                print("   eval_%s: %d jendela x %d token" % (name, len(ids), ids.shape[1]), flush=True)
        for tier in TIERS:
            ids, lens, meta = build_lm_windows(rows, tier_idx[tier], tok, ctx=CTX_TOKENS, tgt=TGT_TOKENS, stride=STRIDE_TOKENS)
            if ids is None:
                print("   %s: kosong" % tier, flush=True)
                continue
            np.savez_compressed(os.path.join(D_WIN, "%s_gpt2%s.npz" % (tier, suffix)),
                                input_ids=ids, doc_len=lens, row=meta)
            gpt2_counts[tier] = len(ids)
            print("   %s: %d jendela x %d token" % (tier, len(ids), ids.shape[1]), flush=True)
        # 15 prompt evaluasi generasi dari test set (tidak pernah dipakai latihan).
        # Sekali ditulis, prompt dikunci: semua model (B1-B4, U1, U2) harus diuji pada
        # seed yang sama, kalau tidak maka perbandingan mutu generasi tidak apple-to-apple.
        p_path = os.path.join(ROOT, "data", "prompts.json")
        if os.path.exists(p_path) and not args.force_prompts:
            print("   prompts.json sudah ada (%d seed) -> dipertahankan, pakai --force-prompts untuk menimpa"
                  % len(json.load(open(p_path, encoding="utf-8"))), flush=True)
        else:
            test_idx = rng.sample(parts["test"], min(15, len(parts["test"])))
            prompts = []
            for i in test_idx:
                r = rows[i]
                ids = tok(r["text"], add_special_tokens=False)["input_ids"]
                prompts.append({"book_id": r["book_id"], "source": r["source"],
                                "prompt": tok.decode(ids[:CTX_TOKENS]),
                                "reference": tok.decode(ids[CTX_TOKENS:CTX_TOKENS + 256])})
            json.dump(prompts, open(p_path, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
            print("   prompts.json: %d seed" % len(prompts), flush=True)

    if stats is None:
        print("SELESAI (hanya jendela transformer)", json.dumps(
            {"suffix": suffix or "_c256", "gpt2_windows": gpt2_counts,
             "elapsed_sec": round(time.time() - t0, 1)}, ensure_ascii=False))
        return
    stats["windows_gpt2"] = gpt2_counts
    stats["elapsed_sec"] = round(time.time() - t0, 1)
    json.dump(stats, open(os.path.join(ROOT, "data", "stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("SELESAI", json.dumps({k: stats[k] for k in
          ("rows_after_clean", "unique_books", "rows_per_split", "books_leaking_across_split",
           "vocab_size", "oov_share_test", "elapsed_sec")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
