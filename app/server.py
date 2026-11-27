"""Zero-dependency HTTP + SSE server for BookSum Lab Console (Kelompok 2A INT).

Serves the Hallmark-designed frontend (`app/web/`) and exposes:
  - GET  /api/state            Real dataset stats, 15 test prompts, comparison/sampling/
                               stability/runs CSVs, parsed rubrik.md & COMPARISON.md
                               archives, and error_analysis.md breakdown.
  - POST /api/analyse          Live pure-Python NLP metrics & 6-category error checks.
  - POST /api/generate-stream  SSE token streaming via src/inference.py when torch +
                               checkpoints exist locally, or honest playback from real
                               logged evaluation archives (Colab T4) without inventing text.

Usage:
    python app/server.py
    python app/server.py --port 8765 --open
    python app/server.py --selftest
"""
import argparse
import csv
import json
import mimetypes
import os
import re
import sys
import threading
import time
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
WEB = os.path.join(ROOT, "app", "web")
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")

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
DEFAULT_DRIFT_THRESHOLD = 0.0216

MODEL_TO_ARCHIVE_TAG = {
    "U1": "U1",
    "U1_c512": "U1_c512",
    "U1_r16": "U1_r16",
    "B1": "B1_trigram",
    "B2": "B2_lstm",
    "B3": "B3_gru",
    "B4": "B4_gpt2_zero_shot",
}

SAMPLING_TAGS = {
    (0.7, 0.90): "U1_T07_P90",
    (1.0, 0.92): "U1_T10_P92",
    (1.2, 0.95): "U1_T12_P95",
}

SEED_TAGS = {
    1: "U1_seed1",
    2: "U1_seed2",
    3: "U1_seed3",
}


def _trim_sentence_end(text):
    t = text.strip()
    matches = list(SENTENCE_END_RE.finditer(t))
    if not matches:
        return t
    last = matches[-1]
    if last.end() < len(t) * 0.45:
        return t
    return t[: last.end()].strip()


def _distinct_n(toks, n):
    if len(toks) < n:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return (len(set(grams)) / len(grams)) if grams else 0.0


def analyse_text(text, prompt, reference="", ambang_drift=DEFAULT_DRIFT_THRESHOLD):
    """Pure-Python equivalent of common.distinct_n + error_analysis.analyse."""
    toks = WORD_RE.findall(text.lower())
    ctx_toks = set(WORD_RE.findall((prompt + " " + reference).lower()))
    isi = {w for w in set(toks) if len(w) > 4}
    overlap = len(isi & ctx_toks) / max(len(isi), 1)
    grams12 = [tuple(toks[i : i + 12]) for i in range(len(toks) - 11)]
    loop12 = max((grams12.count(g) for g in set(grams12)), default=1) if grams12 else 1
    phrase_loop = loop12 >= 3
    drift = bool(toks) and overlap < ambang_drift
    nama_prompt = sorted({x for x in NAME_RE.findall(prompt) if x.lower() not in STOP_CAP})
    nama_keluar = set(NAME_RE.findall(text))
    retained = [n for n in nama_prompt if n in nama_keluar]
    tokoh_hilang = bool(nama_prompt) and not retained
    meta = bool(META_RE.search(text))
    terputus = not TERMINAL_RE.search(text.strip()) or len(text.strip()) < 40
    aneh = bool(re.search(r"<OOV>|[a-z]{18,}|\b\w+##\w*\b|\s{3,}", text))
    oov_count = len(re.findall(r"<OOV>", text))

    flags = [
        {"id": fid, "label": label, "hit": bool(hit)}
        for fid, label, hit in (
            ("loop", "Phrase loop (12-gram)", phrase_loop),
            ("drift", "Topic drift", drift),
            ("character", "Entity drop / shift", tokoh_hilang),
            ("meta", "Expository meta-text", meta),
            ("truncated", "Truncated sentence", terputus),
            ("artifacts", "Decoding / <OOV> artifact", aneh),
        )
    ]
    n_hits = sum(1 for f in flags if f["hit"])
    return {
        "words": len(text.split()),
        "alpha_words": len(toks),
        "distinct1": round(_distinct_n(toks, 1), 3),
        "distinct2": round(_distinct_n(toks, 2), 3),
        "overlap": round(overlap, 3),
        "loop12": loop12,
        "oov_count": oov_count,
        "prompt_characters": nama_prompt[:10],
        "retained_characters": retained[:10],
        "skor_buruk": n_hits,
        "flags": flags,
        "clean": n_hits == 0,
    }


def _read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", newline="") as f:
        rows = []
        for row in csv.DictReader(f):
            parsed = {}
            for k, v in row.items():
                if v is None or v == "":
                    parsed[k] = None
                else:
                    try:
                        if re.fullmatch(r"-?\d+", v):
                            parsed[k] = int(v)
                        else:
                            parsed[k] = float(v)
                    except ValueError:
                        parsed[k] = v
            rows.append(parsed)
        return rows


def _parse_rubrik():
    path = os.path.join(RESULTS, "rubrik.md")
    out = {}
    if not os.path.exists(path):
        return out
    cur_idx = None
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            m = re.match(r"^##\s+Prompt\s+(\d+)\s+", line)
            if m:
                cur_idx = int(m.group(1)) - 1
                continue
            if cur_idx is not None:
                m2 = re.match(r"^\*\*([A-Za-z0-9_]+):\*\*\s*(.+)$", line)
                if m2 and m2.group(1) != "Awalan bab":
                    out[(m2.group(1), cur_idx)] = m2.group(2).strip()
    return out


def _parse_comparison_samples():
    path = os.path.join(RESULTS, "COMPARISON.md")
    out = {}
    if not os.path.exists(path):
        return out
    cur_tag = None
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            m = re.match(r"^\*\*([A-Za-z0-9_]+)\*\*\s+[—-]", line)
            if m:
                cur_tag = m.group(1)
                continue
            if cur_tag and line.startswith("> "):
                out[cur_tag] = line[2:].strip()
                cur_tag = None
    return out


def _parse_error_analysis():
    path = os.path.join(RESULTS, "error_analysis.md")
    result = {"worst": [], "best": [], "summary": [], "sample_count": 15}
    if not os.path.exists(path):
        return result
    section = None
    cur = None
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\r\n")
            if line.startswith("## 5 Hasil Terburuk"):
                section = "worst"
                continue
            if line.startswith("## 5 Hasil Terbaik"):
                section = "best"
                continue
            if line.startswith("## Rekap kategori"):
                section = "summary"
                continue
            if section in ("worst", "best"):
                m = re.match(
                    r"^\*\*([A-Za-z0-9_]+)\s*/\s*sampel\s*(\d+)\*\*\s*[—-]\s*(\d+)\s*kata,\s*loop12=(\d+),\s*overlap=([0-9.]+),\s*kategori:\s*(.+)$",
                    line,
                )
                if m:
                    cur = {
                        "tag": m.group(1),
                        "sample_index": int(m.group(2)),
                        "words": int(m.group(3)),
                        "loop12": int(m.group(4)),
                        "overlap": float(m.group(5)),
                        "categories": [c.strip() for c in m.group(6).split(",")],
                        "excerpt": "",
                    }
                    result[section].append(cur)
                elif cur is not None and line.startswith("> "):
                    cur["excerpt"] = line[2:].strip()
                    cur = None
            elif section == "summary":
                m = re.match(r"^\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|$", line)
                if m and m.group(1) not in ("Kategori", "---"):
                    result["summary"].append({"category": m.group(1).strip(), "count": int(m.group(2))})
    return result


def build_state():
    """Assemble full real repository state for the frontend."""
    env = inference.environment_status()
    stats = {}
    stats_path = os.path.join(DATA, "stats.json")
    if os.path.exists(stats_path):
        with open(stats_path, encoding="utf-8") as f:
            stats = json.load(f)

    prompts_raw = []
    prompts_path = os.path.join(DATA, "prompts.json")
    if os.path.exists(prompts_path):
        with open(prompts_path, encoding="utf-8") as f:
            prompts_raw = json.load(f)

    prompts = []
    for idx, p in enumerate(prompts_raw):
        bid = p.get("book_id", f"Bab {idx + 1}")
        parts = bid.split(".", 1)
        book_title = parts[0].strip()
        chapter_part = parts[1].replace(".", " ").strip() if len(parts) > 1 else ""
        ptxt = p.get("prompt", "")
        rtxt = p.get("reference", "")
        chars = sorted({x for x in NAME_RE.findall(ptxt) if x.lower() not in STOP_CAP})
        prompts.append(
            {
                "index": idx,
                "book_id": bid,
                "book_title": book_title,
                "chapter_part": chapter_part,
                "source": p.get("source", "-"),
                "prompt": ptxt,
                "prompt_trimmed": _trim_sentence_end(ptxt),
                "reference": rtxt,
                "prompt_words": len(ptxt.split()),
                "reference_words": len(rtxt.split()),
                "characters": chars[:10],
                "reference_diag": analyse_text(rtxt, ptxt, rtxt),
            }
        )

    comparison = _read_csv(os.path.join(RESULTS, "comparison.csv"))
    sampling = _read_csv(os.path.join(RESULTS, "sampling.csv"))
    stability = _read_csv(os.path.join(RESULTS, "stability.csv"))
    runs = _read_csv(os.path.join(RESULTS, "runs.csv"))
    error_analysis = _parse_error_analysis()

    rubrik_map = _parse_rubrik()
    comp_map = _parse_comparison_samples()

    infer_lookup = {}
    for row in comparison + sampling + stability:
        mname = row.get("model")
        if mname and row.get("infer_sec_300tok") is not None:
            infer_lookup[mname] = row["infer_sec_300tok"]

    archived = {}
    for (tag, pidx), txt in rubrik_map.items():
        pobj = prompts[pidx] if pidx < len(prompts) else {"prompt": "", "reference": ""}
        archived.setdefault(tag, {})[str(pidx)] = {
            "text": txt,
            "diag": analyse_text(txt, pobj["prompt"], pobj["reference"]),
            "logged_infer_sec_300": infer_lookup.get(tag) or infer_lookup.get(tag.upper()),
        }
    for tag, txt in comp_map.items():
        pobj = prompts[0] if prompts else {"prompt": "", "reference": ""}
        if tag not in archived or "0" not in archived[tag]:
            archived.setdefault(tag, {})["0"] = {
                "text": txt,
                "diag": analyse_text(txt, pobj["prompt"], pobj["reference"]),
                "logged_infer_sec_300": infer_lookup.get(tag),
            }

    return {
        "env": env,
        "python_version": sys.version.split()[0],
        "stats": stats,
        "prompts": prompts,
        "comparison": comparison,
        "sampling": sampling,
        "stability": stability,
        "runs": runs,
        "error_analysis": error_analysis,
        "archived_samples": archived,
    }


STATE_CACHE = None
STATE_LOCK = threading.Lock()
GPT2_CACHE = {}
RNN_CACHE = {}


def get_state():
    global STATE_CACHE
    with STATE_LOCK:
        if STATE_CACHE is None:
            STATE_CACHE = build_state()
        return STATE_CACHE


def _get_gpt2(adapter_rel):
    if adapter_rel not in GPT2_CACHE:
        GPT2_CACHE[adapter_rel] = inference.load_model(adapter_rel)
    return GPT2_CACHE[adapter_rel]


def _get_rnn(kind):
    if kind not in RNN_CACHE:
        RNN_CACHE[kind] = inference.load_rnn(kind)
    return RNN_CACHE[kind]


def _resolve_archive_entry(state, model_code, prompt_index, temperature, top_p, seed, prompt_text):
    """Locate an exact real archived continuation matching the selected prompt and config."""
    prompts = state["prompts"]
    if prompt_index is None or not (0 <= prompt_index < len(prompts)):
        return None
    pobj = prompts[prompt_index]
    # Only replay archived output when prompt matches either raw or sentence-trimmed version
    norm_in = prompt_text.strip()
    if norm_in not in (pobj["prompt"].strip(), pobj["prompt_trimmed"].strip()):
        return None

    archived = state["archived_samples"]
    tag = MODEL_TO_ARCHIVE_TAG.get(model_code, model_code)

    # Check if U1 on prompt 0 matches a specific sampling or seed archive tag
    if model_code == "U1" and prompt_index == 0:
        t_round = round(float(temperature), 2)
        p_round = round(float(top_p), 2)
        s_tag = SAMPLING_TAGS.get((t_round, p_round))
        if s_tag and s_tag in archived and "0" in archived[s_tag]:
            return s_tag, archived[s_tag]["0"]
        if seed in SEED_TAGS and SEED_TAGS[seed] in archived and "0" in archived[SEED_TAGS[seed]]:
            st_tag = SEED_TAGS[seed]
            return st_tag, archived[st_tag]["0"]

    if tag in archived and str(prompt_index) in archived[tag]:
        return tag, archived[tag][str(prompt_index)]
    return None


def _stream_live(model_code, prompt, max_new, temperature, top_p, rep_penalty, seed):
    """Yield (text_so_far, stats_dict) from real local model weights."""
    if model_code == "B1":
        for txt, st in inference.generate_trigram_stream(
            prompt, n_words=max_new, temperature=temperature, seed=seed
        ):
            yield txt, st
        return

    if model_code in ("B2", "B3"):
        import random
        import torch
        import torch.nn.functional as F

        kind = "lstm" if model_code == "B2" else "gru"
        model, cfg, vocab, inv = _get_rnn(kind)
        dev = inference.device()
        if seed is not None:
            random.seed(int(seed))
            torch.manual_seed(int(seed))
        words = [w.lower() for w in inference._WORD_RE.findall(prompt)][-cfg["ctx"] :]
        out = []
        t0 = time.time()
        with torch.no_grad():
            for i in range(int(max_new)):
                ids = [vocab.get(w, vocab["<OOV>"]) for w in words]
                ids = ([0] * (cfg["ctx"] - len(ids)) + ids)[-cfg["ctx"] :]
                x = torch.tensor([ids], dtype=torch.long, device=dev)
                logits = model(x)[0, -1].float()
                probs = F.softmax(logits / max(float(temperature), 1e-3), dim=-1)
                nid = (
                    int(torch.multinomial(probs, 1).item())
                    if float(temperature) > 0
                    else int(probs.argmax().item())
                )
                w = inv.get(nid, "<OOV>")
                words.append(w)
                out.append(w)
                if (i + 1) % 6 == 0 or i == int(max_new) - 1:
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
        return

    # GPT-2 family (B4, U1, U1_c512, U1_r16)
    import torch
    from transformers import TextIteratorStreamer

    adapter = inference.ADAPTER_PATHS.get(model_code, "")
    model, tok = _get_gpt2(adapter)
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
    if float(temperature) > 0:
        kw.update(do_sample=True, temperature=float(temperature), top_p=float(top_p))
    else:
        kw.update(do_sample=False)
    err = []

    def _run():
        try:
            with torch.no_grad():
                model.generate(**kw)
        except Exception as exc:
            err.append(exc)

    t0 = time.time()
    th = threading.Thread(target=_run, daemon=True)
    th.start()
    acc = []
    for chunk in streamer:
        acc.append(chunk)
        txt = "".join(acc)
        yield txt, {"sec": round(time.time() - t0, 2)}
    th.join()
    if err:
        raise err[0]
    final_txt = "".join(acc)
    elapsed = max(time.time() - t0, 1e-6)
    n_tok = len(tok(final_txt, add_special_tokens=False)["input_ids"])
    yield final_txt, {
        "n_tokens": n_tok,
        "n_words": len(final_txt.split()),
        "sec": round(elapsed, 2),
        "tok_per_sec": round(n_tok / elapsed, 1),
    }


class LabHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _send_json(self, obj, status=HTTPStatus.OK):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def _send_sse(self, event_name, payload):
        chunk = f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
        self.wfile.write(chunk)
        self.wfile.flush()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/state":
            self._send_json(get_state())
            return

        rel = "index.html" if path == "/" else path.lstrip("/")
        if ".." in rel or rel.startswith("/"):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        full = os.path.normpath(os.path.join(WEB, rel))
        if not full.startswith(os.path.normpath(WEB)) or not os.path.isfile(full):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(full)
        if not ctype:
            ctype = "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype = f"{ctype}; charset=utf-8"
        with open(full, "rb") as f:
            data = f.read()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/analyse":
            try:
                body = self._read_json_body()
            except Exception:
                self._send_json({"error": "Permintaan JSON tidak valid."}, HTTPStatus.BAD_REQUEST)
                return
            diag = analyse_text(
                body.get("text", ""),
                body.get("prompt", ""),
                body.get("reference", ""),
            )
            self._send_json(diag)
            return

        if path == "/api/generate-stream":
            try:
                body = self._read_json_body()
            except Exception:
                self._send_json({"error": "Permintaan JSON tidak valid."}, HTTPStatus.BAD_REQUEST)
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            state = get_state()
            model_code = body.get("model", "U1")
            prompt = body.get("prompt", "")
            prompt_index = body.get("prompt_index")
            reference = ""
            if isinstance(prompt_index, int) and 0 <= prompt_index < len(state["prompts"]):
                reference = state["prompts"][prompt_index]["reference"]
            max_new = int(body.get("max_new", 300))
            temperature = float(body.get("temperature", 1.0))
            top_p = float(body.get("top_p", 0.92))
            rep_penalty = float(body.get("rep_penalty", 1.1))
            seed = body.get("seed", 42)
            pace_archive = bool(body.get("pace_archive", True))

            if not prompt.strip():
                self._send_sse(
                    "unavailable",
                    {
                        "reason": "empty_prompt",
                        "message": "Isi seed prompt paragraf terlebih dahulu sebelum menjalankan text generation.",
                    },
                )
                return

            live_ok = state["env"]["live_models"].get(model_code, False)
            if live_ok:
                try:
                    final_txt = ""
                    final_stats = {}
                    for txt, st in _stream_live(
                        model_code, prompt, max_new, temperature, top_p, rep_penalty, seed
                    ):
                        final_txt = txt
                        final_stats = st
                        self._send_sse("chunk", {"text": txt, "stats": st, "mode": "live"})
                    diag = analyse_text(final_txt, prompt, reference)
                    self._send_sse(
                        "done",
                        {
                            "mode": "live",
                            "model": model_code,
                            "text": final_txt,
                            "stats": final_stats,
                            "diag": diag,
                        },
                    )
                    return
                except Exception as exc:
                    self._send_sse(
                        "unavailable",
                        {
                            "reason": "runtime_error",
                            "message": f"Gagal menjalankan inferensi langsung untuk {model_code}: {exc}",
                        },
                    )
                    return

            # Honest fallback: replay exact archived evaluation output if available
            hit = _resolve_archive_entry(
                state, model_code, prompt_index, temperature, top_p, seed, prompt
            )
            if hit is not None:
                archive_tag, entry = hit
                full_text = entry["text"]
                words = full_text.split(" ")
                if pace_archive and len(words) > 12:
                    step = max(4, len(words) // 18)
                    for i in range(step, len(words), step):
                        self._send_sse(
                            "chunk",
                            {
                                "text": " ".join(words[:i]),
                                "stats": {"sec": round(i / len(words) * 1.1, 2)},
                                "mode": "archive",
                                "archive_tag": archive_tag,
                            },
                        )
                        time.sleep(0.055)
                logged_sec = entry.get("logged_infer_sec_300")
                stats = {
                    "n_tokens": len(words),
                    "n_words": entry["diag"]["words"],
                    "n_oov": entry["diag"]["oov_count"],
                    "sec": logged_sec if logged_sec is not None else 0.0,
                    "tok_per_sec": round(300.0 / logged_sec, 1) if logged_sec else 0.0,
                }
                self._send_sse(
                    "done",
                    {
                        "mode": "archive",
                        "archive_tag": archive_tag,
                        "model": model_code,
                        "text": full_text,
                        "stats": stats,
                        "diag": entry["diag"],
                    },
                )
                return

            # Neither local weights nor matching archive exists
            missing_parts = []
            pkgs = state["env"]["packages"]
            if not pkgs["torch"]:
                missing_parts.append("PyTorch")
            if model_code in ("U1", "U1_c512", "U1_r16", "B4") and not pkgs["transformers"]:
                missing_parts.append("transformers")
            if model_code in ("U1", "U1_c512", "U1_r16"):
                if not pkgs["peft"]:
                    missing_parts.append("peft")
                if not state["env"]["checkpoints"]["adapters"].get(model_code):
                    missing_parts.append(inference.ADAPTER_PATHS[model_code])
            elif model_code in ("B2", "B3"):
                ckpt_key = "lstm_word" if model_code == "B2" else "gru_word"
                if not state["env"]["checkpoints"].get(ckpt_key):
                    missing_parts.append(f"models/{ckpt_key}.pt")
            elif model_code == "B1" and not state["env"]["checkpoints"].get("tier_T2"):
                missing_parts.append("data/corpus/tier_T2.txt")

            hint = (
                "Untuk memutar evaluation archive tanpa GPU, pilih salah satu dari 15 seed prompt test set "
                "bawaan (untuk U1, B2, B3) atau Seed Prompt 1 (untuk B1, U1_c512, U1_r16) tanpa mengubah isi teksnya."
            )
            if model_code == "B4":
                hint = (
                    "Model B4 (GPT-2 Zero-Shot) hanya mencatat metrik kuantitatif di metrics.csv dan tidak "
                    "menyimpan sampel output di arsip git; pasang PyTorch + transformers untuk live inference."
                )
            self._send_sse(
                "unavailable",
                {
                    "reason": "checkpoint_missing",
                    "missing": missing_parts,
                    "message": (
                        f"Live inference untuk {model_code} membutuhkan {', '.join(missing_parts) or 'checkpoint lokal'}. "
                        + hint
                    ),
                },
            )
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def run_selftest():
    """Start an ephemeral server inside this process and verify all endpoints."""
    srv = ThreadingHTTPServer(("127.0.0.1", 0), LabHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{base}/") as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "BookSum Lab" in html

        with opener.open(f"{base}/api/state") as r:
            assert r.status == 200
            st = json.loads(r.read().decode("utf-8"))
            assert len(st["prompts"]) == 15, f"expected 15 prompts, got {len(st['prompts'])}"
            assert len(st["comparison"]) == 7, f"expected 7 models, got {len(st['comparison'])}"
            assert len(st["runs"]) == 14, f"expected 14 runs, got {len(st['runs'])}"
            assert "U1" in st["archived_samples"] and len(st["archived_samples"]["U1"]) == 15

        req_an = urllib.request.Request(
            f"{base}/api/analyse",
            data=json.dumps({"prompt": st["prompts"][0]["prompt"], "text": "Cleopatra spoke softly."}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req_an) as r:
            assert r.status == 200
            an = json.loads(r.read().decode("utf-8"))
            assert "distinct1" in an and "flags" in an

        req_sse = urllib.request.Request(
            f"{base}/api/generate-stream",
            data=json.dumps(
                {
                    "model": "U1",
                    "prompt": st["prompts"][0]["prompt"],
                    "prompt_index": 0,
                    "pace_archive": False,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req_sse) as r:
            assert r.status == 200
            sse_raw = r.read().decode("utf-8")
            assert "event: done" in sse_raw

        print(
            json.dumps(
                {
                    "selftest": "OK",
                    "prompts": len(st["prompts"]),
                    "comparison_rows": len(st["comparison"]),
                    "runs": len(st["runs"]),
                    "u1_archived": len(st["archived_samples"]["U1"]),
                    "live_ready": st["env"]["live_ready"],
                }
            )
        )
    finally:
        srv.shutdown()
        srv.server_close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="Buka browser otomatis setelah server siap")
    ap.add_argument("--selftest", action="store_true", help="Uji semua endpoint HTTP/SSE secara lokal")
    args = ap.parse_args()
    os.chdir(ROOT)

    if args.selftest:
        run_selftest()
        return

    srv = ThreadingHTTPServer((args.host, args.port), LabHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"BookSum Lab Console berjalan di {url} (Ctrl+C untuk berhenti)", flush=True)
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nServer dihentikan.", flush=True)
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
