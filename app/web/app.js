"use strict";

const RUBRIC_ASPECTS = [
  ["koherensi_dengan_prompt", "Prompt coherence"],
  ["konsistensi_tokoh_dan_alur", "Entity & plot consistency"],
  ["grammar", "Grammar & fluency"],
  ["tingkat_repetisi", "Low repetition"],
  ["kegunaan_sebagai_lanjutan", "Paragraph continuation quality"],
];

const MODEL_LABELS = {
  U1: "U1 (GPT-2 + LoRA r=8)",
  U1_c512: "U1_c512 (LoRA ctx 512)",
  U1_r16: "U1_r16 (LoRA rank 16)",
  B4: "B4 (GPT-2 zero-shot)",
  B3: "B3 (GRU language model)",
  B2: "B2 (LSTM language model)",
  B1: "B1 (Trigram language model)",
  REF: "Ground truth reference",
};

const state = {
  data: null,
  tab: "workbench",
  promptIndex: 0,
  uModel: "U1",
  compareModel: "B2",
  viewMode: "split",
  errFilter: "worst",
  sortKey: null,
  sortAsc: true,
  primaryText: "",
  compareText: "",
  rubricScores: loadRubricStorage(),
  generating: false,
};

function loadRubricStorage() {
  try {
    const raw = localStorage.getItem("booksum_rubric_v1");
    return raw ? JSON.parse(raw) : { A: {}, B: {} };
  } catch {
    return { A: {}, B: {} };
  }
}

function saveRubricStorage() {
  try {
    localStorage.setItem("booksum_rubric_v1", JSON.stringify(state.rubricScores));
  } catch {
    // ignore storage quota failures
  }
}

function el(id) {
  return document.getElementById(id);
}

function syncUrl() {
  const u = new URL(window.location.href);
  u.searchParams.set("tab", state.tab);
  u.searchParams.set("prompt", String(state.promptIndex));
  u.searchParams.set("model", state.uModel);
  u.searchParams.set("compare", state.compareModel);
  window.history.replaceState(null, "", u.toString());
}

function readUrlParams() {
  const u = new URL(window.location.href);
  const t = u.searchParams.get("tab");
  if (t && ["workbench", "comparison", "errors", "pipeline"].includes(t)) {
    state.tab = t;
  }
  const p = Number(u.searchParams.get("prompt"));
  if (!Number.isNaN(p) && p >= 0) state.promptIndex = p;
  const m = u.searchParams.get("model");
  if (m && ["U1", "U1_c512", "U1_r16"].includes(m)) state.uModel = m;
  const c = u.searchParams.get("compare");
  if (c && ["none", "B2", "B3", "B4", "B1", "REF"].includes(c)) state.compareModel = c;
}

/* Accessible Tabs + URL sync + beforematch */
function initTabs() {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function activate(tabName, moveFocus = false) {
    state.tab = tabName;
    for (const tab of tabs) {
      const active = tab.dataset.tab === tabName;
      tab.setAttribute("aria-selected", active ? "true" : "false");
      tab.tabIndex = active ? 0 : -1;
      if (active && moveFocus) tab.focus();
    }
    for (const panel of panels) {
      const active = panel.dataset.panel === tabName;
      if (active) {
        panel.removeAttribute("hidden");
      } else {
        panel.hidden = "until-found";
      }
    }
    syncUrl();
  }

  for (const tab of tabs) {
    tab.addEventListener("click", () => activate(tab.dataset.tab));
    tab.addEventListener("keydown", (e) => {
      const idx = tabs.indexOf(tab);
      let next = null;
      if (e.key === "ArrowRight") next = tabs[(idx + 1) % tabs.length];
      else if (e.key === "ArrowLeft") next = tabs[(idx - 1 + tabs.length) % tabs.length];
      else if (e.key === "Home") next = tabs[0];
      else if (e.key === "End") next = tabs[tabs.length - 1];
      if (next) {
        e.preventDefault();
        next.focus();
      } else if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        activate(tab.dataset.tab);
      }
    });
  }

  for (const panel of panels) {
    panel.addEventListener("beforematch", () => activate(panel.dataset.panel));
  }

  activate(state.tab);
}

/* Slider CSS custom property sync (modern-web-guidance slider guide) */
function syncSlider(slider, outputEl, decimals) {
  function update() {
    const val = Number(slider.value);
    slider.style.setProperty("--attr-min", slider.min || "0");
    slider.style.setProperty("--attr-max", slider.max || "100");
    slider.style.setProperty("--control-value", String(val));
    const txt = decimals > 0 ? val.toFixed(decimals) : String(val);
    outputEl.textContent = txt;
    slider.setAttribute("aria-valuetext", txt);
  }
  update();
  slider.addEventListener("input", update);
}

/* Copy button with Invoker Command + fallback + VoiceOver repeat guard */
function initCopyButton() {
  const timers = new WeakMap();
  let lastMessage = "";

  function legacyCopy(text) {
    const prev = document.activeElement;
    const field = Object.assign(document.createElement("textarea"), { value: text });
    field.setAttribute("readonly", "");
    field.style.cssText = "position:fixed;inset-block-start:0;opacity:0";
    document.body.append(field);
    field.select();
    try {
      return document.execCommand("copy");
    } finally {
      field.remove();
      if (prev && typeof prev.focus === "function") prev.focus({ preventScroll: true });
    }
  }

  function report(button, ok) {
    const tip = button.nextElementSibling;
    clearTimeout(timers.get(button));
    button.removeAttribute("data-copied");
    button.removeAttribute("data-failed");
    let message = ok ? "Tersalin" : "Gagal menyalin";
    if (message === lastMessage) message += "\u00A0";
    lastMessage = message;
    tip.textContent = "";
    void button.offsetWidth;
    button.setAttribute(ok ? "data-copied" : "data-failed", "");
    requestAnimationFrame(() => {
      tip.textContent = message;
    });
    timers.set(
      button,
      setTimeout(() => {
        button.removeAttribute("data-copied");
        button.removeAttribute("data-failed");
        tip.textContent = "";
      }, 2000)
    );
  }

  async function doCopy(button, target) {
    const text = target ? target.innerText.trim() : "";
    if (!text) {
      report(button, false);
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      report(button, true);
    } catch {
      report(button, legacyCopy(text));
    }
  }

  if ("CommandEvent" in window) {
    document.addEventListener(
      "command",
      (event) => {
        if (event.command === "--copy") {
          doCopy(event.source, event.target);
        }
      },
      true
    );
  } else {
    document.addEventListener("click", (event) => {
      const btn = event.target.closest('button[command="--copy"]');
      if (!btn) return;
      const target = document.getElementById(btn.getAttribute("commandfor"));
      doCopy(btn, target);
    });
  }
}

/* Format text safely with optional <OOV> highlight & book-view join */
function renderProseInto(container, text, options = {}) {
  const { isBookView = false, promptTail = "", highlightOov = false, streaming = false } = options;
  container.replaceChildren();

  if (isBookView && promptTail) {
    const leadSpan = document.createElement("span");
    leadSpan.className = "prose-prompt-lead";
    leadSpan.textContent = promptTail + " ";
    container.appendChild(leadSpan);
  }

  const genSpan = document.createElement("span");
  if (isBookView) genSpan.className = "prose-gen-cont";

  if (highlightOov) {
    const parts = text.split(/(<OOV>)/g);
    for (const part of parts) {
      if (part === "<OOV>") {
        const mark = document.createElement("span");
        mark.className = "oov-badge";
        mark.textContent = "<OOV>";
        genSpan.appendChild(mark);
      } else if (part) {
        genSpan.appendChild(document.createTextNode(part));
      }
    }
  } else {
    genSpan.textContent = text;
  }

  container.appendChild(genSpan);
  if (streaming) {
    const cur = document.createElement("span");
    cur.className = "stream-cursor";
    cur.setAttribute("aria-hidden", "true");
    container.appendChild(cur);
  }
}

function getPromptTail(promptText) {
  const clean = promptText.trim();
  if (clean.length <= 260) return clean;
  return "…" + clean.slice(-260).replace(/^\S*\s+/, "");
}

function renderDiagChips(container, diag) {
  container.replaceChildren();
  if (!diag || !diag.flags) return;
  const activeFlags = diag.flags.filter((f) => f.hit);
  if (!activeFlags.length) {
    const okChip = document.createElement("span");
    okChip.className = "state-chip state-chip--ok";
    okChip.textContent = "Clean (0 error flags)";
    container.appendChild(okChip);
    return;
  }
  for (const flag of activeFlags) {
    const chip = document.createElement("span");
    chip.className = "state-chip state-chip--bad";
    chip.textContent = flag.label;
    container.appendChild(chip);
  }
}

function fillTelemetry(prefix, stats, diag, isCompare) {
  el(`${prefix}-words`).textContent = diag ? String(diag.words) : "-";
  el(`${prefix}-sec`).textContent = stats && stats.sec ? `${stats.sec} s` : "-";
  el(`${prefix}-d1`).textContent = diag ? diag.distinct1.toFixed(3) : "-";
  el(`${prefix}-d2`).textContent = diag ? diag.distinct2.toFixed(3) : "-";
  el(`${prefix}-ov`).textContent = diag ? diag.overlap.toFixed(3) : "-";
  if (isCompare) {
    el("c-oov").textContent = diag ? String(diag.oov_count) : "-";
  } else {
    el("p-loop").textContent = diag ? String(diag.loop12) : "-";
  }
}

function showPaneState(which, mode, message = "") {
  const emptyEl = el(`${which}-empty`);
  const unavailEl = el(`${which}-unavailable`);
  const textEl = el(`${which}-output-text`);
  const skelEl = el(`${which}-skeleton`);

  emptyEl.hidden = mode !== "empty";
  unavailEl.hidden = mode !== "unavailable";
  textEl.hidden = mode !== "text";
  if (skelEl) skelEl.hidden = mode !== "loading";
  if (mode === "unavailable") {
    el(`${which}-unavailable-msg`).textContent = message;
  }
}

async function consumeSse(modelCode, payload, callbacks) {
  const resp = await fetch("/api/generate-stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...payload, model: modelCode }),
  });
  if (!resp.ok || !resp.body) {
    throw new Error(`HTTP ${resp.status}`);
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buf = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) !== -1) {
      const rawBlock = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      let eventName = "message";
      let dataStr = "";
      for (const line of rawBlock.split("\n")) {
        if (line.startsWith("event:")) eventName = line.slice(6).trim();
        else if (line.startsWith("data:")) dataStr += line.slice(5).trim();
      }
      if (!dataStr) continue;
      const parsed = JSON.parse(dataStr);
      if (eventName === "chunk") callbacks.onChunk(parsed);
      else if (eventName === "done") callbacks.onDone(parsed);
      else if (eventName === "unavailable") callbacks.onUnavailable(parsed);
    }
  }
}

function updatePromptUI(resetText = true) {
  const prompts = state.data.prompts;
  const p = prompts[state.promptIndex] || prompts[0];
  if (!p) return;

  const trimmed = el("trim-sentence").checked;
  if (resetText) {
    el("prompt-input").value = trimmed ? p.prompt_trimmed : p.prompt;
    el("btn-reset-prompt").hidden = true;
  }

  const curText = el("prompt-input").value;
  el("meta-book").textContent = p.book_id;
  el("meta-source").textContent = p.source;
  el("meta-words").textContent = String(curText.trim() ? curText.trim().split(/\s+/).length : 0);
  el("meta-chars").textContent = p.characters.length ? p.characters.join(", ") : "Tidak terdeteksi";

  el("ref-text").textContent = p.reference || "Tidak tersedia.";
  el("ref-words").textContent = String(p.reference_words || 0);
  el("ref-d1").textContent = p.reference_diag ? p.reference_diag.distinct1.toFixed(3) : "-";
  el("ref-d2").textContent = p.reference_diag ? p.reference_diag.distinct2.toFixed(3) : "-";
}

function setModeChip(chipEl, mode, archiveTag = "") {
  chipEl.className = "state-chip";
  if (mode === "live") {
    chipEl.classList.add("state-chip--cool");
    chipEl.textContent = "Live inference";
  } else if (mode === "archive") {
    chipEl.classList.add("state-chip--amber");
    chipEl.textContent = archiveTag ? `T4 archive (${archiveTag})` : "T4 evaluation archive";
  } else if (mode === "ref") {
    chipEl.classList.add("state-chip--ok");
    chipEl.textContent = "Ground truth corpus";
  } else if (mode === "unavailable") {
    chipEl.classList.add("state-chip--bad");
    chipEl.textContent = "Checkpoint belum tersedia";
  } else {
    chipEl.classList.add("state-chip--neutral");
    chipEl.textContent = "Ready";
  }
}

async function runGeneration(instant = false) {
  if (state.generating) return;
  const promptInput = el("prompt-input");
  const promptHelp = el("prompt-input-help");
  const promptText = promptInput.value;

  if (!promptText.trim()) {
    promptInput.setAttribute("aria-invalid", "true");
    promptInput.setAttribute("aria-describedby", "prompt-input-help");
    promptHelp.dataset.error = "true";
    promptHelp.textContent = "Masukkan seed prompt paragraf terlebih dahulu atau pilih contoh dari test set.";
    promptInput.focus();
    showPaneState("primary", "empty");
    return;
  }

  promptInput.removeAttribute("aria-invalid");
  promptHelp.dataset.error = "false";
  promptHelp.textContent = "";

  const btn = el("btn-generate");
  state.generating = true;
  btn.disabled = true;
  btn.setAttribute("aria-busy", "true");
  btn.textContent = "Running inference…";

  const payload = {
    prompt: promptText,
    prompt_index: state.promptIndex,
    temperature: Number(el("ctrl-temp").value),
    top_p: Number(el("ctrl-topp").value),
    max_new: Number(el("ctrl-maxnew").value),
    rep_penalty: Number(el("ctrl-rep").value),
    seed: el("ctrl-seed").value === "random" ? null : Number(el("ctrl-seed").value),
    pace_archive: !instant && el("pace-stream").checked && !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
  };

  el("primary-heading").textContent = `Primary model: ${MODEL_LABELS[state.uModel] || state.uModel}`;
  showPaneState("primary", "loading");
  setModeChip(el("primary-mode-chip"), "idle");

  const compareCode = state.compareModel;
  const grid = el("outputs-grid");
  const compareCol = el("compare-col");
  grid.dataset.compare = compareCode === "none" ? "off" : "on";
  compareCol.hidden = compareCode === "none";

  const promptTail = getPromptTail(promptText);
  const isBookView = state.viewMode === "book";

  const primaryTask = consumeSse(state.uModel, payload, {
    onChunk(d) {
      state.primaryText = d.text;
      showPaneState("primary", "text");
      renderProseInto(el("primary-output-text"), d.text, {
        isBookView,
        promptTail,
        highlightOov: false,
        streaming: true,
      });
      setModeChip(el("primary-mode-chip"), d.mode, d.archive_tag);
      el("p-sec").textContent = d.stats && d.stats.sec ? `${d.stats.sec} s` : "-";
    },
    onDone(d) {
      state.primaryText = d.text;
      showPaneState("primary", "text");
      renderProseInto(el("primary-output-text"), d.text, {
        isBookView,
        promptTail,
        highlightOov: false,
        streaming: false,
      });
      setModeChip(el("primary-mode-chip"), d.mode, d.archive_tag);
      fillTelemetry("p", d.stats, d.diag, false);
      renderDiagChips(el("primary-diag"), d.diag);
    },
    onUnavailable(d) {
      state.primaryText = "";
      showPaneState("primary", "unavailable", d.message);
      setModeChip(el("primary-mode-chip"), "unavailable");
      fillTelemetry("p", null, null, false);
      el("primary-diag").replaceChildren();
    },
  }).catch((err) => {
    showPaneState("primary", "unavailable", `Koneksi ke server terputus: ${err.message}`);
    setModeChip(el("primary-mode-chip"), "unavailable");
  });

  let compareTask = Promise.resolve();
  if (compareCode === "REF") {
    const p = state.data.prompts[state.promptIndex];
    el("compare-heading").textContent = "Baseline: Ground truth reference";
    el("oov-toggle-wrap").hidden = true;
    state.compareText = p ? p.reference : "";
    showPaneState("compare", "text");
    renderProseInto(el("compare-output-text"), state.compareText, {
      isBookView,
      promptTail,
      highlightOov: false,
    });
    setModeChip(el("compare-mode-chip"), "ref");
    fillTelemetry("c", { sec: 0 }, p ? p.reference_diag : null, true);
    renderDiagChips(el("compare-diag"), p ? p.reference_diag : null);
  } else if (compareCode !== "none") {
    el("compare-heading").textContent = `Baseline: ${MODEL_LABELS[compareCode] || compareCode}`;
    el("oov-toggle-wrap").hidden = !["B1", "B2", "B3"].includes(compareCode);
    showPaneState("compare", "loading");
    setModeChip(el("compare-mode-chip"), "idle");
    compareTask = consumeSse(compareCode, payload, {
      onChunk(d) {
        state.compareText = d.text;
        showPaneState("compare", "text");
        renderProseInto(el("compare-output-text"), d.text, {
          isBookView,
          promptTail,
          highlightOov: el("toggle-oov").checked,
          streaming: true,
        });
        setModeChip(el("compare-mode-chip"), d.mode, d.archive_tag);
      },
      onDone(d) {
        state.compareText = d.text;
        showPaneState("compare", "text");
        renderProseInto(el("compare-output-text"), d.text, {
          isBookView,
          promptTail,
          highlightOov: el("toggle-oov").checked,
          streaming: false,
        });
        setModeChip(el("compare-mode-chip"), d.mode, d.archive_tag);
        fillTelemetry("c", d.stats, d.diag, true);
        renderDiagChips(el("compare-diag"), d.diag);
      },
      onUnavailable(d) {
        state.compareText = "";
        showPaneState("compare", "unavailable", d.message);
        setModeChip(el("compare-mode-chip"), "unavailable");
        fillTelemetry("c", null, null, true);
        el("compare-diag").replaceChildren();
      },
    }).catch((err) => {
      showPaneState("compare", "unavailable", `Koneksi terputus: ${err.message}`);
      setModeChip(el("compare-mode-chip"), "unavailable");
    });
  }

  await Promise.all([primaryTask, compareTask]);
  state.generating = false;
  btn.disabled = false;
  btn.removeAttribute("aria-busy");
  btn.textContent = "Generate paragraf lanjutan";
}

/* SVG Horizontal Bar Charts (Hallmark data-viz.md compliant) */
function renderSvgBarChart(container, rows, valueKey, maxVal, ariaLabel, isChampionFn) {
  const svgNS = "http://www.w3.org/2000/svg";
  const width = 560;
  const labelW = 148;
  const rightPad = 56;
  const barH = 18;
  const rowGap = 14;
  const topPad = 14;
  const chartW = width - labelW - rightPad;
  const height = topPad + rows.length * (barH + rowGap) + 18;

  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("class", "svg-chart");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", ariaLabel);

  // 4 solid gridlines starting at 0
  for (let i = 0; i <= 4; i++) {
    const x = labelW + (chartW * i) / 4;
    const line = document.createElementNS(svgNS, "line");
    line.setAttribute("x1", String(x));
    line.setAttribute("x2", String(x));
    line.setAttribute("y1", String(topPad - 4));
    line.setAttribute("y2", String(height - 18));
    line.setAttribute("class", "svg-gridline");
    svg.appendChild(line);

    const tick = document.createElementNS(svgNS, "text");
    tick.setAttribute("x", String(x));
    tick.setAttribute("y", String(height - 3));
    tick.setAttribute("text-anchor", "middle");
    tick.setAttribute("class", "svg-val");
    const tickVal = (maxVal * i) / 4;
    tick.textContent = maxVal <= 1 ? tickVal.toFixed(2) : tickVal.toFixed(0);
    svg.appendChild(tick);
  }

  rows.forEach((row, idx) => {
    const y = topPad + idx * (barH + rowGap);
    const val = Number(row[valueKey] || 0);
    const w = Math.max(2, (val / maxVal) * chartW);

    const lbl = document.createElementNS(svgNS, "text");
    lbl.setAttribute("x", String(labelW - 10));
    lbl.setAttribute("y", String(y + barH - 4));
    lbl.setAttribute("text-anchor", "end");
    lbl.setAttribute("class", "svg-label");
    lbl.textContent = row.model;
    svg.appendChild(lbl);

    const rect = document.createElementNS(svgNS, "rect");
    rect.setAttribute("x", String(labelW));
    rect.setAttribute("y", String(y));
    rect.setAttribute("width", String(w.toFixed(1)));
    rect.setAttribute("height", String(barH));
    rect.setAttribute("rx", "2");
    rect.setAttribute("class", isChampionFn(row) ? "svg-bar-cool" : "svg-bar-muted");
    svg.appendChild(rect);

    const vtxt = document.createElementNS(svgNS, "text");
    vtxt.setAttribute("x", String(labelW + w + 8));
    vtxt.setAttribute("y", String(y + barH - 4));
    vtxt.setAttribute("class", "svg-val");
    vtxt.textContent = maxVal <= 1 ? val.toFixed(4) : val.toFixed(2);
    svg.appendChild(vtxt);
  });

  container.replaceChildren(svg);
}

function fmtNum(v, nd = 3) {
  if (v === null || v === undefined || v === "") return "-";
  if (typeof v === "number") {
    if (Math.abs(v) > 0 && Math.abs(v) < 0.001) return v.toExponential(2);
    if (Number.isInteger(v)) return v.toLocaleString("en-US");
    return v.toFixed(nd);
  }
  return String(v);
}

function renderComparisonTab() {
  const rows = [...state.data.comparison];
  renderSvgBarChart(
    el("chart-nw"),
    rows,
    "next_word_acc",
    0.4,
    "Grafik akurasi tebak kata berikutnya pada protokol 40 kata",
    (r) => r.model.startsWith("U1")
  );
  const bpeRows = rows.filter((r) => r.tokenization === "BPE-GPT2");
  renderSvgBarChart(
    el("chart-ppl"),
    bpeRows,
    "perplexity",
    60,
    "Grafik perplexity subword BPE GPT-2 (lebih rendah lebih baik)",
    (r) => r.model.startsWith("U1")
  );

  function fillMainTable() {
    const sorted = [...rows];
    if (state.sortKey) {
      sorted.sort((a, b) => {
        const av = a[state.sortKey];
        const bv = b[state.sortKey];
        if (av === null || av === undefined) return 1;
        if (bv === null || bv === undefined) return -1;
        if (typeof av === "number" && typeof bv === "number") {
          return state.sortAsc ? av - bv : bv - av;
        }
        return state.sortAsc ? String(av).localeCompare(String(bv)) : String(bv).localeCompare(String(av));
      });
    }
    const tbody = el("comp-tbody");
    tbody.replaceChildren();
    const heads = ["Model", "Tokenization", "Test loss", "Perplexity", "Next-word acc", "Distinct-1", "Distinct-2", "Self-BLEU", "Training time (s)", "Inference 300 tok (s)"];
    for (const r of sorted) {
      const tr = document.createElement("tr");
      if (r.model === "U1") tr.className = "is-champion";
      const vals = [
        r.model,
        r.tokenization,
        fmtNum(r.test_loss, 3),
        fmtNum(r.perplexity, 2),
        fmtNum(r.next_word_acc, 4),
        fmtNum(r.distinct1, 3),
        fmtNum(r.distinct2, 3),
        fmtNum(r.self_bleu, 3),
        fmtNum(r.train_sec, 0),
        fmtNum(r.infer_sec_300tok, 1),
      ];
      vals.forEach((val, idx) => {
        const cell = document.createElement(idx === 0 ? "th" : "td");
        if (idx === 0) cell.scope = "row";
        if (idx >= 2) cell.className = "num";
        cell.dataset.label = heads[idx];
        cell.textContent = val;
        tr.appendChild(cell);
      });
      tbody.appendChild(tr);
    }
  }

  fillMainTable();
  document.querySelectorAll(".sort-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = btn.dataset.sort;
      if (state.sortKey === k) state.sortAsc = !state.sortAsc;
      else {
        state.sortKey = k;
        state.sortAsc = k === "perplexity" || k === "test_loss" || k === "model";
      }
      fillMainTable();
    });
  });

  function fillSmallTable(tbodyId, items, firstColLabel) {
    const heads = [firstColLabel, "Distinct-1", "Distinct-2", "Self-BLEU", "Inference (s)"];
    const tbody = el(tbodyId);
    tbody.replaceChildren();
    for (const r of items) {
      const tr = document.createElement("tr");
      [r.model, fmtNum(r.distinct1, 3), fmtNum(r.distinct2, 3), fmtNum(r.self_bleu, 3), fmtNum(r.infer_sec_300tok, 1)].forEach(
        (val, idx) => {
          const td = document.createElement(idx === 0 ? "th" : "td");
          if (idx === 0) td.scope = "row";
          if (idx > 0) td.className = "num";
          td.dataset.label = heads[idx];
          td.textContent = val;
          tr.appendChild(td);
        }
      );
      tbody.appendChild(tr);
    }
  }
  fillSmallTable("sampling-tbody", state.data.sampling, "Decoding config");
  fillSmallTable("stability-tbody", state.data.stability, "Random seed");
}

/* Error Analysis + Interactive 2-Rater Rubric */
function renderErrorTab() {
  const ea = state.data.error_analysis;
  const barBox = el("error-bars");
  barBox.replaceChildren();
  for (const item of ea.summary) {
    const row = document.createElement("div");
    row.className = "bar-row";
    const pct = Math.round((item.count / Math.max(ea.sample_count, 1)) * 100);
    const lbl = document.createElement("span");
    lbl.className = "bar-row__label";
    lbl.textContent = item.category;
    const track = document.createElement("div");
    track.className = "bar-row__track";
    const fill = document.createElement("div");
    fill.className = "bar-row__fill" + (item.category.includes("tidak ada") ? "" : " bar-row__fill--bad");
    fill.style.width = `${pct}%`;
    track.appendChild(fill);
    const count = document.createElement("span");
    count.className = "measured";
    count.textContent = `${item.count} / ${ea.sample_count}`;
    row.append(lbl, track, count);
    barBox.appendChild(row);
  }

  function renderErrorSamples() {
    const list = el("error-samples-list");
    list.replaceChildren();
    const items = state.errFilter === "worst" ? ea.worst : ea.best;
    for (const s of items) {
      const card = document.createElement("div");
      card.className = "sample-item";
      const head = document.createElement("div");
      head.className = "sample-item__head";
      const title = document.createElement("strong");
      title.textContent = `${s.tag} (sampel ke-${s.sample_index + 1})`;
      const stat = document.createElement("span");
      stat.className = "measured";
      stat.textContent = `${s.words} kata, overlap ${s.overlap}`;
      head.append(title, stat);
      const body = document.createElement("p");
      body.className = "prose-copy";
      body.textContent = s.excerpt;
      const tags = document.createElement("div");
      tags.className = "diag-row";
      for (const cat of s.categories) {
        const chip = document.createElement("span");
        chip.className = "state-chip " + (cat.includes("tidak ada") ? "state-chip--ok" : "state-chip--bad");
        chip.textContent = cat;
        tags.appendChild(chip);
      }
      card.append(head, body, tags);
      list.appendChild(card);
    }
  }
  renderErrorSamples();

  document.querySelectorAll("[data-errfilter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.errFilter = btn.dataset.errfilter;
      document.querySelectorAll("[data-errfilter]").forEach((b) =>
        b.setAttribute("aria-pressed", b === btn ? "true" : "false")
      );
      renderErrorSamples();
    });
  });

  // Rubric prompt selector
  const rSel = el("rubric-prompt");
  rSel.replaceChildren();
  state.data.prompts.forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `${idx + 1}. ${p.book_id}`;
    rSel.appendChild(opt);
  });

  function updateRubricStats() {
    const meanFor = (modelTag) => {
      const vals = [];
      for (const rater of ["A", "B"]) {
        const map = state.rubricScores[rater] || {};
        for (const pIdx of Object.keys(map)) {
          const m = map[pIdx][modelTag] || {};
          for (const asp of Object.values(m)) vals.push(Number(asp));
        }
      }
      return vals.length ? (vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(2) : "-";
    };
    const raterMean = (rater) => {
      const vals = [];
      for (const pObj of Object.values(state.rubricScores[rater] || {})) {
        for (const mObj of Object.values(pObj)) {
          for (const v of Object.values(mObj)) vals.push(Number(v));
        }
      }
      return vals;
    };
    const aVals = raterMean("A");
    const bVals = raterMean("B");
    el("rub-u1-mean").textContent = meanFor("U1");
    el("rub-b2-mean").textContent = meanFor("B2_lstm");
    el("rub-b3-mean").textContent = meanFor("B3_gru");
    if (aVals.length && bVals.length) {
      const am = aVals.reduce((x, y) => x + y, 0) / aVals.length;
      const bm = bVals.reduce((x, y) => x + y, 0) / bVals.length;
      el("rub-diff").textContent = Math.abs(am - bm).toFixed(2);
    } else {
      el("rub-diff").textContent = "-";
    }
    el("rub-filled").textContent = `${aVals.length + bVals.length} skor`;
  }

  function renderRubricView() {
    const rater = el("rubric-rater").value;
    const pidx = Number(rSel.value || 0);
    const p = state.data.prompts[pidx];
    el("rubric-prompt-preview").textContent = p ? p.prompt : "";
    const grid = el("rubric-cards");
    grid.replaceChildren();

    for (const mTag of ["U1", "B2_lstm", "B3_gru"]) {
      const pane = document.createElement("div");
      pane.className = "pane";
      const h3 = document.createElement("h3");
      h3.textContent = mTag;
      const txtBox = document.createElement("p");
      txtBox.className = "prose-copy";
      const arc = state.data.archived_samples[mTag]?.[String(pidx)];
      txtBox.textContent = arc ? arc.text : "Sampel tidak tersedia.";

      const scoreList = document.createElement("div");
      scoreList.className = "rubric-score-list";
      const saved = state.rubricScores[rater]?.[String(pidx)]?.[mTag] || {};

      for (const [key, label] of RUBRIC_ASPECTS) {
        const row = document.createElement("div");
        row.className = "rubric-aspect";
        const lbl = document.createElement("span");
        lbl.textContent = label;
        const pills = document.createElement("div");
        pills.className = "score-pills";
        for (let val = 1; val <= 5; val++) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "score-pill";
          btn.textContent = String(val);
          btn.setAttribute("aria-pressed", saved[key] === val ? "true" : "false");
          btn.addEventListener("click", () => {
            state.rubricScores[rater] ||= {};
            state.rubricScores[rater][String(pidx)] ||= {};
            state.rubricScores[rater][String(pidx)][mTag] ||= {};
            state.rubricScores[rater][String(pidx)][mTag][key] = val;
            saveRubricStorage();
            renderRubricView();
            updateRubricStats();
          });
          pills.appendChild(btn);
        }
        row.append(lbl, pills);
        scoreList.appendChild(row);
      }

      pane.append(h3, txtBox, scoreList);
      grid.appendChild(pane);
    }
    updateRubricStats();
  }

  el("rubric-rater").addEventListener("change", renderRubricView);
  rSel.addEventListener("change", renderRubricView);
  el("btn-export-rubric").addEventListener("click", () => {
    const payload = {
      exported_at: new Date().toISOString(),
      aspects: RUBRIC_ASPECTS.map(([k]) => k),
      scores: state.rubricScores,
      summary: {
        u1_mean: el("rub-u1-mean").textContent,
        b2_mean: el("rub-b2-mean").textContent,
        b3_mean: el("rub-b3-mean").textContent,
        rater_diff: el("rub-diff").textContent,
      },
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "rubrik_penilaian_2A.json";
    a.click();
    URL.revokeObjectURL(a.href);
  });

  renderRubricView();
}

/* Pipeline & Runs Audit Trail */
function renderPipelineTab() {
  const st = state.data.stats;
  if (st && st.rows_total_raw) {
    el("st-raw").textContent = st.rows_total_raw.toLocaleString("en-US");
    el("st-clean").textContent = st.rows_after_clean.toLocaleString("en-US");
    el("st-leak").textContent = String(st.books_leaking_across_split);
    el("st-t3").textContent = st.windows_gpt2?.T3 ? st.windows_gpt2.T3.toLocaleString("en-US") : "47,961";

    const splitBars = el("split-bars");
    splitBars.replaceChildren();
    const total = st.rows_after_clean || 12391;
    const splits = [
      ["Train split (5,971 book_id)", st.rows_per_split.train],
      ["Validation split (596 book_id)", st.rows_per_split.val],
      ["Test split (895 book_id)", st.rows_per_split.test],
      ["Tier T3 fine-tuning (1,200 rows)", st.tiers.T3.rows],
      ["Tier T2 baseline B1 sampai B3 (399 rows)", st.tiers.T2.rows],
    ];
    for (const [label, count] of splits) {
      const row = document.createElement("div");
      row.className = "bar-row";
      const lbl = document.createElement("span");
      lbl.className = "bar-row__label";
      lbl.textContent = label;
      const track = document.createElement("div");
      track.className = "bar-row__track";
      const fill = document.createElement("div");
      fill.className = "bar-row__fill";
      fill.style.width = `${Math.max(2, Math.round((count / total) * 100))}%`;
      track.appendChild(fill);
      const val = document.createElement("span");
      val.className = "measured";
      val.textContent = count.toLocaleString("en-US");
      row.append(lbl, track, val);
      splitBars.appendChild(row);
    }
  }

  const trail = el("audit-trail");
  trail.replaceChildren();
  for (const r of state.data.runs) {
    const li = document.createElement("li");
    li.className = "audit-item";
    const idEl = document.createElement("span");
    idEl.className = "audit-item__id";
    idEl.textContent = r.run_id;

    const right = document.createElement("div");
    const head = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = `${r.model} (${r.tier}) `;
    const timeEl = document.createElement("span");
    timeEl.className = "audit-item__time";
    timeEl.textContent = r.timestamp;
    head.append(title, timeEl);

    const metrics = document.createElement("div");
    metrics.className = "measured";
    metrics.textContent = `val_loss ${fmtNum(r.val_loss, 4)}, test_loss ${fmtNum(r.test_loss, 4)}, PPL ${fmtNum(r.perplexity, 2)}, next-word acc ${fmtNum(r.nw_acc, 4)}`;

    const note = document.createElement("p");
    note.className = "audit-item__note";
    note.textContent = r.note || "Konfigurasi standar eksperimen.";

    right.append(head, metrics, note);
    li.append(idEl, right);
    trail.appendChild(li);
  }
}

/* Environment status modal */
function renderEnvDialog() {
  const env = state.data.env;
  const btnLabel = el("env-status-label");
  btnLabel.textContent = env.live_ready
    ? `Live inference (${env.device})`
    : "T4 evaluation archive";

  const body = el("env-dialog-body");
  body.replaceChildren();

  const p1 = document.createElement("p");
  p1.textContent = env.live_ready
    ? `Live inference aktif pada device ${env.device} (Python ${state.data.python_version}).`
    : `Library PyTorch/Transformers atau folder checkpoint models/ belum terpasang di mesin ini (Python ${state.data.python_version}). Konsol memutar hasil text generation nyata dari T4 evaluation archive tanpa mengarang output.`;

  const list = document.createElement("dl");
  list.className = "meta-strip";
  const items = [
    ["torch / transformers", `${env.packages.torch ? "ada" : "belum"} / ${env.packages.transformers ? "ada" : "belum"}`],
    ["models/u1_lora", env.checkpoints.adapters.U1 ? "tersedia" : "belum ada"],
    ["models/u1_lora_c512", env.checkpoints.adapters.U1_c512 ? "tersedia" : "belum ada"],
    ["models/lstm & gru", `${env.checkpoints.lstm_word ? "ada" : "belum"} / ${env.checkpoints.gru_word ? "ada" : "belum"}`],
  ];
  for (const [k, v] of items) {
    const d = document.createElement("div");
    const dt = document.createElement("dt");
    dt.textContent = k;
    const dd = document.createElement("dd");
    dd.className = "measured";
    dd.textContent = v;
    d.append(dt, dd);
    list.appendChild(d);
  }

  const pre = document.createElement("pre");
  pre.className = "dialog-code";
  pre.textContent = "pip install -r requirements.txt\n# Salin folder models/u1_lora dari Google Drive lalu jalankan:\npython app/server.py";

  body.append(p1, list, pre);
}

async function loadInitialState() {
  el("global-error").hidden = true;
  try {
    const resp = await fetch("/api/state");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.data = await resp.json();

    const pSel = el("prompt-select");
    pSel.replaceChildren();
    state.data.prompts.forEach((p, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = `${idx + 1}. ${p.book_id} (${p.source})`;
      pSel.appendChild(opt);
    });
    if (state.promptIndex >= state.data.prompts.length) state.promptIndex = 0;
    pSel.value = String(state.promptIndex);

    // Sync variant radio & compare select from URL
    const radio = document.querySelector(`input[name="u_model"][value="${state.uModel}"]`);
    if (radio) radio.checked = true;
    el("compare-select").value = state.compareModel;

    updatePromptUI(true);
    renderComparisonTab();
    renderErrorTab();
    renderPipelineTab();
    renderEnvDialog();

    // Auto-load archived Prompt 1 comparison so first screen is informative immediately
    await runGeneration(true);
  } catch (err) {
    el("global-error-text").textContent = `Gagal memuat state dari server: ${err.message}`;
    el("global-error").hidden = false;
  }
}

function initControls() {
  syncSlider(el("ctrl-temp"), el("val-temp"), 2);
  syncSlider(el("ctrl-topp"), el("val-topp"), 2);
  syncSlider(el("ctrl-maxnew"), el("val-maxnew"), 0);
  syncSlider(el("ctrl-rep"), el("val-rep"), 2);

  el("prompt-select").addEventListener("change", (e) => {
    state.promptIndex = Number(e.target.value);
    updatePromptUI(true);
    syncUrl();
  });

  el("trim-sentence").addEventListener("change", () => {
    updatePromptUI(true);
  });

  el("prompt-input").addEventListener("input", () => {
    const p = state.data?.prompts[state.promptIndex];
    if (p) {
      const val = el("prompt-input").value.trim();
      el("btn-reset-prompt").hidden = val === p.prompt.trim() || val === p.prompt_trimmed.trim();
      el("meta-words").textContent = String(val ? val.split(/\s+/).length : 0);
    }
    el("prompt-input").removeAttribute("aria-invalid");
    el("prompt-input-help").textContent = "";
  });

  el("btn-reset-prompt").addEventListener("click", () => {
    updatePromptUI(true);
  });

  document.querySelectorAll('input[name="u_model"]').forEach((r) => {
    r.addEventListener("change", () => {
      if (r.checked) {
        state.uModel = r.value;
        syncUrl();
      }
    });
  });

  el("compare-select").addEventListener("change", (e) => {
    state.compareModel = e.target.value;
    syncUrl();
  });

  document.querySelectorAll("[data-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.view;
      document.querySelectorAll("[data-view]").forEach((b) =>
        b.setAttribute("aria-pressed", b === btn ? "true" : "false")
      );
      const tail = getPromptTail(el("prompt-input").value);
      const isBook = state.viewMode === "book";
      if (state.primaryText) {
        renderProseInto(el("primary-output-text"), state.primaryText, {
          isBookView: isBook,
          promptTail: tail,
        });
      }
      if (state.compareText) {
        renderProseInto(el("compare-output-text"), state.compareText, {
          isBookView: isBook,
          promptTail: tail,
          highlightOov: el("toggle-oov").checked && ["B1", "B2", "B3"].includes(state.compareModel),
        });
      }
    });
  });

  el("toggle-oov").addEventListener("change", () => {
    if (state.compareText) {
      renderProseInto(el("compare-output-text"), state.compareText, {
        isBookView: state.viewMode === "book",
        promptTail: getPromptTail(el("prompt-input").value),
        highlightOov: el("toggle-oov").checked,
      });
    }
  });

  el("btn-generate").addEventListener("click", () => runGeneration(false));
  el("btn-retry-state").addEventListener("click", loadInitialState);

  const dlg = el("env-dialog");
  el("btn-env").addEventListener("click", () => dlg.showModal());
  el("btn-close-dialog").addEventListener("click", () => dlg.close());
  dlg.addEventListener("click", (e) => {
    if (e.target === dlg) dlg.close();
  });
}

readUrlParams();
initTabs();
initCopyButton();
initControls();
loadInitialState();
