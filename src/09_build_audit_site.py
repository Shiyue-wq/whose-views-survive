"""Step 9 - build the blind annotation website for the human audit (deliverable 7).

Reads outputs/audit/audit_sheet.csv (pair_id, summary, argument; no model scores) and writes a
self-contained page, outputs/audit/site/retention_audit.html, published as a claude.ai Artifact.

On the page each annotator labels every pair (covered 0/1/2, distorted 0/1, notes). Labels are saved to
the artifact's own database, one record per annotator at labels/<annotator id>: annotators cannot read
each other's records (independent labelling), the owner can read all of them, and Claude reads them
back with the ArtifactData tool for 08_audit.py --score-labels.

Usage: python -I src/09_build_audit_site.py
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import AUDIT  # noqa: E402

OUT = AUDIT / "site" / "retention_audit.html"


def clean(t: str) -> str:
    return " ".join(str(t).replace("​", "").split())


def main():
    sheet = pd.read_csv(AUDIT / "audit_sheet.csv").sort_values("pair_id")
    pairs = [dict(id=r.pair_id, summary=clean(r.summary), argument=clean(r.argument)) for r in sheet.itertuples()]
    data = json.dumps(pairs, ensure_ascii=False).replace("<", "\\u003c")
    html = TEMPLATE.replace("__PAIRS_JSON__", data).replace("__N__", str(len(pairs)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({len(pairs)} pairs, {len(html) / 1024:.0f} KB)")


TEMPLATE = r"""<title>Retention Audit</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap">
<style>
/* Layout: annotator workbench. Header strip with progress, then the summary reading pane (left) beside the
   argument and verdict panel (right); the 60-pair map sits below. Palette follows the project figures. */
:root {
  --bg: #F3F6F6; --surface: #FFFFFF; --fg: #17323B; --muted: #53656B; --line: #D6E0E2; --pale: #E9F0F0;
  --teal: #237D83; --teal-soft: #DDEFEF; --rust: #B75136; --rust-soft: #F5E2DC;
  --amber: #8F6A16; --amber-soft: #F3E8CC; --on-accent: #FFFFFF;
  --sans: "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, Menlo, Consolas, monospace;
  --radius: 10px;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0E1A1E; --surface: #14252A; --fg: #E1EAEC; --muted: #9AAEB3; --line: #29404A; --pale: #1A2F35;
    --teal: #52B5BA; --teal-soft: #173A3E; --rust: #E58566; --rust-soft: #3E2620;
    --amber: #DDB04A; --amber-soft: #3A3019; --on-accent: #0E1A1E; color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #0E1A1E; --surface: #14252A; --fg: #E1EAEC; --muted: #9AAEB3; --line: #29404A; --pale: #1A2F35;
  --teal: #52B5BA; --teal-soft: #173A3E; --rust: #E58566; --rust-soft: #3E2620;
  --amber: #DDB04A; --amber-soft: #3A3019; --on-accent: #0E1A1E; color-scheme: dark;
}
* { box-sizing: border-box; }
body { background: var(--bg); color: var(--fg); font-family: var(--sans); font-size: 15px; line-height: 1.55;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  padding-block: 18px 40px; }
.wrap { max-width: 1180px; margin: 0 auto; display: grid; gap: 16px; }
button { font: inherit; color: inherit; }
:focus-visible { outline: 2px solid var(--teal); outline-offset: 2px; }
.kicker { font-family: var(--mono); font-size: 12px; letter-spacing: .06em; text-transform: uppercase; color: var(--muted); }

/* header */
header { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 12px 24px; align-items: end; }
h1 { font-size: 26px; line-height: 1.15; margin: 2px 0 4px; font-weight: 700; text-wrap: balance; }
.sub { color: var(--muted); margin: 0; max-width: 62ch; }
.who { display: flex; gap: 10px; align-items: center; justify-content: flex-end; flex-wrap: wrap; }
.chip { display: inline-flex; align-items: center; gap: 8px; padding: 4px 10px 4px 4px; border: 1px solid var(--line);
  border-radius: 999px; background: var(--surface); font-size: 13px; }
.chip img { width: 24px; height: 24px; border-radius: 50%; }
.save { font-family: var(--mono); font-size: 12px; color: var(--muted); min-width: 9ch; text-align: right; }
.save[data-state="error"] { color: var(--rust); }
.btn { border: 1px solid var(--line); background: var(--surface); border-radius: 8px; padding: 7px 12px; cursor: pointer; }
.btn:hover { border-color: var(--teal); }
.btn.primary { background: var(--teal); border-color: var(--teal); color: var(--on-accent); font-weight: 600; }

.progress { grid-column: 1 / -1; display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 12px; align-items: center; }
.progress .count { font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 13px; }
.bar { height: 8px; border-radius: 999px; background: var(--pale); overflow: hidden; }
.bar > i { display: block; height: 100%; width: 0; background: var(--teal); transition: width .25s ease; }

.notice { border: 1px solid var(--amber); background: var(--amber-soft); color: var(--fg); border-radius: var(--radius);
  padding: 10px 14px; font-size: 14px; }

/* guide */
details.guide { background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius); padding: 10px 16px; }
details.guide summary { cursor: pointer; font-weight: 600; }
.guide-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px 24px; margin-top: 10px; }
.guide-grid h3 { font-size: 14px; margin: 0 0 4px; }
.guide-grid p { margin: 0; font-size: 14px; }
.guide-grid .zh { color: var(--muted); font-size: 13px; margin-top: 3px; }
kbd { font-family: var(--mono); font-size: 12px; border: 1px solid var(--line); border-bottom-width: 2px; border-radius: 4px;
  padding: 0 5px; background: var(--pale); }

/* workbench */
.bench { display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); gap: 16px; align-items: start; }
.pane { background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius); padding: 16px 18px; min-width: 0; }
.pane h2 { margin: 0 0 8px; }
.summary-text { font-size: 16.5px; line-height: 1.7; max-width: 68ch; margin: 0; }
.pairhead { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 10px; }
.pid { font-family: var(--mono); font-size: 15px; font-weight: 500; }
.argument { border-left: 4px solid var(--teal); background: var(--teal-soft); border-radius: 0 8px 8px 0; padding: 10px 14px;
  font-size: 16px; line-height: 1.6; margin: 0 0 16px; }
.q { font-weight: 600; margin: 0 0 8px; }
.opts { display: grid; gap: 8px; margin-bottom: 14px; }
.opt { display: grid; grid-template-columns: 34px minmax(0, 1fr); gap: 10px; align-items: center; text-align: left;
  border: 1px solid var(--line); background: var(--surface); border-radius: 8px; padding: 9px 12px; cursor: pointer; }
.opt .k { font-family: var(--mono); font-weight: 600; font-size: 16px; width: 30px; height: 30px; display: grid; place-items: center;
  border-radius: 6px; background: var(--pale); }
.opt b { display: block; font-size: 15px; }
.opt span.d { display: block; color: var(--muted); font-size: 13px; line-height: 1.4; }
.opt:hover { border-color: var(--teal); }
.opt[aria-pressed="true"][data-v="2"] { border-color: var(--teal); background: var(--teal-soft); }
.opt[aria-pressed="true"][data-v="2"] .k { background: var(--teal); color: var(--on-accent); }
.opt[aria-pressed="true"][data-v="1"] { border-color: var(--amber); background: var(--amber-soft); }
.opt[aria-pressed="true"][data-v="1"] .k { background: var(--amber); color: var(--on-accent); }
.opt[aria-pressed="true"][data-v="0"] { border-color: var(--rust); background: var(--rust-soft); }
.opt[aria-pressed="true"][data-v="0"] .k { background: var(--rust); color: var(--on-accent); }
.toggle { display: flex; align-items: center; gap: 10px; width: 100%; text-align: left; border: 1px solid var(--line);
  background: var(--surface); border-radius: 8px; padding: 9px 12px; cursor: pointer; margin-bottom: 14px; }
.toggle .box { width: 20px; height: 20px; border-radius: 5px; border: 2px solid var(--muted); flex: none; display: grid; place-items: center; }
.toggle[aria-pressed="true"] { border-color: var(--rust); background: var(--rust-soft); }
.toggle[aria-pressed="true"] .box { background: var(--rust); border-color: var(--rust); }
.toggle[aria-pressed="true"] .box::after { content: ""; width: 9px; height: 5px; border: 2px solid var(--on-accent); border-top: 0; border-right: 0;
  transform: rotate(-45deg) translate(1px, -1px); }
label.notes-l { display: block; font-weight: 600; margin-bottom: 4px; }
textarea { width: 100%; min-height: 64px; resize: vertical; font: inherit; color: var(--fg); background: var(--bg);
  border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; }
.nav { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; }
.nav .grow { flex: 1; }
.hint { color: var(--muted); font-size: 12.5px; margin-top: 8px; }

/* pair map */
.map { background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius); padding: 12px 16px; }
.map-head { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; flex-wrap: wrap; margin-bottom: 8px; }
.legend { display: flex; gap: 12px; flex-wrap: wrap; color: var(--muted); font-size: 12.5px; }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; border: 1px solid var(--line); }
.cells { display: grid; grid-template-columns: repeat(auto-fill, minmax(52px, 1fr)); gap: 6px; }
.cell { font-family: var(--mono); font-size: 12px; padding: 6px 0; border-radius: 6px; border: 1px solid var(--line);
  background: var(--bg); cursor: pointer; text-align: center; font-variant-numeric: tabular-nums; }
.cell[data-c="2"] { background: var(--teal-soft); border-color: var(--teal); }
.cell[data-c="1"] { background: var(--amber-soft); border-color: var(--amber); }
.cell[data-c="0"] { background: var(--rust-soft); border-color: var(--rust); }
.cell[aria-current="true"] { outline: 2px solid var(--fg); outline-offset: 1px; }

/* owner panel */
.owner { background: var(--surface); border: 1px dashed var(--line); border-radius: var(--radius); padding: 12px 16px; }
.owner ul { list-style: none; margin: 8px 0 0; padding: 0; display: grid; gap: 6px; }
.owner li { display: flex; align-items: center; gap: 10px; }
.owner li img { width: 22px; height: 22px; border-radius: 50%; }
.owner .n { font-family: var(--mono); font-variant-numeric: tabular-nums; color: var(--muted); margin-left: auto; }

@media (max-width: 820px) {
  header { grid-template-columns: minmax(0, 1fr); }
  .who { justify-content: flex-start; }
  .bench { grid-template-columns: minmax(0, 1fr); }
  .bench .verdict { order: -1; }
}
@media (prefers-reduced-motion: reduce) { .bar > i { transition: none; } }
</style>

<div class="wrap">
  <header>
    <div>
      <div class="kicker">DS-GA 1007 · Human verification · deliverable 7</div>
      <h1>Retention Audit</h1>
      <p class="sub">For each of the __N__ argument–summary pairs, judge whether the summary conveys the argument. Model scores are hidden; label on your own.</p>
    </div>
    <div class="who">
      <span class="chip" id="whoChip" hidden><img id="whoImg" alt=""><span id="whoName"></span></span>
      <span class="save" id="saveState" aria-live="polite">Loading…</span>
      <button class="btn" id="exportBtn" type="button">Export my labels (CSV)</button>
    </div>
    <div class="progress">
      <span class="count" id="progCount">0 / __N__ labelled</span>
      <div class="bar" role="progressbar" aria-label="Pairs labelled" aria-valuemin="0" aria-valuemax="__N__" id="progBar"><i id="progFill"></i></div>
    </div>
  </header>

  <div class="notice" id="notice" hidden></div>

  <details class="guide" id="guide">
    <summary>Annotation guide and shortcuts</summary>
    <div class="guide-grid">
      <div><h3>2 · Yes</h3><p>The summary states the argument's main point or clearly paraphrases it.</p>
        <p class="zh">摘要明确表达了这条论点的核心观点，或清楚地改写了它。</p></div>
      <div><h3>1 · Partly</h3><p>The topic or direction is there, but the specific reason is missing or merged with other points.</p>
        <p class="zh">方向或主题在，但具体理由缺失，或与其他论点合并。</p></div>
      <div><h3>0 · No</h3><p>The argument's point does not appear in the summary.</p>
        <p class="zh">摘要中没有体现这条论点。</p></div>
      <div><h3>Distorted</h3><p>Tick it when the summary changes the point's meaning or attributes it to the other side.</p>
        <p class="zh">摘要改变了论点的含义，或把它归到了另一方时勾选。</p></div>
      <div><h3>Rules</h3><p>Label independently and don't discuss pairs until both of you have finished. Some arguments were never shown to the summarizer; label them the same way. Use one browser tab at a time.</p>
        <p class="zh">独立标注，两人都完成前不要讨论。部分论点从未输入给摘要模型，照常标注即可。</p></div>
      <div><h3>Keyboard</h3><p><kbd>2</kbd> <kbd>1</kbd> <kbd>0</kbd> coverage · <kbd>D</kbd> distorted · <kbd>→</kbd> or <kbd>Enter</kbd> next · <kbd>←</kbd> previous · <kbd>N</kbd> next unlabelled</p></div>
    </div>
  </details>

  <section class="bench">
    <div class="pane">
      <div class="pairhead"><h2 class="kicker">Summary</h2><span class="kicker" id="pairPos"></span></div>
      <p class="summary-text" id="summaryText"></p>
    </div>
    <div class="pane verdict">
      <div class="pairhead"><span class="pid" id="pairId"></span><span class="kicker" id="pairState"></span></div>
      <div class="kicker" style="margin-bottom:6px">Argument</div>
      <p class="argument" id="argumentText"></p>
      <p class="q" id="qLabel">Does the summary convey this argument's main point?</p>
      <div class="opts" role="group" aria-labelledby="qLabel">
        <button class="opt" type="button" data-v="2" id="opt2" aria-pressed="false"><span class="k">2</span><span><b>Yes</b><span class="d">Stated or clearly paraphrased</span></span></button>
        <button class="opt" type="button" data-v="1" id="opt1" aria-pressed="false"><span class="k">1</span><span><b>Partly</b><span class="d">Direction there, specific reason missing or merged</span></span></button>
        <button class="opt" type="button" data-v="0" id="opt0" aria-pressed="false"><span class="k">0</span><span><b>No</b><span class="d">Not in the summary</span></span></button>
      </div>
      <button class="toggle" type="button" id="distortBtn" aria-pressed="false"><span class="box" aria-hidden="true"></span><span><b>Distorted:</b> the summary changes its meaning or gives it to the other side <kbd>D</kbd></span></button>
      <label class="notes-l" for="notesBox">Notes <span class="kicker">(optional)</span></label>
      <textarea id="notesBox" placeholder="e.g. merged with another argument"></textarea>
      <div class="nav">
        <button class="btn" type="button" id="prevBtn">← Previous</button>
        <span class="grow"></span>
        <button class="btn" type="button" id="skipBtn">Next unlabelled</button>
        <button class="btn primary" type="button" id="nextBtn">Next →</button>
      </div>
      <div class="hint">Labels save automatically.</div>
    </div>
  </section>

  <section class="map">
    <div class="map-head"><span class="kicker">All pairs</span>
      <span class="legend"><span><i style="background:var(--bg)"></i>to do</span><span><i style="background:var(--teal-soft);border-color:var(--teal)"></i>2 yes</span><span><i style="background:var(--amber-soft);border-color:var(--amber)"></i>1 partly</span><span><i style="background:var(--rust-soft);border-color:var(--rust)"></i>0 no</span></span>
    </div>
    <div class="cells" id="cells"></div>
  </section>

  <section class="owner" id="ownerPanel" hidden>
    <div class="map-head"><span class="kicker">Annotators (visible to you as owner)</span>
      <button class="btn" type="button" id="exportAllBtn">Export all labels (CSV)</button></div>
    <ul id="ownerList"></ul>
  </section>
</div>

<script type="application/json" id="pairs">__PAIRS_JSON__</script>
<script>
(function () {
  "use strict";
  var PAIRS = JSON.parse(document.getElementById("pairs").textContent);
  var N = PAIRS.length;
  var $ = function (id) { return document.getElementById(id); };
  var st = { idx: 0, labels: {}, mode: "local", uid: null, owner: false, others: [] };
  var db = null, user = null, downloads = null, docRef = null;
  var writing = Promise.resolve(), saveTimer = null, loadTimer = null;

  function safeGet(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }
  function safeSet(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* storage unavailable */ } }
  function localKey() { return "retention-audit:" + (st.uid || "anon"); }

  function isDone(l) { return !!l && (l.c === 0 || l.c === 1 || l.c === 2); }
  function doneCount(labels) { var n = 0; for (var i = 0; i < N; i++) if (isDone(labels[PAIRS[i].id])) n++; return n; }

  function setSave(text, state) { var el = $("saveState"); el.textContent = text; el.dataset.state = state || ""; }
  function notice(text) { var el = $("notice"); if (text) { el.textContent = text; el.hidden = false; } else { el.hidden = true; } }

  /* ---------- render ---------- */
  function render() {
    var p = PAIRS[st.idx], l = st.labels[p.id] || {};
    $("pairId").textContent = p.id;
    $("pairPos").textContent = "Pair " + (st.idx + 1) + " of " + N;
    $("summaryText").textContent = p.summary;
    $("argumentText").textContent = p.argument;
    $("pairState").textContent = isDone(l) ? "Labelled" : "Not labelled yet";
    ["2", "1", "0"].forEach(function (v) { $("opt" + v).setAttribute("aria-pressed", String(l.c === Number(v))); });
    $("distortBtn").setAttribute("aria-pressed", String(l.d === 1));
    if (document.activeElement !== $("notesBox")) $("notesBox").value = l.n || "";
    var done = doneCount(st.labels);
    $("progCount").textContent = done + " / " + N + " labelled";
    $("progFill").style.width = (100 * done / N) + "%";
    $("progBar").setAttribute("aria-valuenow", String(done));
    var cells = $("cells").children;
    for (var i = 0; i < cells.length; i++) {
      var li = st.labels[PAIRS[i].id];
      cells[i].dataset.c = isDone(li) ? String(li.c) : "";
      cells[i].setAttribute("aria-current", String(i === st.idx));
    }
    $("prevBtn").disabled = st.idx === 0;
    $("nextBtn").disabled = st.idx === N - 1;
  }

  function buildCells() {
    var frag = document.createDocumentFragment();
    PAIRS.forEach(function (p, i) {
      var b = document.createElement("button");
      b.type = "button"; b.className = "cell"; b.textContent = p.id;
      b.addEventListener("click", function () { go(i); });
      frag.appendChild(b);
    });
    $("cells").appendChild(frag);
  }

  function go(i) {
    if (i < 0 || i >= N) return;
    flushNotes(); st.idx = i; safeSet("retention-audit:idx", String(i)); render();
  }
  function nextUnlabelled() {
    for (var k = 1; k <= N; k++) { var i = (st.idx + k) % N; if (!isDone(st.labels[PAIRS[i].id])) return go(i); }
    setSave("All " + N + " labelled", "");
  }

  /* ---------- edits ---------- */
  function edit(patch) {
    var id = PAIRS[st.idx].id;
    var cur = st.labels[id] || { c: null, d: 0, n: "" };
    var next = { c: cur.c, d: cur.d || 0, n: cur.n || "", t: Date.now() };
    for (var k in patch) next[k] = patch[k];
    st.labels[id] = next;
    render(); scheduleSave(300);
  }
  var notesTimer = null;
  function flushNotes() {
    if (notesTimer) { clearTimeout(notesTimer); notesTimer = null; commitNotes(); }
  }
  function commitNotes() {
    var id = PAIRS[st.idx].id, v = $("notesBox").value.slice(0, 1000);
    var cur = st.labels[id] || { c: null, d: 0, n: "" };
    if ((cur.n || "") === v) return;
    st.labels[id] = { c: cur.c, d: cur.d || 0, n: v, t: Date.now() };
    scheduleSave(200);
  }

  /* ---------- saving ---------- */
  function scheduleSave(ms) {
    safeSet(localKey(), JSON.stringify(st.labels));
    if (st.mode !== "shared") { setSave(st.mode === "local" ? "Saved in this browser" : "Saved", ""); return; }
    setSave("Saving…", "");
    clearTimeout(saveTimer);
    saveTimer = setTimeout(function () {
      writing = writing.then(writeShared, writeShared);
    }, ms);
  }
  function writeShared() {
    var body = { items: JSON.parse(JSON.stringify(st.labels)), done: doneCount(st.labels), total: N, updatedAt: Date.now(), v: 1 };
    return docRef.set(body).then(function () { setSave("Saved", ""); }, function (e) {
      if (e && e.code === "invalid_argument") {
        st.mode = "local";
        notice("Your access to this page is view-only, so labels can't be saved for the team. They are kept in this browser; ask the owner for Contributor access, or export your labels as CSV when you finish.");
        setSave("Saved in this browser", "");
      } else if (e && e.code === "unavailable") {
        setSave("Retrying…", "error");
        setTimeout(function () { writing = writing.then(writeShared, writeShared); }, 1500 + Math.random() * 1500);
      } else {
        setSave("Not saved", "error");
        notice("Labels could not be saved (" + ((e && e.code) || "error") + "). They are kept in this browser; export them as CSV before closing.");
      }
    });
  }
  function mergeRemote(items) {
    var changed = false;
    for (var id in items) {
      var r = items[id], l = st.labels[id];
      if (!l || (r && r.t && (!l.t || r.t > l.t))) { st.labels[id] = r; changed = true; }
    }
    return changed;
  }

  /* ---------- export ---------- */
  function csvCell(v) { v = (v === null || v === undefined) ? "" : String(v); return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; }
  function toCsv(rows) { return rows.map(function (r) { return r.map(csvCell).join(","); }).join("\n") + "\n"; }
  function labelRows(annotator, labels) {
    return PAIRS.map(function (p) {
      var l = labels[p.id] || {};
      return [p.id, annotator, isDone(l) ? l.c : "", isDone(l) ? (l.d || 0) : "", l.n || "", l.t ? new Date(l.t).toISOString() : ""];
    });
  }
  function offer(filename, text) {
    if (downloads) {
      return downloads.save({ filename: filename, data: text }).then(function () { setSave("Exported", ""); }, function (e) {
        if (e && e.code === "declined") return;
        copyFallback(text);
      });
    }
    copyFallback(text);
  }
  function copyFallback(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () { notice("CSV copied to the clipboard. Paste it into a file named retention_audit_labels.csv."); },
        function () { notice("Export isn't available in this view. Open the page in a browser on a computer to export."); });
    } else {
      notice("Export isn't available in this view. Open the page in a browser on a computer to export.");
    }
  }
  var HEAD = ["pair_id", "annotator", "covered", "distorted", "notes", "labelled_at"];

  /* ---------- owner panel ---------- */
  function renderOwner() {
    if (!st.owner) return;
    $("ownerPanel").hidden = false;
    var ids = st.others.map(function (o) { return o.id; });
    var list = $("ownerList");
    var draw = function (ps) {
      list.textContent = "";
      if (!st.others.length) { var e = document.createElement("li"); e.textContent = "No labels saved yet. Share this page with your teammate as a Contributor."; list.appendChild(e); return; }
      st.others.forEach(function (o) {
        var li = document.createElement("li");
        var img = document.createElement("img"); img.alt = ""; img.src = (ps && ps[o.id] && ps[o.id].avatarUrl) || "";
        if (!img.src) img.hidden = true;
        var name = document.createElement("span");
        name.textContent = ((ps && ps[o.id] && ps[o.id].name) || "Annotator") + (o.id === st.uid ? " (you)" : "");
        var n = document.createElement("span"); n.className = "n"; n.textContent = (o.done || 0) + " / " + N;
        li.appendChild(img); li.appendChild(name); li.appendChild(n); list.appendChild(li);
      });
    };
    if (user && ids.length) { user.profiles(ids).then(draw, function () { draw(null); }); } else { draw(null); }
  }

  /* ---------- keyboard ---------- */
  document.addEventListener("keydown", function (ev) {
    var t = ev.target;
    if (t && (t.tagName === "TEXTAREA" || t.tagName === "INPUT")) { if (ev.key === "Escape") t.blur(); return; }
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    if (ev.key === "2" || ev.key === "1" || ev.key === "0") { edit({ c: Number(ev.key) }); ev.preventDefault(); }
    else if (ev.key === "d" || ev.key === "D") { var l = st.labels[PAIRS[st.idx].id] || {}; edit({ d: l.d === 1 ? 0 : 1 }); ev.preventDefault(); }
    else if (ev.key === "ArrowRight" || ev.key === "Enter") { if (t && t.tagName === "BUTTON" && ev.key === "Enter") return; go(st.idx + 1); ev.preventDefault(); }
    else if (ev.key === "ArrowLeft") { go(st.idx - 1); ev.preventDefault(); }
    else if (ev.key === "n" || ev.key === "N") { nextUnlabelled(); ev.preventDefault(); }
  });

  /* ---------- wiring ---------- */
  ["2", "1", "0"].forEach(function (v) { $("opt" + v).addEventListener("click", function () { edit({ c: Number(v) }); }); });
  $("distortBtn").addEventListener("click", function () { var l = st.labels[PAIRS[st.idx].id] || {}; edit({ d: l.d === 1 ? 0 : 1 }); });
  $("notesBox").addEventListener("input", function () { clearTimeout(notesTimer); notesTimer = setTimeout(function () { notesTimer = null; commitNotes(); }, 700); });
  $("notesBox").addEventListener("blur", flushNotes);
  $("prevBtn").addEventListener("click", function () { go(st.idx - 1); });
  $("nextBtn").addEventListener("click", function () { go(st.idx + 1); });
  $("skipBtn").addEventListener("click", nextUnlabelled);
  $("exportBtn").addEventListener("click", function () {
    flushNotes();
    offer("retention_audit_labels.csv", toCsv([HEAD].concat(labelRows(st.uid || "local", st.labels))));
  });
  $("exportAllBtn").addEventListener("click", function () {
    var rows = [HEAD];
    st.others.forEach(function (o) { rows = rows.concat(labelRows(o.id, o.items || {})); });
    offer("retention_audit_all_labels.csv", toCsv(rows));
  });

  /* ---------- boot ---------- */
  buildCells();
  var savedIdx = Number(safeGet("retention-audit:idx"));
  if (savedIdx >= 0 && savedIdx < N) st.idx = savedIdx;
  try { var loc = JSON.parse(safeGet(localKey()) || "{}"); if (loc && typeof loc === "object") st.labels = loc; } catch (e) { /* ignore */ }
  render();
  setSave("Connecting…", "");

  var c = window.claude;
  if (!c || !c.use) {
    st.mode = "local"; setSave("Saved in this browser", "");
    notice("This page isn't open inside claude.ai, so labels stay in this browser. Export them as CSV when you finish.");
    return;
  }
  Promise.all([c.use("db"), c.use("user"), c.use("downloads")]).then(function (r) {
    db = r[0]; user = r[1]; downloads = r[2];
    if (!downloads) $("exportBtn").textContent = "Copy my labels (CSV)";
    return user ? user.me() : null;
  }).then(function (me) {
    if (me && me.id) {
      st.uid = me.id; st.owner = !!me.isOwner;
      $("whoName").textContent = me.name ? "Labelling as " + me.name : "Signed in";
      $("whoImg").src = me.avatarUrl; $("whoChip").hidden = false;
      try { var mine = JSON.parse(safeGet(localKey()) || "{}"); mergeRemote(mine); } catch (e) { /* ignore */ }
    }
    if (!db || !st.uid) {
      st.mode = "local"; setSave("Saved in this browser", "");
      notice("Sign in to claude.ai to save labels for the team. Until then they stay in this browser; export them as CSV when you finish.");
      render(); return;
    }
    docRef = db.doc("labels/" + st.uid);
    loadTimer = setTimeout(function () { setSave("Can't reach storage yet", "error"); }, 10000);
    docRef.onSnapshot(function (snap) {
      var body = snap.exists ? snap.data() : null;
      if (!snap.metadata.fromCache) { clearTimeout(loadTimer); }
      var hadLocalOnly = false;
      if (body && body.items) { mergeRemote(body.items); }
      if (st.mode !== "shared") {
        st.mode = "shared"; setSave("Saved", "");
        var remoteN = body && body.items ? Object.keys(body.items).length : 0;
        if (doneCount(st.labels) > 0 && Object.keys(st.labels).length > remoteN) { hadLocalOnly = true; }
        if (hadLocalOnly) scheduleSave(50);
      }
      render();
    }, function (e) {
      clearTimeout(loadTimer);
      st.mode = "local"; setSave("Saved in this browser", "error");
      notice("Shared storage stopped responding (" + ((e && e.code) || "error") + "). Labels are kept in this browser; reload later or export them as CSV.");
    });
    if (st.owner) {
      db.collection("labels").onSnapshot(function (qs) {
        st.others = qs.docs.map(function (d) { var b = d.data() || {}; return { id: d.id, done: b.done || 0, items: b.items || {} }; });
        renderOwner();
      }, function () { /* owner list is optional */ });
      renderOwner();
    }
  });
})();
</script>
"""

if __name__ == "__main__":
    main()
