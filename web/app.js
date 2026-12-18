"use strict";
/* CSSR operator console: vanilla JS front end for server.py (no framework, no build step). */

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const pct = (v, d = 0) => (v * 100).toFixed(d) + "%";
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };

const COL = { surface: "#1a1a19", ink: "#f0efec", ink2: "#c3c2b7", muted: "#898781", grid: "#2c2c2a", axis: "#383835",
  series: ["#3987e5", "#d95926", "#199e70", "#c98500"], warn: "#fab219", pos: "#3987e5", neg: "#e66767",
  likely: "#3987e5", possible: "#86b6ef", unlikely: "#898781" };
const SCORE_NAMES = { yolo_conf: "YOLO confidence", survivor_spec: "Survivor likelihood (spec)", survivor_blind: "Survivor likelihood (blind)" };
const TYPES = ["LOW_LIGHT", "MOTION_BLUR", "NOISE_CONTRAST", "OCCLUSION"];

const level = p => p >= 0.6 ? ["LIKELY PERSON", COL.likely, "L"] : p >= 0.3 ? ["POSSIBLE PERSON", COL.possible, "P"] : ["UNLIKELY", COL.unlikely, "U"];

const state = { info: null, src: "image", files: [], fileIdx: 0, cur: null, sel: null, note: "", video: null, perfLoaded: false, howLoaded: false };
const thr = { show: 0.25, alert: 0.5, every: 15 };

/* ------------------------------------------------------------ helpers */
async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}
function toast(msg, err) {
  const t = $("#toast");
  t.textContent = msg; t.className = "toast" + (err ? " err" : ""); t.hidden = false;
  clearTimeout(toast.t); toast.t = setTimeout(() => (t.hidden = true), 3200);
}
function busy(msg) { $("#busy").hidden = !msg; if (msg) $("#busy-msg").textContent = msg; }
function showError(msg) { const e = $("#error"); e.hidden = !msg; e.textContent = msg || ""; }
function plot(el, data, layout, extra) {
  if (typeof Plotly === "undefined") { el.innerHTML = '<p class="muted" style="padding:12px">Charts need the Plotly script (internet access).</p>'; return; }
  const L = Object.assign({
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", autosize: true,
    font: { family: "system-ui, -apple-system, Segoe UI, sans-serif", color: COL.ink2, size: 12 },
    margin: { l: 48, r: 14, t: 10, b: 42 }, showlegend: false,
    legend: { orientation: "h", y: 1.12, x: 0, font: { color: COL.ink2 } },
    hoverlabel: { bgcolor: "#0d0d0d", bordercolor: COL.axis, font: { color: COL.ink } },
    xaxis: { gridcolor: COL.grid, linecolor: COL.axis, zerolinecolor: COL.axis, tickfont: { color: COL.muted }, automargin: true },
    yaxis: { gridcolor: COL.grid, linecolor: COL.axis, zerolinecolor: COL.axis, tickfont: { color: COL.muted }, automargin: true },
  }, layout);
  for (const ax of ["xaxis", "yaxis"]) L[ax] = Object.assign({ gridcolor: COL.grid, linecolor: COL.axis, zerolinecolor: COL.axis, tickfont: { color: COL.muted }, automargin: true }, (layout || {})[ax]);
  return Plotly.react(el, data, L, Object.assign({ responsive: true, displaylogo: false, displayModeBar: false }, extra));
}
const vline = (x, color, dash, text) => ({ type: "line", x0: x, x1: x, yref: "paper", y0: 0, y1: 1, line: { color, width: 2, dash } });

/* ------------------------------------------------------------ navigation */
function setView(v) {
  $$("#nav button").forEach(b => b.classList.toggle("on", b.dataset.view === v));
  for (const id of ["live", "perf", "how"]) $("#view-" + id).hidden = id !== v;
  $("#side").hidden = v !== "live";
  $(".shell").style.gridTemplateColumns = v === "live" ? "" : "minmax(0,1fr)";
  if (v === "perf" && !state.perfLoaded) loadPerf();
  if (v === "how" && !state.howLoaded) loadWeights();
  if (v !== "live") stopCamera();
  history.replaceState(null, "", "#" + v);
  requestAnimationFrame(() => $$("#view-" + v + " .js-plotly-plot").forEach(p => Plotly.Plots.resize(p)));
  window.scrollTo({ top: 0 });
}

/* ------------------------------------------------------------ sidebar */
async function loadInfo() {
  try {
    state.info = await api("/api/info");
    $("#sys-det").textContent = state.info.detector;
    $("#sys-rel").textContent = state.info.reliability ? "reliability classifier (blind)" : "YOLO confidence (reliability model not found)";
  } catch (e) { $("#sys-det").textContent = "unavailable: " + e.message; }
}
async function loadAlerts() {
  try {
    const rows = await api("/api/alerts");
    $("#alertlog").innerHTML = rows.length ? rows.map(r => `<div class="a"><b>${esc(String(r.time).slice(11))}</b> · ${pct(r.person_likelihood)}<br>
      <span class="muted">${esc(r.source)}${r.operator_note ? " · " + esc(r.operator_note) : ""}</span></div>`).join("")
      : '<p class="muted">No alerts yet.</p>';
  } catch (_) {}
}
function bindSidebar() {
  const sync = () => {
    thr.show = +$("#show").value; thr.alert = +$("#alert").value;
    $("#o-show").textContent = pct(thr.show); $("#o-alert").textContent = pct(thr.alert);
  };
  let raf = 0;
  for (const id of ["show", "alert"]) $("#" + id).addEventListener("input", () => {
    sync();
    cancelAnimationFrame(raf); raf = requestAnimationFrame(() => { if (state.cur) refresh(); drawTimelineLine(); });
  });
  $("#every").addEventListener("change", e => { thr.every = clamp(+e.target.value || 15, 1, 300); });
  // collapsed by default on small screens so the result is above the fold
  if (matchMedia("(max-width: 1100px)").matches) $("#settings").open = false;
}

/* ------------------------------------------------------------ sources */
function setSource(s) {
  state.src = s;
  $$("#srcseg button").forEach(b => b.classList.toggle("on", b.dataset.src === s));
  for (const k of ["image", "video", "camera"]) $("#src-" + k).hidden = k !== s;
  if (s !== "camera") stopCamera();
  showError("");
}
function wireDrop(label, input, onFiles) {
  input.addEventListener("change", () => input.files.length && onFiles([...input.files]));
  label.addEventListener("dragover", e => { e.preventDefault(); label.classList.add("over"); });
  label.addEventListener("dragleave", () => label.classList.remove("over"));
  label.addEventListener("drop", e => { e.preventDefault(); label.classList.remove("over"); if (e.dataTransfer.files.length) onFiles([...e.dataTransfer.files]); });
}

async function analyseBlob(blob, name, imgUrl) {
  showError(""); busy("Analysing image…");
  try {
    const fd = new FormData(); fd.append("file", blob, name);
    const data = await api("/api/analyse", { method: "POST", body: fd });
    setResult(data, imgUrl || URL.createObjectURL(blob), name);
  } catch (e) { showError("Analysis failed: " + e.message); }
  finally { busy(""); }
}

function onImages(files) {
  state.files = files.filter(f => /^image\//.test(f.type));
  if (!state.files.length) return showError("Please choose JPG or PNG images.");
  state.fileIdx = 0;
  const th = $("#thumbs");
  th.hidden = state.files.length < 2;
  th.innerHTML = "";
  state.files.forEach((f, i) => {
    const b = document.createElement("button");
    b.title = f.name; b.innerHTML = `<img alt="${esc(f.name)}" src="${URL.createObjectURL(f)}">`;
    b.onclick = () => selectImage(i);
    th.appendChild(b);
  });
  selectImage(0);
}
function selectImage(i) {
  state.fileIdx = i;
  $$("#thumbs button").forEach((b, j) => b.classList.toggle("on", i === j));
  analyseBlob(state.files[i], state.files[i].name);
}

async function onVideo(files) {
  const f = files[0];
  showError(""); busy(`Analysing video (every ${thr.every} frames)… this can take a while`);
  try {
    const fd = new FormData(); fd.append("file", f, f.name); fd.append("every", thr.every); fd.append("show", thr.show);
    state.video = await api("/api/video", { method: "POST", body: fd });
    const fr = state.video.frames, best = fr.reduce((m, x, i) => (x.p > fr[m].p ? i : m), 0);
    $("#vidpanel").hidden = false;
    const sl = $("#frame"); sl.max = fr.length - 1; sl.value = best;
    drawTimeline(); await showFrame(best);
  } catch (e) { showError("Video failed: " + e.message); }
  finally { busy(""); }
}
function drawTimeline() {
  const fr = state.video.frames, i = +$("#frame").value;
  plot($("#timeline"), [
    { x: fr.map(f => f.t), y: fr.map(f => f.p), mode: "lines", line: { color: COL.series[0], width: 2 }, hovertemplate: "t = %{x:.1f}s<br>likelihood %{y:.1%}<extra></extra>" },
    { x: [fr[i].t], y: [fr[i].p], mode: "markers", marker: { size: 12, color: "#fff", line: { color: COL.series[0], width: 3 } }, hoverinfo: "skip" },
  ], { height: 220, xaxis: { title: "time (s)" }, yaxis: { title: "person likelihood", range: [0, 1] },
       shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: thr.alert, y1: thr.alert, line: { color: COL.warn, width: 2, dash: "dash" } }] });
}
function drawTimelineLine() {
  const el = $("#timeline");
  if (state.video && !$("#vidpanel").hidden && typeof Plotly !== "undefined" && el.data)
    Plotly.relayout(el, { shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: thr.alert, y1: thr.alert, line: { color: COL.warn, width: 2, dash: "dash" } }] });
}
async function showFrame(i) {
  const v = state.video, f = v.frames[i];
  $("#o-frame").textContent = f.t.toFixed(1) + " s";
  drawTimeline();
  try {
    const data = await api(`/api/video/${v.id}/frame/${i}`);
    setResult(data, `/api/video/${v.id}/frame/${i}.jpg`, `${v.name}@${f.t.toFixed(1)}s`);
  } catch (e) { showError(e.message); }
}

let stream = null;
function stopCamera() {
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  const v = $("#cam"); v.srcObject = null; $("#cam-shot").disabled = true; $("#cam-start").textContent = "Start camera";
}
async function toggleCamera() {
  if (stream) return stopCamera();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
    const v = $("#cam"); v.srcObject = stream; await v.play();
    $("#cam-shot").disabled = false; $("#cam-start").textContent = "Stop camera"; $("#cam-msg").textContent = "";
  } catch (e) {
    $("#cam-msg").textContent = "Camera unavailable: " + e.message + (location.protocol === "http:" && location.hostname !== "localhost" ? " (browsers only allow cameras on https or localhost)" : "");
  }
}
function takePicture() {
  const v = $("#cam"), c = document.createElement("canvas");
  c.width = v.videoWidth; c.height = v.videoHeight; c.getContext("2d").drawImage(v, 0, 0);
  c.toBlob(b => analyseBlob(b, "camera.jpg"), "image/jpeg", 0.92);
}

/* ------------------------------------------------------------ result */
function setResult(data, url, source) {
  state.cur = { d: data, url, source }; state.sel = null;
  renderResult();
}

function renderResult() {
  const { d, url, source } = state.cur;
  const hasRel = !!state.info?.reliability;
  $("#result").innerHTML = `
    <div class="view">
      <div class="pipe" id="pipe"></div>
      <div class="kpis" id="kpis"></div>
      <div class="grid">
        <div class="stack">
          <div class="card"><div id="viewer-host"></div>
            <p class="hint">Scroll, pinch or drag to zoom into small people · tap a box for its numbers · double-click to reset</p></div>
          <div id="alertzone"></div>
        </div>
        <div class="stack">
          <div class="card"><h3>Candidate likelihood distribution (log scale)</h3><div class="chart" id="c-hist" style="height:240px"></div></div>
          <div class="card"><h3>Re-ranking: confidence → person likelihood</h3><div class="chart" id="c-scatter" style="height:260px"></div></div>
          ${d.quality_z ? '<div class="card"><h3>Image conditions</h3><div class="chart" id="c-quality" style="height:180px;min-height:0"></div></div>' : ""}
          ${d.gps ? `<div class="card"><h3>Location</h3><iframe title="Map" loading="lazy" style="width:100%;height:240px;border:0;border-radius:8px"
              src="https://www.openstreetmap.org/export/embed.html?bbox=${d.gps[1] - 0.002},${d.gps[0] - 0.001},${d.gps[1] + 0.002},${d.gps[0] + 0.001}&layer=mapnik&marker=${d.gps[0]},${d.gps[1]}"></iframe>
              <p class="hint">GPS ${d.gps[0].toFixed(6)}, ${d.gps[1].toFixed(6)}</p></div>` : ""}
        </div>
      </div>
      ${hasRel ? `<div class="card explain"><div><h3>Explain candidate</h3><select id="pick" aria-label="Candidate"></select>
          <p class="hint" id="why"></p></div><div class="chart" id="c-contrib" style="height:300px"></div></div>` : ""}
      <details class="more"><summary>All candidates (table)</summary>
        <div class="tablewrap"><table id="cand-table"></table></div></details>
    </div>`;
  mountViewer($("#viewer-host"), url, d);
  drawStatic();
  refresh();
}

function drawStatic() {
  const { d } = state.cur;
  // histogram
  const bins = new Array(40).fill(0);
  d.scores.forEach(s => bins[Math.min(39, Math.floor(s * 40))]++);
  plot($("#c-hist"), [{ type: "bar", x: bins.map((_, i) => (i + 0.5) / 40), y: bins.map(v => v || null), marker: { color: COL.series[0] },
    hovertemplate: "likelihood %{x:.2f}<br>%{y} candidates<extra></extra>" }],
    { height: 240, bargap: 0.05, xaxis: { title: "person likelihood", range: [0, 1] }, yaxis: { title: "candidates", type: "log" }, shapes: histShapes() });
  // scatter
  const top = d.candidates.slice(0, 300);
  plot($("#c-scatter"), [
    { type: "scatter", mode: "markers", x: top.map(c => c.conf), y: top.map(c => c.S), text: top.map(c => c.id),
      marker: { size: 8, opacity: 0.85, color: top.map(c => level(c.S)[1]), line: { color: COL.surface, width: 1 } },
      hovertemplate: "#%{text}<br>YOLO %{x:.1%} → person %{y:.1%}<extra></extra>" },
    { type: "scatter", mode: "lines", x: [0, 1], y: [0, 1], line: { color: COL.muted, width: 1, dash: "dot" }, hoverinfo: "skip" }],
    { height: 260, xaxis: { title: "YOLO confidence", range: [0, 1] }, yaxis: { title: "person likelihood", range: [0, 1] } });
  // quality
  if (d.quality_z && $("#c-quality")) {
    const n = Object.keys(d.quality_z), z = n.map(k => d.quality_z[k]), lim = Math.max(3, Math.ceil(Math.max(...z.map(Math.abs))));
    plot($("#c-quality"), [{ type: "bar", orientation: "h", x: z, y: n, marker: { color: z.map(v => (v >= 0 ? COL.pos : COL.neg)) },
      customdata: n.map(k => d.quality[k]), hovertemplate: "%{y}: %{customdata:.3f}<br>%{x:+.1f} σ from test-set average<extra></extra>" }],
      { height: 180, xaxis: { title: "σ from test-set average", range: [-lim, lim] }, margin: { l: 80, r: 14, t: 6, b: 40 } });
  }
}
const histShapes = () => [vline(thr.show, COL.ink2, "dot"), vline(thr.alert, COL.warn, "dash")];

const shownCands = () => state.cur.d.candidates.filter(c => c.S >= thr.show);

function refresh() {
  if (!state.cur) return;
  const { d, source } = state.cur;
  const shown = shownCands(), p = d.frame_p, [label, colour, cls] = level(p), t = d.timing;
  const M = state.info?.settings || {};
  $("#pipe").innerHTML = [["Input", "image / video / camera"], ["Detector", `${(state.info?.detector || "").split(" · ")[0]} @ ${M.imgsz}px`],
    ["Candidates", `${d.n} @ conf ≥ ${M.conf}`], ["Reliability", state.info?.reliability ? "logistic regression" : "off (YOLO conf)"],
    ["Person likelihood", pct(p)], ["Latency", `${(t.detector + t.reliability).toFixed(0)} ms`], ["Decision", "operator"]]
    .map(([a, b]) => `<div class="stage"><div class="t">${esc(a)}</div><div class="v">${esc(b)}</div></div>`).join('<div class="arrow">→</div>');
  $("#kpis").innerHTML = `
    <div class="kpi" title="How likely the strongest detection is a real person. It cannot assess injury or risk, or tell whether someone is alive."><div class="t">Person likelihood (top)</div><div class="v">${pct(p, 1)}</div></div>
    <div class="kpi flag"><div class="t">Assessment</div><span class="tag ${cls}" style="margin-top:8px">● ${label}</span></div>
    <div class="kpi"><div class="t">Candidates shown</div><div class="v">${shown.length} / ${d.n}</div></div>
    <div class="kpi"><div class="t">Detector</div><div class="v">${t.detector.toFixed(0)} ms</div><small>pre ${t.pre.toFixed(1)} · inf ${t.inf.toFixed(1)} · post ${t.post.toFixed(1)}</small></div>
    <div class="kpi"><div class="t">Reliability model</div><div class="v">${t.reliability.toFixed(1)} ms</div></div>`;
  state.view?.draw();
  if ($("#c-hist")?.data) Plotly.relayout($("#c-hist"), { shapes: histShapes() });

  // alert zone
  const az = $("#alertzone");
  if (p >= thr.alert) {
    if (!$("#note", az)) {
      az.innerHTML = `<div class="alertbox"><p><b>⚠ Person detected</b> · likelihood <span id="az-p"></span> · <span id="az-n"></span> candidate(s). Injury status is unknown: this system cannot assess injuries. Operator must verify before dispatch.</p>
        <div class="row"><input class="note" id="note" aria-label="Operator note" placeholder="e.g. person visible under slab, NE corner">
        <button class="btn primary" id="confirm">Confirm &amp; send alert</button></div></div>`;
      $("#note").value = state.note;
      $("#note").oninput = e => (state.note = e.target.value);
      $("#confirm").onclick = confirmAlert;
    }
    $("#az-p").textContent = pct(p); $("#az-n").textContent = shown.length;
  } else {
    az.innerHTML = `<div class="infobox">No likely person found at the current alert threshold. This does not prove nobody is there: the model was trained on drone-height views and can miss close-up people, people out of view and buried people.</div>`;
  }

  // candidate picker + table
  const pick = $("#pick");
  if (pick) {
    const list = shown.slice(0, 150);
    if (state.sel == null || !list.some(c => c.id === state.sel)) state.sel = list[0]?.id ?? null;
    pick.innerHTML = list.map(c => `<option value="${c.id}">#${c.id} · ${pct(c.S)} (YOLO ${pct(c.conf)})</option>`).join("") || "<option>No candidates shown</option>";
    if (state.sel != null) pick.value = state.sel;
    pick.onchange = () => select(+pick.value, true);
    drawContrib();
  }
  $("#cand-table").innerHTML = `<tr><th>#</th><th>Likelihood</th><th>YOLO</th><th>x</th><th>y</th><th>w</th><th>h</th></tr>` +
    d.candidates.slice(0, 200).map(c => `<tr class="click${c.id === state.sel ? " sel" : ""}" data-id="${c.id}"><td>${c.id}</td><td>${c.S.toFixed(3)}</td><td>${c.conf.toFixed(3)}</td>
      <td>${Math.round(c.x1)}</td><td>${Math.round(c.y1)}</td><td>${Math.round(c.x2 - c.x1)}</td><td>${Math.round(c.y2 - c.y1)}</td></tr>`).join("");
  $$("#cand-table tr.click").forEach(r => (r.onclick = () => select(+r.dataset.id, true)));
}

function select(id, zoom) {
  state.sel = id;
  const pick = $("#pick"); if (pick && [...pick.options].some(o => +o.value === id)) pick.value = id;
  $$("#cand-table tr.click").forEach(r => r.classList.toggle("sel", +r.dataset.id === id));
  state.view?.draw();
  drawContrib();
  if (zoom) state.view?.focus(state.cur.d.candidates.find(c => c.id === id));
}
function drawContrib() {
  const el = $("#c-contrib"); if (!el) return;
  const c = state.cur.d.candidates.find(c => c.id === state.sel);
  if (!c?.contrib) { el.innerHTML = ""; $("#why").textContent = ""; return; }
  $("#why").innerHTML = `<b>Why #${c.id}?</b> The bars show how each feature pushed the reliability model towards <i>person</i> (blue) or <i>false alarm</i> (red), in log-odds.`;
  const e = Object.entries(c.contrib).sort((a, b) => a[1] - b[1]);
  plot(el, [{ type: "bar", orientation: "h", x: e.map(v => v[1]), y: e.map(v => v[0].replaceAll("_", " ")),
    marker: { color: e.map(v => (v[1] >= 0 ? COL.pos : COL.neg)) }, hovertemplate: "%{y}: %{x:+.2f} log-odds<extra></extra>" }],
    { height: 300, xaxis: { title: "contribution to log-odds" }, margin: { l: 110, r: 14, t: 6, b: 44 } });
}
async function confirmAlert() {
  const { d, source } = state.cur, btn = $("#confirm");
  btn.disabled = true;
  try {
    await api("/api/alerts", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({
      source, person_likelihood: d.frame_p, candidates_shown: shownCands().length, lat: d.gps?.[0] ?? null, lon: d.gps?.[1] ?? null, note: state.note }) });
    toast("Alert logged to alerts.csv"); state.note = ""; $("#note").value = ""; loadAlerts();
  } catch (e) { toast("Could not log alert: " + e.message, true); }
  btn.disabled = false;
}

/* ------------------------------------------------------------ zoomable viewer */
function mountViewer(host, url, d) {
  const W = d.width, H = d.height;
  host.innerHTML = `<div class="viewer" id="viewer"><div class="vstage"><img alt="Analysed image" src="${esc(url)}"><svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"></svg></div>
    <div class="vtools"><button aria-label="Zoom in" data-z="1.6">+</button><button aria-label="Zoom out" data-z="0.625">−</button><button aria-label="Reset zoom" data-z="0">⤢</button></div>
    <div class="tip" hidden></div></div>`;
  const vw_ = $(".viewer", host), stage = $(".vstage", host), svg = $("svg", host), tip = $(".tip", host);
  let s = 1, tx = 0, ty = 0, vw = 0, vh = 0, bw = 0, bh = 0, k = 1;
  const pointers = new Map(); let moved = 0, downTarget = null, lastDist = 0;

  function layout() {
    vw = host.clientWidth; vh = Math.min(vw * H / W, innerHeight * 0.78);
    vw_.style.height = vh + "px"; k = Math.min(vw / W, vh / H); bw = W * k; bh = H * k;
    stage.style.width = bw + "px"; stage.style.height = bh + "px"; apply();
  }
  function apply() {
    const sw = bw * s, sh = bh * s;
    tx = sw <= vw ? (vw - sw) / 2 : clamp(tx, vw - sw, 0);
    ty = sh <= vh ? (vh - sh) / 2 : clamp(ty, vh - sh, 0);
    stage.style.transform = `translate(${tx}px,${ty}px) scale(${s})`;
  }
  function zoomAt(f, px, py) {
    const ns = clamp(s * f, 1, 40); if (ns === s) return;
    tx = px - (px - tx) * ns / s; ty = py - (py - ty) * ns / s; s = ns; apply();
  }
  const local = e => { const r = vw_.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };

  vw_.addEventListener("wheel", e => { e.preventDefault(); const [x, y] = local(e); zoomAt(e.deltaY < 0 ? 1.2 : 1 / 1.2, x, y); }, { passive: false });
  vw_.addEventListener("dblclick", () => { s = 1; apply(); });
  $$(".vtools button", host).forEach(b => b.addEventListener("click", () => { const z = +b.dataset.z; if (!z) { s = 1; apply(); } else zoomAt(z, vw / 2, vh / 2); }));
  vw_.addEventListener("pointerdown", e => {
    if (e.target.closest(".vtools")) return;
    pointers.set(e.pointerId, [e.clientX, e.clientY]); moved = 0; downTarget = e.target; lastDist = 0; tip.hidden = true;
  });
  vw_.addEventListener("pointermove", e => {
    if (!pointers.has(e.pointerId)) {            // hover (mouse): show a tooltip over a box
      const id = e.target.dataset?.id;
      if (e.pointerType === "mouse" && id != null) showTip(+id, e); else tip.hidden = true;
      return;
    }
    const prev = pointers.get(e.pointerId); pointers.set(e.pointerId, [e.clientX, e.clientY]);
    if (pointers.size === 2) {                   // pinch
      const [a, b] = [...pointers.values()], dist = Math.hypot(a[0] - b[0], a[1] - b[1]);
      const r = vw_.getBoundingClientRect();
      if (lastDist) zoomAt(dist / lastDist, (a[0] + b[0]) / 2 - r.left, (a[1] + b[1]) / 2 - r.top);
      lastDist = dist; moved = 99; return;
    }
    const dx = e.clientX - prev[0], dy = e.clientY - prev[1]; moved += Math.abs(dx) + Math.abs(dy);
    if (moved > 6) { vw_.classList.add("drag"); tx += dx; ty += dy; apply(); }
  });
  const up = e => {
    if (!pointers.has(e.pointerId)) return;
    pointers.delete(e.pointerId); vw_.classList.remove("drag"); lastDist = 0;
    if (moved <= 6 && downTarget?.dataset?.id != null) { select(+downTarget.dataset.id, false); if (e.pointerType !== "mouse") showTip(+downTarget.dataset.id, e); }
    else if (moved <= 6 && e.pointerType !== "mouse") tip.hidden = true;
  };
  vw_.addEventListener("pointerup", up); vw_.addEventListener("pointercancel", up);
  vw_.addEventListener("pointerleave", e => { if (e.pointerType === "mouse") tip.hidden = true; });

  function showTip(id, e) {
    const c = d.candidates.find(c => c.id === id); if (!c) return;
    const [x, y] = local(e), [lab] = level(c.S);
    tip.innerHTML = `<b>#${c.id}</b> · ${lab}<br>person likelihood ${pct(c.S, 1)}<br>YOLO confidence ${pct(c.conf, 1)}<br>box ${Math.round(c.x2 - c.x1)} × ${Math.round(c.y2 - c.y1)} px`;
    tip.hidden = false;
    tip.style.left = clamp(x + 14, 4, vw - tip.offsetWidth - 4) + "px"; tip.style.top = clamp(y + 14, 4, vh - tip.offsetHeight - 4) + "px";
  }

  function draw() {
    const fs = Math.max(10, W / 70), cs = shownCands();
    svg.innerHTML = cs.map(c => `<rect data-id="${c.id}" class="${c.id === state.sel ? "sel" : ""}" x="${c.x1}" y="${c.y1}" width="${c.x2 - c.x1}" height="${c.y2 - c.y1}" stroke="${level(c.S)[1]}"/>`).join("") +
      (cs.length <= 60 ? cs.map(c => `<text x="${(c.x1 + c.x2) / 2}" y="${c.y1 - fs * 0.3}" font-size="${fs}" text-anchor="middle">${pct(c.S)}</text>`).join("") : "");
  }
  function focus(c) {
    if (!c) return;
    const bwid = (c.x2 - c.x1) * k, bhei = (c.y2 - c.y1) * k;
    s = clamp(Math.min(vw / (bwid * 5), vh / (bhei * 5)), 1, 12);
    tx = vw / 2 - ((c.x1 + c.x2) / 2) * k * s; ty = vh / 2 - ((c.y1 + c.y2) / 2) * k * s; apply();
  }
  state.view = { draw, focus };
  const img = $("img", host);
  new ResizeObserver(layout).observe(host);
  img.addEventListener("load", layout); layout();
}

/* ------------------------------------------------------------ performance */
async function loadPerf() {
  const box = $("#perf");
  try {
    const P = await api("/api/performance");
    state.perfLoaded = true; state.P = P;
    if (!P.eval && !P.metrics) { box.innerHTML = '<div class="infobox">Put the Kaggle outputs next to server.py to see the dashboard: <code>results/*.csv</code> and <code>rel/</code>.</div>'; return; }
    box.innerHTML = `${P.eval ? '<h2>Detector robustness</h2><div class="ctrls"><div class="card" id="ev-ctrl"></div><div><div class="multi" id="ev-multi"></div></div></div><div class="card"><h3 id="ba-title"></h3><div class="chart" id="ev-ba" style="height:320px"></div>' +
      '<p class="hint">C2A here includes test images whose backgrounds also appear in training. On the 75 images with unseen backgrounds, mAP50 is 0.823 (trained) vs 0.207 (COCO). VisDrone validation images also selected the best epoch, so VisDrone and degraded scores may be slightly optimistic.</p></div><details class="more"><summary>Evaluation table</summary><div class="tablewrap"><table id="ev-table"></table></div></details>' : ""}
      ${P.metrics ? '<h2 style="margin-top:28px">Reliability classifier vs plain YOLO confidence</h2><div class="finding">Finding: the reliability classifier did not meaningfully improve precision at high recall. Its ranking is almost the same as YOLO confidence. A missing bar means that recall was never reached.</div><div class="ctrls"><div class="card" id="rel-ctrl"></div><div class="card"><div class="chart" id="rel-chart" style="height:360px"></div></div></div>' : ""}
      ${P.operating ? '<h2 style="margin-top:28px">Operating point explorer</h2><p class="muted">Choose a test set and a threshold: see how many people are found and how many alarms are false.</p><div class="ctrls"><div class="card" id="op-ctrl"></div><div class="card"><div class="chart" id="op-chart" style="height:420px"></div></div></div><div class="kpis" id="op-kpis"></div>' : ""}`;
    if (P.eval) initEval(P.eval);
    if (P.metrics) initRel(P.metrics);
    if (P.operating) initOperating(P.test_sets);
  } catch (e) { box.innerHTML = `<div class="error">${esc(e.message)}</div>`; }
}

function initEval(ev) {
  const models = [...new Set(ev.map(r => r.model))];
  const metrics = ["R@conf0.10", "R_max", "R@conf0.05", "R@conf0.25", "mAP50", "P@R80"].filter(m => m in ev[0]);
  const idx = {}; ev.forEach(r => (idx[r.model + "|" + r.test_set] = r));
  let metric = metrics[0], chosen = models.slice(0, 3);
  $("#ev-ctrl").innerHTML = `<label class="field">Metric<select id="ev-metric">${metrics.map(m => `<option>${esc(m)}</option>`).join("")}</select></label>
    <div class="t muted" style="font-size:12px">Models (max 3)</div><div class="checks" id="ev-models">${models.map((m, i) =>
      `<label><input type="checkbox" value="${esc(m)}" ${i < 3 ? "checked" : ""}> <span style="color:${COL.series[i % 4]}">●</span> ${esc(m)}</label>`).join("")}</div>
    <p class="hint">R@conf0.10 = share of people found when every detection ≥ 10 % confidence is kept.</p>`;
  const get = (m, ts) => idx[m + "|" + ts]?.[metric] ?? null;
  function draw() {
    $("#ev-multi").innerHTML = chosen.map((m, i) => `<div class="card"><h3>${esc(m)}</h3><div class="chart" id="ev-m${i}" style="height:320px"></div></div>`).join("");
    chosen.forEach((m, i) => plot($(`#ev-m${i}`), TYPES.map((t, j) => ({
      type: "scatter", mode: "lines+markers", name: t.replace("_", " ").toLowerCase(), line: { color: COL.series[j], width: 2 }, marker: { size: 8 },
      x: [0, 1, 2, 3, 4], y: [get(m, "visdrone_clean"), ...[1, 2, 3, 4].map(l => get(m, `visdrone_${t}_L${l}`))],
      hovertemplate: `${t.toLowerCase()} L%{x}: %{y:.3f}<extra></extra>` })),
      { height: 320, showlegend: true, hovermode: "x unified", xaxis: { title: "degradation level (0 = clean)", tickvals: [0, 1, 2, 3, 4] }, yaxis: { title: metric, range: [0, 1] } }));
    const sets = ["visdrone_clean", "sard", "uavsar", "c2a"];
    $("#ba-title").textContent = `Before vs after training · ${metric}`;
    plot($("#ev-ba"), chosen.map((m, i) => ({ type: "bar", name: m, x: sets, y: sets.map(s => get(m, s)), marker: { color: COL.series[i] },
      hovertemplate: "%{x}: %{y:.3f}<extra>" + esc(m) + "</extra>" })), { height: 320, barmode: "group", showlegend: true, yaxis: { title: metric, range: [0, 1] } });
    const rows = ev.filter(r => chosen.includes(r.model)), cols = Object.keys(ev[0]);
    $("#ev-table").innerHTML = `<tr>${cols.map(c => `<th>${esc(c)}</th>`).join("")}</tr>` +
      rows.map(r => `<tr>${cols.map(c => `<td>${typeof r[c] === "number" ? +r[c].toFixed(3) : esc(r[c] ?? "")}</td>`).join("")}</tr>`).join("");
  }
  $("#ev-metric").onchange = e => { metric = e.target.value; draw(); };
  $("#ev-models").onchange = () => {
    chosen = $$("#ev-models input:checked").map(i => i.value);
    $$("#ev-models input:not(:checked)").forEach(i => (i.disabled = chosen.length >= 3));
    $$("#ev-models input").forEach(i => i.checked && (i.disabled = false));
    draw();
  };
  draw();
}

function initRel(met) {
  const sets = [...new Set(met.map(r => r.test_set))], targets = ["P@R50", "P@R70", "P@R80", "P@R90", "AP"].filter(m => m in met[0]);
  const def = ["ALL", "ALL_visdrone_degraded", "ALL_visdrone_L3_L4", "visdrone_clean", "sard", "uavsar", "c2a"].filter(s => sets.includes(s));
  $("#rel-ctrl").innerHTML = `<label class="field">Precision at recall<select id="rel-t">${targets.map(t => `<option>${t}</option>`).join("")}</select></label>
    <div class="muted" style="font-size:12px">Test sets</div><div class="checks" id="rel-sets">${sets.map(s => `<label><input type="checkbox" value="${esc(s)}" ${def.includes(s) ? "checked" : ""}> ${esc(s)}</label>`).join("")}</div>`;
  function draw() {
    const t = $("#rel-t").value, show = $$("#rel-sets input:checked").map(i => i.value);
    plot($("#rel-chart"), Object.keys(SCORE_NAMES).map((sn, i) => ({ type: "bar", name: SCORE_NAMES[sn], x: show,
      y: show.map(s => met.find(r => r.score === sn && r.test_set === s)?.[t] ?? null), marker: { color: COL.series[i] },
      hovertemplate: "%{x}: %{y:.3f}<extra>" + SCORE_NAMES[sn] + "</extra>" })),
      { height: 360, barmode: "group", showlegend: true, yaxis: { title: t + ": higher = fewer false alarms", range: [0, 1] } });
  }
  $("#rel-t").onchange = draw; $("#rel-sets").onchange = draw; draw();
}

function initOperating(sets) {
  $("#op-ctrl").innerHTML = `<label class="field">Test set<select id="op-ts">${["ALL", ...sets].map(s => `<option>${esc(s)}</option>`).join("")}</select></label>
    <div class="muted" style="font-size:12px">Rank detections by</div><div class="checks" id="op-score">
      <label><input type="radio" name="sc" value="S_blind" checked> Survivor likelihood (blind)</label>
      <label><input type="radio" name="sc" value="S_spec"> Survivor likelihood (spec)</label>
      <label><input type="radio" name="sc" value="conf"> YOLO confidence</label></div>
    <label class="slider" style="margin-top:12px">Threshold <output id="op-o">0.30</output><input type="range" id="op-thr" min="0" max="1" step="0.01" value="0.3"></label>`;
  let curves = null, curveTs = null;
  const names = { conf: "YOLO confidence", S_spec: "Survivor (spec)", S_blind: "Survivor (blind)" };
  async function draw() {
    const ts = $("#op-ts").value, sc = $("#op-score input:checked").value, th = +$("#op-thr").value;
    $("#op-o").textContent = th.toFixed(2);
    try {
      if (curveTs !== ts) { curves = await api("/api/pr?test_set=" + encodeURIComponent(ts)); curveTs = ts; }
      const o = await api(`/api/operating?test_set=${encodeURIComponent(ts)}&score=${sc}&thr=${th}`);
      plot($("#op-chart"), [...["conf", "S_spec", "S_blind"].map((c, i) => ({ type: "scatter", mode: "lines", name: names[c], x: curves[c].recall, y: curves[c].precision,
        line: { color: COL.series[i], width: 2 }, hovertemplate: "recall %{x:.3f}<br>precision %{y:.3f}<extra></extra>" })),
        { type: "scatter", mode: "markers", name: "operating point", x: [o.recall], y: [o.precision], marker: { size: 14, color: COL.ink, symbol: "x", line: { width: 2, color: COL.surface } },
          hovertemplate: `threshold ${th.toFixed(2)}<br>recall %{x:.3f}<br>precision %{y:.3f}<extra></extra>` }],
        { height: 420, showlegend: true, xaxis: { title: "recall (share of people found)", range: [0, 1] }, yaxis: { title: "precision (share of alarms that are real)", range: [0, 1] } });
      const f = n => n.toLocaleString();
      $("#op-kpis").innerHTML = `<div class="kpi"><div class="t">People found</div><div class="v">${f(o.found)} / ${f(o.n_gt)}</div><small>${pct(o.recall, 1)} recall</small></div>
        <div class="kpi"><div class="t">People missed</div><div class="v">${f(o.n_gt - o.found)}</div></div>
        <div class="kpi"><div class="t">False alarms</div><div class="v">${f(o.alarms - o.found)}</div><small>${((o.alarms - o.found) / Math.max(o.n_img, 1)).toFixed(1)} per image</small></div>
        <div class="kpi"><div class="t">Precision</div><div class="v">${pct(o.precision, 1)}</div></div>`;
    } catch (e) { $("#op-kpis").innerHTML = `<div class="error">${esc(e.message)}</div>`; }
  }
  const d = debounce(draw, 120);
  $("#op-thr").oninput = d; $("#op-ts").onchange = draw; $("#op-score").onchange = draw; draw();
}

async function loadWeights() {
  state.howLoaded = true;
  const i = state.info || await api("/api/info").catch(() => null);
  if (!i?.reliability) { $("#weights").remove(); return; }
  const e = i.features.map((f, j) => [f.replaceAll("_", " "), i.coef[j]]).sort((a, b) => a[1] - b[1]);
  $("#weights").innerHTML = "";
  plot($("#weights"), [{ type: "bar", orientation: "h", x: e.map(v => v[1]), y: e.map(v => v[0]), marker: { color: e.map(v => (v[1] >= 0 ? COL.pos : COL.neg)) },
    hovertemplate: "%{y}: %{x:+.3f}<extra></extra>" }],
    { height: 420, title: { text: "What the reliability model learned", font: { size: 14, color: COL.ink }, x: 0 }, margin: { l: 130, r: 14, t: 40, b: 50 },
      xaxis: { title: "standardised weight (blue = raises likelihood, red = lowers it)" } });
}

/* ------------------------------------------------------------ boot */
document.addEventListener("DOMContentLoaded", () => {
  bindSidebar();
  $("#nav").addEventListener("click", e => { const b = e.target.closest("button"); if (b) setView(b.dataset.view); });
  $("#srcseg").addEventListener("click", e => { const b = e.target.closest("button"); if (b) setSource(b.dataset.src); });
  wireDrop($("#drop"), $("#file-image"), onImages);
  wireDrop($("#src-video .drop"), $("#file-video"), onVideo);
  $("#frame").addEventListener("input", debounce(e => state.video && showFrame(+e.target.value), 150));
  $("#frame").addEventListener("input", e => { if (state.video) { $("#o-frame").textContent = state.video.frames[+e.target.value].t.toFixed(1) + " s"; } });
  $("#cam-start").onclick = toggleCamera; $("#cam-shot").onclick = takePicture;
  // paste an image straight from the clipboard
  addEventListener("paste", e => { const f = [...(e.clipboardData?.files || [])].filter(f => /^image\//.test(f.type)); if (f.length) { setSource("image"); onImages(f); } });
  loadInfo().then(() => state.cur && refresh());
  loadAlerts();
  const v = location.hash.slice(1); setView(["live", "perf", "how"].includes(v) ? v : "live");
});
