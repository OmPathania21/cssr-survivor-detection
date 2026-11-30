"""
CSSR Survivor Detection: operator console (decision support).

Pipeline: camera / drone image or video -> YOLO person detector (low threshold = high recall)
-> reliability classifier (logistic regression) -> survivor likelihood per person and per frame
-> operator reviews, confirms an alert (with GPS from the image when present).

Run:     streamlit run app.py
Inputs (all optional; the app falls back gracefully):
  models/best.pt                       trained detector (fallback: COCO yolov8s.pt, person class)
  models/reliability_model_blind.json  survivor likelihood model (fallback: YOLO confidence)
  results/*.csv                        evaluate.py outputs (before/after training, degradations)
  rel/metrics.csv, rel/scored.csv.gz   reliability.py outputs (PR curves, operating points)
Output:  alerts.csv                    confirmed alerts
"""
import base64
import datetime
import glob
import io
import json
import os
import tempfile
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps

from reliability import apply_model, features, image_stats

HERE = os.path.dirname(os.path.abspath(__file__))
DETECTOR = os.path.join(HERE, "models", "best.pt")
RELIABILITY = os.path.join(HERE, "models", "reliability_model_blind.json")
RESULTS_DIR = os.path.join(HERE, "results")
REL_DIR = os.path.join(HERE, "rel")
ALERTS = os.path.join(HERE, "alerts.csv")
DEFAULT_DETECT = {"conf": 0.01, "imgsz": 960, "iou": 0.6, "max_det": 1000}

# ---- palette (dark mode, reference palette dark steps) ----
SURFACE, PAGE = "#1a1a19", "#0d0d0d"
INK, INK2, MUTED = "#f0efec", "#c3c2b7", "#898781"
GRID, AXIS = "#2c2c2a", "#383835"
SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500"]          # blue, orange, aqua, yellow (fixed order)
CRITICAL, SERIOUS, WARNING, GOOD = "#d03b3b", "#ec835a", "#fab219", "#0ca30c"
LIKELY, POSSIBLE, UNLIKELY = "#3987e5", "#86b6ef", "#898781"       # person likelihood, not danger
DIV_POS, DIV_NEG = "#3987e5", "#e66767"                          # diverging blue <-> red
SCORE_NAMES = {"yolo_conf": "YOLO confidence", "survivor_spec": "Survivor likelihood (spec)",
               "survivor_blind": "Survivor likelihood (blind)"}
TYPES = ["LOW_LIGHT", "MOTION_BLUR", "NOISE_CONTRAST", "OCCLUSION"]

CSS = f"""
<style>
.block-container {{padding-top: 1.2rem;}}
.pipe {{display:flex; gap:6px; align-items:stretch; flex-wrap:wrap; margin:4px 0 14px 0;}}
.stage {{background:{SURFACE}; border:1px solid rgba(255,255,255,0.10); border-radius:8px;
        padding:8px 12px; min-width:120px;}}
.stage .t {{color:{MUTED}; font-size:11px; text-transform:uppercase; letter-spacing:.06em;}}
.stage .v {{color:{INK}; font-size:15px; font-weight:600; font-variant-numeric:tabular-nums;}}
.arrow {{color:{MUTED}; align-self:center; font-size:18px;}}
.tag {{display:inline-block; padding:2px 8px; border-radius:10px; font-size:12px; font-weight:600;}}
</style>
"""


# ---------------------------------------------------------------- models
@st.cache_resource
def load_models():
    from ultralytics import YOLO
    if os.path.exists(DETECTOR):
        det, classes, name = YOLO(DETECTOR), None, "YOLOv8s · trained (models/best.pt)"
    else:
        det, classes, name = YOLO("yolov8s.pt"), [0], "YOLOv8s · COCO fallback (best.pt not found)"
    rel = json.load(open(RELIABILITY)) if os.path.exists(RELIABILITY) else None
    settings = dict(DEFAULT_DETECT, **((rel or {}).get("detector") or {}))
    return {"det": det, "classes": classes, "name": name, "rel": rel, "s": settings}


def level_of(p):
    """likelihood -> (label, status colour); colour always ships with the label"""
    if p >= 0.6:
        return "LIKELY PERSON", LIKELY
    if p >= 0.3:
        return "POSSIBLE PERSON", POSSIBLE
    return "UNLIKELY", UNLIKELY


@st.cache_data(max_entries=32, show_spinner="Analysing image ...")
def analyse_cached(rgb, _M, detector_name):
    return analyse(rgb, _M)


def analyse(rgb, M):
    s = M["s"]
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    t0 = time.perf_counter()
    r = M["det"].predict(bgr, conf=s["conf"], imgsz=s["imgsz"], iou=s["iou"], max_det=s["max_det"],
                         classes=M["classes"], verbose=False)[0]
    t1 = time.perf_counter()
    xyxy = r.boxes.xyxy.cpu().numpy()
    conf = r.boxes.conf.cpu().numpy()
    h, w = rgb.shape[:2]
    bright, contrast, sharp = image_stats(bgr)
    df = pd.DataFrame({
        "x1": xyxy[:, 0], "y1": xyxy[:, 1], "x2": xyxy[:, 2], "y2": xyxy[:, 3], "conf": conf,
        "w": xyxy[:, 2] - xyxy[:, 0], "h": xyxy[:, 3] - xyxy[:, 1], "img_w": w, "img_h": h,
        "brightness": bright, "contrast": contrast, "sharpness": sharp, "n_det": len(conf)})
    contrib = None
    if M["rel"] is not None and len(df):
        X = features(df, "blind")
        df["S"] = apply_model(M["rel"], X)
        rel = M["rel"]
        z = (X[rel["features"]].values - np.array(rel["mean"])) / np.array(rel["scale"])
        contrib = pd.DataFrame(z * np.array(rel["coef"]), columns=rel["features"], index=df.index)
    else:
        df["S"] = df["conf"]
    t2 = time.perf_counter()
    order = df["S"].sort_values(ascending=False).index
    df = df.loc[order].reset_index(drop=True)
    if contrib is not None:
        contrib = contrib.loc[order].reset_index(drop=True)
    timing = {"pre": r.speed.get("preprocess", 0), "inf": r.speed.get("inference", 0),
              "post": r.speed.get("postprocess", 0), "detector_total": (t1 - t0) * 1000,
              "reliability": (t2 - t1) * 1000}
    quality = {"brightness": bright, "contrast": contrast, "sharpness": sharp}
    return df, contrib, timing, quality


# ---------------------------------------------------------------- plotting helpers
def style(fig, title=None, height=360, legend=True):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=INK), x=0, xanchor="left") if title else None,
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=height,
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=INK2, size=12),
        margin=dict(l=50, r=20, t=40 if title else 10, b=40), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=INK2)),
        hoverlabel=dict(bgcolor=PAGE, bordercolor=AXIS, font=dict(color=INK)), barcornerradius=4)
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zerolinecolor=AXIS, tickfont=dict(color=MUTED))
    return fig


def detection_figure(rgb, df, show_thr, max_side=1600):
    """Zoomable image with candidate boxes; hover a box centre for its numbers."""
    h, w = rgb.shape[:2]
    k = min(1.0, max_side / max(h, w))
    img = np.array(Image.fromarray(rgb).resize((int(w * k), int(h * k)))) if k < 1 else rgb
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "JPEG", quality=80)      # compressed, so phones get far less data
    fig = go.Figure(go.Image(source="data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
                             hoverinfo="skip"))
    shown = df[df.S >= show_thr].head(400)
    for _, r in shown.iterrows():
        _, c = level_of(r.S)
        fig.add_shape(type="rect", x0=r.x1 * k, y0=r.y1 * k, x1=r.x2 * k, y1=r.y2 * k,
                      line=dict(color=c, width=2))
    if len(shown):
        lv = [level_of(p) for p in shown.S]
        fig.add_trace(go.Scatter(
            x=((shown.x1 + shown.x2) / 2 * k), y=(shown.y1 * k - 4), mode="markers+text",
            marker=dict(size=10, color=[c for _, c in lv], line=dict(color=SURFACE, width=2)),
            text=[f"{p:.0%}" for p in shown.S], textposition="top center",
            textfont=dict(color=INK, size=10),
            customdata=np.stack([shown.index, shown.S, shown.conf, shown.w, shown.h,
                                 [l for l, _ in lv]], 1),
            hovertemplate=("<b>#%{customdata[0]}</b> · %{customdata[5]}<br>"
                           "person likelihood %{customdata[1]:.1%}<br>"
                           "YOLO confidence %{customdata[2]:.1%}<br>"
                           "box %{customdata[3]:.0f} × %{customdata[4]:.0f} px<extra></extra>")))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    style(fig, height=min(720, int(img.shape[0] * 900 / img.shape[1]) + 20), legend=False)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), dragmode="zoom")
    return fig


def likelihood_histogram(df, show_thr, alert_thr):
    fig = go.Figure(go.Histogram(x=df.S, nbinsx=40, marker=dict(color=SERIES[0], line=dict(color=SURFACE, width=2)),
                                 hovertemplate="likelihood %{x}<br>%{y} candidates<extra></extra>"))
    fig.add_vline(x=show_thr, line=dict(color=INK2, width=2, dash="dot"),
                  annotation_text="display", annotation_font_color=INK2)
    fig.add_vline(x=alert_thr, line=dict(color=WARNING, width=2, dash="dash"),
                  annotation_text="alert", annotation_font_color=INK2)
    fig.update_xaxes(title="person likelihood", range=[0, 1])
    fig.update_yaxes(title="candidates", type="log")
    return style(fig, "Candidate likelihood distribution (log scale)", 280, legend=False)


def rerank_scatter(df):
    """How the reliability model moves each detection away from raw YOLO confidence."""
    lv = [level_of(p) for p in df.S]
    fig = go.Figure(go.Scatter(
        x=df.conf, y=df.S, mode="markers",
        marker=dict(size=8, color=[c for _, c in lv], line=dict(color=SURFACE, width=1), opacity=0.85),
        customdata=np.stack([df.index, df.w, df.h], 1),
        hovertemplate="#%{customdata[0]}<br>YOLO %{x:.1%} → person %{y:.1%}<br>"
                      "box %{customdata[1]:.0f}×%{customdata[2]:.0f}px<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, width=1, dash="dot"),
                             hoverinfo="skip"))
    fig.update_xaxes(title="YOLO confidence", range=[0, 1])
    fig.update_yaxes(title="person likelihood", range=[0, 1])
    return style(fig, "Re-ranking: confidence → person likelihood", 280, legend=False)


def contribution_bars(contrib_row, title):
    c = contrib_row.sort_values()
    fig = go.Figure(go.Bar(
        x=c.values, y=[n.replace("_", " ") for n in c.index], orientation="h",
        marker=dict(color=[DIV_POS if v >= 0 else DIV_NEG for v in c.values], line=dict(color=SURFACE, width=2)),
        hovertemplate="%{y}: %{x:+.2f} log-odds<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=AXIS, width=1))
    fig.update_xaxes(title="contribution to log-odds (blue = more likely a person, red = less)")
    return style(fig, title, 330, legend=False)


def quality_figure(quality, rel):
    """Image conditions vs the conditions the reliability model saw in testing (z-score)."""
    names = ["brightness", "contrast", "sharpness"]
    if rel is None:
        return None
    idx = {f: i for i, f in enumerate(rel["features"])}
    z = [(quality[n] - rel["mean"][idx[n]]) / rel["scale"][idx[n]] for n in names]
    fig = go.Figure(go.Bar(
        x=z, y=names, orientation="h",
        marker=dict(color=[DIV_POS if v >= 0 else DIV_NEG for v in z], line=dict(color=SURFACE, width=2)),
        customdata=[quality[n] for n in names],
        hovertemplate="%{y}: %{customdata:.3f}<br>%{x:+.1f} σ from test-set average<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=AXIS, width=1))
    lim = max(3, np.ceil(max(abs(v) for v in z)))
    fig.update_xaxes(title="σ from test-set average", range=[-lim, lim])
    return style(fig, "Image conditions", 200, legend=False)


def pipeline_strip(M, timing=None, n=None, frame_p=None):
    t = timing or {}
    stages = [
        ("Input", "image / video / camera"),
        ("Detector", f"{M['name'].split(' · ')[0]} @ {M['s']['imgsz']}px"),
        ("Candidates", f"{n} @ conf ≥ {M['s']['conf']}" if n is not None else f"conf ≥ {M['s']['conf']}"),
        ("Reliability", "logistic regression" if M["rel"] else "off (YOLO conf)"),
        ("Person likelihood", f"{frame_p:.0%}" if frame_p is not None else "–"),
        ("Latency", f"{t.get('detector_total', 0) + t.get('reliability', 0):.0f} ms" if t else "–"),
        ("Decision", "operator"),
    ]
    html = '<div class="pipe">' + '<div class="arrow">→</div>'.join(
        f'<div class="stage"><div class="t">{a}</div><div class="v">{b}</div></div>' for a, b in stages) + "</div>"
    st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------- live analysis
def gps_from_exif(pil):
    try:
        gps = pil.getexif().get_ifd(0x8825)
        if not gps or 2 not in gps or 4 not in gps:
            return None
        to_deg = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        return (to_deg(gps[2]) * (-1 if gps.get(1) == "S" else 1),
                to_deg(gps[4]) * (-1 if gps.get(3) == "W" else 1))
    except Exception:
        return None


def log_alert(source, frame_p, n, gps, note):
    row = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "source": source,
           "person_likelihood": round(frame_p, 3), "candidates_shown": n,
           "lat": gps[0] if gps else "", "lon": gps[1] if gps else "", "operator_note": note}
    pd.DataFrame([row]).to_csv(ALERTS, mode="a", header=not os.path.exists(ALERTS), index=False)


def result_panel(rgb, source, gps, M, show_thr, alert_thr, key):
    df, contrib, timing, quality = analyse_cached(rgb, M, M["name"])
    frame_p = float(df.S.max()) if len(df) else 0.0
    shown = df[df.S >= show_thr]
    pipeline_strip(M, timing, len(df), frame_p)

    label, colour = level_of(frame_p)
    k = st.columns(5)
    k[0].metric("Person likelihood (top detection)", f"{frame_p:.1%}",
                help="How likely the strongest detection is a real person. It cannot assess injury or risk, or tell whether someone is alive, so those remain unknown.")
    k[1].markdown(f"<div style='margin-top:26px'><span class='tag' style='background:{colour};"
                  f"color:{'#ffffff' if colour == LIKELY else '#0b0b0b'}'>● {label}</span></div>",
                  unsafe_allow_html=True)
    k[2].metric("Candidates shown", f"{len(shown)} / {len(df)}")
    k[3].metric("Detector", f"{timing['detector_total']:.0f} ms",
                help=f"pre {timing['pre']:.1f} · inference {timing['inf']:.1f} · post {timing['post']:.1f} ms")
    k[4].metric("Reliability model", f"{timing['reliability']:.1f} ms")

    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(detection_figure(rgb, df, show_thr), width="stretch", key=f"img_{key}",
                        config={"scrollZoom": True, "displaylogo": False})
        st.caption("Scroll or drag to zoom into small people · hover a marker for its numbers · double-click to reset")
    with right:
        if len(df):
            st.plotly_chart(likelihood_histogram(df, show_thr, alert_thr), width="stretch",
                            key=f"hist_{key}")
            st.plotly_chart(rerank_scatter(df.head(300)), width="stretch", key=f"sc_{key}")
        q = quality_figure(quality, M["rel"])
        if q is not None:
            st.plotly_chart(q, width="stretch", key=f"q_{key}")
        if gps:
            st.map(pd.DataFrame({"lat": [gps[0]], "lon": [gps[1]]}), zoom=16)
            st.caption(f"GPS {gps[0]:.6f}, {gps[1]:.6f}")

    if contrib is not None and len(shown):
        a, b = st.columns([1, 2])
        with a:
            pick = st.selectbox("Explain candidate", shown.index.tolist(), key=f"pick_{key}",
                                format_func=lambda i: f"#{i} · {df.S[i]:.0%} (YOLO {df.conf[i]:.0%})")
            st.markdown(f"**Why #{pick}?** The bars show how each feature pushed the reliability model "
                        f"towards *person* (blue) or *false alarm* (red), in log-odds.")
            st.dataframe(df.loc[[pick], ["S", "conf", "w", "h"]].round(3), width="stretch")
        with b:
            st.plotly_chart(contribution_bars(contrib.loc[pick], f"Feature contributions · candidate #{pick}"),
                            width="stretch", key=f"contrib_{key}")

    if frame_p >= alert_thr:
        st.warning(f"⚠ Person detected · likelihood {frame_p:.0%} · {len(shown)} candidate(s). Injury status is unknown: this system cannot assess injuries. "
                 "Operator must verify before dispatch.")
        c1, c2 = st.columns([3, 1])
        note = c1.text_input("Operator note", key=f"note_{key}", placeholder="e.g. person visible under slab, NE corner")
        if c2.button("Confirm & send alert", key=f"alert_{key}", type="primary", width="stretch"):
            log_alert(source, frame_p, len(shown), gps, note)
            st.success("Alert logged to alerts.csv")
    else:
        st.info("No likely person found at the current alert threshold. This does not prove nobody is there: the model "
                "was trained on drone-height views and can miss close-up people, people out of view and buried people.")
    with st.expander("All candidates (table)"):
        st.dataframe(df[["S", "conf", "x1", "y1", "w", "h"]].round(3), width="stretch")


def live_tab(M, show_thr, alert_thr, every):
    src = st.radio("Source", ["Images", "Video", "Camera"], horizontal=True, label_visibility="collapsed")
    if src == "Images":
        files = st.file_uploader("Drone / camera images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        if files:
            names = [f.name for f in files]
            pick = st.selectbox("Image", range(len(files)), format_func=lambda i: names[i]) if len(files) > 1 else 0
            pil = Image.open(files[pick])
            result_panel(np.array(ImageOps.exif_transpose(pil).convert("RGB")), names[pick], gps_from_exif(pil),
                         M, show_thr, alert_thr, key=f"img{pick}")
    elif src == "Video":
        vf = st.file_uploader("Drone video", type=["mp4", "mov", "avi"])
        if vf is not None and st.session_state.get("video_name") != vf.name:
            import cv2
            tmp = tempfile.NamedTemporaryFile(suffix=os.path.splitext(vf.name)[1], delete=False)
            tmp.write(vf.read())
            tmp.close()
            cap = cv2.VideoCapture(tmp.name)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
            frames, idx = [], 0
            bar = st.progress(0.0, "Analysing video ...")
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % every == 0:
                    rgb = frame[:, :, ::-1].copy()
                    df, _, _, _ = analyse(rgb, M)
                    frames.append({"t": idx / fps, "p": float(df.S.max()) if len(df) else 0.0,
                                   "n": int((df.S >= show_thr).sum()), "rgb": rgb})
                    bar.progress(min(idx / total, 1.0))
                idx += 1
            cap.release()
            bar.empty()
            st.session_state.update(video_name=vf.name, frames=frames)
        if vf is not None and st.session_state.get("video_name") == vf.name and st.session_state["frames"]:
            frames = st.session_state["frames"]
            tl = pd.DataFrame([{k: f[k] for k in ("t", "p", "n")} for f in frames])
            fig = go.Figure(go.Scatter(x=tl.t, y=tl.p, mode="lines", line=dict(color=SERIES[0], width=2),
                                       hovertemplate="t = %{x:.1f}s<br>likelihood %{y:.1%}<extra></extra>"))
            fig.add_hline(y=alert_thr, line=dict(color=WARNING, width=2, dash="dash"),
                          annotation_text="alert threshold", annotation_font_color=INK2)
            fig.update_xaxes(title="time (s)")
            fig.update_yaxes(title="person likelihood", range=[0, 1])
            st.plotly_chart(style(fig, "Person likelihood over the flight", 260, legend=False),
                            width="stretch")
            i = st.select_slider("Inspect frame at time (s)", options=list(range(len(frames))),
                                 value=int(tl.p.idxmax()), format_func=lambda j: f"{frames[j]['t']:.1f}")
            result_panel(frames[i]["rgb"], f"{vf.name}@{frames[i]['t']:.1f}s", None, M, show_thr, alert_thr,
                         key=f"vid{i}")
    else:
        shot = st.camera_input("Take a picture")
        if shot is not None:
            result_panel(np.array(Image.open(shot).convert("RGB")), "camera", None, M, show_thr, alert_thr, key="cam")


# ---------------------------------------------------------------- performance dashboard
@st.cache_data
def load_eval():
    frames = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(RESULTS_DIR, "*.csv")))]
    frames = [f for f in frames if {"model", "test_set"} <= set(f.columns)]
    return pd.concat(frames, ignore_index=True) if frames else None


@st.cache_resource
def load_rel():
    m = os.path.join(REL_DIR, "metrics.csv")
    s = os.path.join(REL_DIR, "scored.csv.gz")
    met = pd.read_csv(m) if os.path.exists(m) else None
    sc = (pd.read_csv(s, usecols=lambda c: c in ["test_set", "dataset", "deg_type", "level", "image",
                                                 "conf", "tp", "S_spec", "S_blind"])
          if os.path.exists(s) else None)
    gt = pd.read_csv(os.path.join(REL_DIR, "gt_counts.csv")) if os.path.exists(os.path.join(REL_DIR, "gt_counts.csv")) else None
    return met, sc, gt


def pr_curve(score, tp, n_gt):
    o = np.argsort(-score, kind="stable")
    t = tp[o]
    ctp = np.cumsum(t)
    prec = np.maximum.accumulate((ctp / np.arange(1, len(t) + 1))[::-1])[::-1]
    return ctp / n_gt, prec, score[o], ctp


@st.cache_data(show_spinner="Computing curves ...")
def pr_points(ts, col):
    _, sc, gt = load_rel()
    d = sc if ts == "ALL" else sc[sc.test_set == ts]
    n_gt = int(gt.n_gt.sum() if ts == "ALL" else gt.n_gt[gt.test_set == ts].sum())
    rec, prec, _, _ = pr_curve(d[col].values, d.tp.values, n_gt)
    step = max(1, len(rec) // 2000)
    return rec[::step], prec[::step]


def performance_tab():
    ev = load_eval()
    met, sc, gt = load_rel()
    if ev is None and met is None:
        st.info("Put the Kaggle outputs next to app.py to see the dashboard: "
                "`results/*.csv` (training notebook) and `rel/` (reliability notebook).")
        return

    if ev is not None:
        st.subheader("Detector robustness")
        models = list(dict.fromkeys(ev.model))
        metric_opts = [m for m in ["R@conf0.10", "R_max", "R@conf0.05", "R@conf0.25", "mAP50", "P@R80"] if m in ev]
        c1, c2 = st.columns([1, 3])
        metric = c1.selectbox("Metric", metric_opts)
        chosen = c1.multiselect("Models", models, default=models[:3], max_selections=3)
        c1.caption("R@conf0.10 = share of people found when every detection ≥ 10 % confidence is kept.")

        # degradation curves: one line per degradation type, small multiples per model
        cols = c2.columns(max(1, len(chosen)))
        for col, m in zip(cols, chosen):
            d = ev[ev.model == m].set_index("test_set")
            fig = go.Figure()
            clean = d[metric].get("visdrone_clean", np.nan)
            for i, t in enumerate(TYPES):
                ys = [clean] + [d[metric].get(f"visdrone_{t}_L{l}", np.nan) for l in range(1, 5)]
                fig.add_trace(go.Scatter(x=[0, 1, 2, 3, 4], y=ys, mode="lines+markers", name=t.replace("_", " ").lower(),
                                         line=dict(color=SERIES[i], width=2), marker=dict(size=8, line=dict(color=SURFACE, width=2)),
                                         hovertemplate=f"{t.lower()} L%{{x}}: %{{y:.3f}}<extra></extra>"))
            fig.update_xaxes(title="degradation level (0 = clean)", tickvals=[0, 1, 2, 3, 4])
            fig.update_yaxes(title=metric, range=[0, 1])
            fig.update_layout(hovermode="x unified")
            col.plotly_chart(style(fig, m, 340), width="stretch")

        # before / after across real SAR sets
        sets = ["visdrone_clean", "sard", "uavsar", "c2a"]
        fig = go.Figure()
        for i, m in enumerate(chosen):
            d = ev[ev.model == m].set_index("test_set")
            fig.add_trace(go.Bar(x=sets, y=[d[metric].get(s_, np.nan) for s_ in sets], name=m,
                                 marker=dict(color=SERIES[i], line=dict(color=SURFACE, width=2)),
                                 hovertemplate="%{x}: %{y:.3f}<extra>" + m + "</extra>"))
        fig.update_yaxes(title=metric, range=[0, 1])
        fig.update_layout(barmode="group", bargap=0.25)
        st.plotly_chart(style(fig, f"Before vs after training · {metric}", 320), width="stretch")
        st.caption("C2A here includes test images whose backgrounds also appear in training. On the 75 images with "
                   "unseen backgrounds, mAP50 is 0.823 (trained) vs 0.207 (COCO). VisDrone validation images also "
                   "selected the best epoch, so VisDrone and degraded scores may be slightly optimistic.")
        with st.expander("Evaluation table"):
            st.dataframe(ev[ev.model.isin(chosen)], width="stretch")

    if met is not None:
        st.subheader("Reliability classifier vs plain YOLO confidence")
        st.warning("Finding: the reliability classifier did not meaningfully improve precision at high recall. "
                   "Its ranking is almost the same as YOLO confidence. A missing bar means that recall was never reached.")
        sets = list(dict.fromkeys(met.test_set))
        c1, c2 = st.columns([1, 3])
        target = c1.selectbox("Precision at recall", [m for m in ["P@R50", "P@R70", "P@R80", "P@R90", "AP"] if m in met])
        show_sets = c1.multiselect("Test sets", sets, default=[s_ for s_ in ["ALL", "ALL_visdrone_degraded",
                                   "ALL_visdrone_L3_L4", "visdrone_clean", "sard", "uavsar", "c2a"] if s_ in sets])
        fig = go.Figure()
        for i, sname in enumerate(["yolo_conf", "survivor_spec", "survivor_blind"]):
            d = met[met.score == sname].set_index("test_set")
            fig.add_trace(go.Bar(x=show_sets, y=[d[target].get(s_, np.nan) for s_ in show_sets],
                                 name=SCORE_NAMES[sname], marker=dict(color=SERIES[i], line=dict(color=SURFACE, width=2)),
                                 hovertemplate="%{x}: %{y:.3f}<extra>" + SCORE_NAMES[sname] + "</extra>"))
        fig.update_yaxes(title=target, range=[0, 1])
        fig.update_layout(barmode="group", bargap=0.25)
        c2.plotly_chart(style(fig, f"{target}: higher = fewer false alarms at the same recall", 360),
                        width="stretch")

    if sc is not None and gt is not None:
        st.subheader("Operating point explorer")
        st.caption("Choose a test set and a threshold: see how many people are found and how many alarms are false.")
        c1, c2 = st.columns([1, 3])
        ts = c1.selectbox("Test set", ["ALL"] + sorted(sc.test_set.unique()))
        d = sc if ts == "ALL" else sc[sc.test_set == ts]
        n_gt = int(gt.n_gt.sum() if ts == "ALL" else gt.n_gt[gt.test_set == ts].sum())
        n_img = int(len(gt) if ts == "ALL" else (gt.test_set == ts).sum())
        score_col = c1.radio("Rank detections by", ["S_blind", "S_spec", "conf"],
                             format_func=lambda c: {"conf": "YOLO confidence", "S_spec": "Survivor likelihood (spec)",
                                                    "S_blind": "Survivor likelihood (blind)"}[c])
        thr = c1.slider("Threshold", 0.0, 1.0, 0.30, 0.01)
        tp = d.tp.values
        fig = go.Figure()
        for i, col in enumerate(["conf", "S_spec", "S_blind"]):
            rec, prec = pr_points(ts, col)
            fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines",
                                     name={"conf": "YOLO confidence", "S_spec": "Survivor (spec)", "S_blind": "Survivor (blind)"}[col],
                                     line=dict(color=SERIES[i], width=2),
                                     hovertemplate="recall %{x:.3f}<br>precision %{y:.3f}<extra></extra>"))
        keep = d[score_col].values >= thr
        found, alarms = int(tp[keep].sum()), int(keep.sum())
        rec_t, prec_t = found / max(n_gt, 1), found / max(alarms, 1)
        fig.add_trace(go.Scatter(x=[rec_t], y=[prec_t], mode="markers", name="operating point",
                                 marker=dict(size=14, color=INK, symbol="x", line=dict(color=SURFACE, width=2)),
                                 hovertemplate="threshold " + f"{thr:.2f}" + "<br>recall %{x:.3f}<br>precision %{y:.3f}<extra></extra>"))
        fig.update_xaxes(title="recall (share of people found)", range=[0, 1])
        fig.update_yaxes(title="precision (share of alarms that are real)", range=[0, 1])
        c2.plotly_chart(style(fig, f"Precision–recall · {ts}", 420), width="stretch")
        k = st.columns(4)
        k[0].metric("People found", f"{found:,} / {n_gt:,}", f"{rec_t:.1%} recall", delta_color="off")
        k[1].metric("People missed", f"{n_gt - found:,}")
        k[2].metric("False alarms", f"{alarms - found:,}", f"{(alarms - found) / max(n_img, 1):.1f} per image",
                    delta_color="off")
        k[3].metric("Precision", f"{prec_t:.1%}")


# ---------------------------------------------------------------- how it works
def method_tab(M):
    st.markdown("""
#### Pipeline
1. **Detector**: YOLOv8s, COCO-pretrained, fine-tuned at 960 px on VisDrone (aerial people), VisDrone with synthetic
   degradations (low light, motion blur, noise/dust, rubble occlusion), C2A (disaster scenes) and SARD (search-and-rescue poses).
   Run at a **low threshold (conf ≥ 0.01)** so as few people as possible are missed.
2. **Reliability classifier**: logistic regression predicting *is this detection a real person?* from confidence,
   box size, aspect ratio, relative area and image conditions (brightness, contrast, sharpness, clutter).
   Trained with 2-fold cross-validation grouped by scene; the *blind* variant measures conditions from the image,
   so it works on a real drone where the degradation is unknown.
3. **Survivor likelihood** (shown as *person likelihood* on the live screen): the classifier's probability, per candidate;
   the frame likelihood is the most likely candidate. Every detected person is flagged, because the model cannot tell
   whether someone is injured, trapped or safe.
   It estimates whether a detection is a real person, not whether that person is alive. Treat it as a guide for
   ranking, not an exact probability: its calibration improved overall but got worse on UAV-SAR.
4. **Operator in the loop**: alerts are raised above a threshold and must be confirmed. The system does **not** decide
   whether a person is alive; thermal, breathing-motion (video) and radar/acoustic sensing are future work.

#### Limits of these results
- The classifier was **not** better than plain YOLO confidence at ranking detections, so the detector provides the gain.
- The model loaded here was fitted on detections from all the test sets. The scores on the performance tab come from
  the cross-validated models, so they apply to scenes each model had not seen.
- Degradations and C2A people are synthetic. The system has not been tested on real people in real collapsed buildings.
""")
    rel = M["rel"]
    if rel is not None:
        w = pd.Series(rel["coef"], index=[f.replace("_", " ") for f in rel["features"]]).sort_values()
        fig = go.Figure(go.Bar(x=w.values, y=w.index, orientation="h",
                               marker=dict(color=[DIV_POS if v >= 0 else DIV_NEG for v in w.values],
                                           line=dict(color=SURFACE, width=2)),
                               hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
        fig.add_vline(x=0, line=dict(color=AXIS, width=1))
        fig.update_xaxes(title="standardised weight (blue = raises likelihood, red = lowers it)")
        st.plotly_chart(style(fig, "What the reliability model learned", 420, legend=False), width="stretch")
        st.json(rel.get("detector", {}), expanded=False)


# ---------------------------------------------------------------- main
def main():
    st.set_page_config(page_title="CSSR Survivor Detection", page_icon="🛰️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("CSSR Survivor Detection · Operator Console")
    st.caption("Decision support for collapsed-structure search & rescue: flags likely people in drone and camera "
               "imagery and ranks them by likelihood. It cannot tell whether someone is injured or alive. An operator verifies every alert.")
    M = load_models()
    with st.sidebar:
        st.subheader("System")
        st.write("**Detector:**", M["name"])
        st.write("**Person likelihood:**", "reliability classifier (blind)" if M["rel"] else
                 "YOLO confidence (reliability model not found)")
        st.subheader("Thresholds")
        show_thr = st.slider("Show candidates with likelihood ≥", 0.0, 1.0, 0.25, 0.05)
        alert_thr = st.slider("Raise alert when frame likelihood ≥", 0.0, 1.0, 0.50, 0.05)
        every = st.number_input("Video: analyse every Nth frame", 1, 300, 15)
        st.markdown(f"<span class='tag' style='background:{LIKELY};color:#fff'>● LIKELY PERSON ≥ 60%</span> "
                    f"<span class='tag' style='background:{POSSIBLE};color:#0b0b0b'>● POSSIBLE ≥ 30%</span> "
                    f"<span class='tag' style='background:{UNLIKELY};color:#0b0b0b'>● UNLIKELY</span>",
                    unsafe_allow_html=True)
        if os.path.exists(ALERTS):
            st.subheader("Alert log")
            st.dataframe(pd.read_csv(ALERTS).tail(10), width="stretch")

    # a selector rather than st.tabs: tabs run every screen on each interaction
    view = st.radio("Screen", ["🛰️ Live analysis", "📊 Model performance", "🧠 How it works"], horizontal=True,
                    label_visibility="collapsed")
    if view.endswith("Live analysis"):
        live_tab(M, show_thr, alert_thr, every)
    elif view.endswith("Model performance"):
        performance_tab()
    else:
        method_tab(M)


if __name__ == "__main__":
    main()
