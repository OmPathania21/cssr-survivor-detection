"""
Framework-free analysis engine shared by the web server (server.py).

Pipeline: image -> YOLO person detector (low threshold = high recall)
          -> reliability classifier (logistic regression) -> person likelihood per candidate.
"""
import datetime
import glob
import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from functools import lru_cache

import numpy as np
import pandas as pd

from reliability import apply_model, features, image_stats

HERE = os.path.dirname(os.path.abspath(__file__))
DETECTOR = os.path.join(HERE, "models", "best.pt")
RELIABILITY = os.path.join(HERE, "models", "reliability_model_blind.json")
RESULTS_DIR = os.path.join(HERE, "results")
REL_DIR = os.path.join(HERE, "rel")
ALERTS = os.path.join(HERE, "alerts.csv")
DEFAULT_DETECT = {"conf": 0.01, "imgsz": 960, "iou": 0.6, "max_det": 1000}
MAX_CANDIDATES = 400            # boxes sent to the browser per image

_lock = threading.Lock()        # one YOLO prediction at a time
_models = None
_cache = OrderedDict()          # image hash -> analysis payload


# ---------------------------------------------------------------- models
def load_models():
    global _models
    if _models is None:
        from ultralytics import YOLO
        if os.path.exists(DETECTOR):
            det, classes, name = YOLO(DETECTOR), None, "YOLOv8s · trained (models/best.pt)"
        else:
            det, classes, name = YOLO("yolov8s.pt"), [0], "YOLOv8s · COCO fallback (best.pt not found)"
        rel = json.load(open(RELIABILITY)) if os.path.exists(RELIABILITY) else None
        settings = dict(DEFAULT_DETECT, **((rel or {}).get("detector") or {}))
        _models = {"det": det, "classes": classes, "name": name, "rel": rel, "s": settings}
    return _models


def model_info():
    M = load_models()
    rel = M["rel"]
    return {"detector": M["name"], "settings": M["s"], "reliability": rel is not None,
            "features": rel["features"] if rel else [],
            "coef": rel["coef"] if rel else []}


# ---------------------------------------------------------------- analysis
def _analyse(rgb):
    M = load_models()
    s = M["s"]
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    t0 = time.perf_counter()
    with _lock:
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
    contrib, rel = None, M["rel"]
    if rel is not None and len(df):
        X = features(df, "blind")
        df["S"] = apply_model(rel, X)
        z = (X[rel["features"]].values - np.array(rel["mean"])) / np.array(rel["scale"])
        contrib = pd.DataFrame(z * np.array(rel["coef"]), columns=rel["features"], index=df.index)
    else:
        df["S"] = df["conf"]
    t2 = time.perf_counter()
    order = df["S"].sort_values(ascending=False).index
    df = df.loc[order].reset_index(drop=True)
    if contrib is not None:
        contrib = contrib.loc[order].reset_index(drop=True)

    top = df.head(MAX_CANDIDATES)
    cands = []
    for i, r_ in top.iterrows():
        c = {"id": int(i), "x1": round(float(r_.x1), 1), "y1": round(float(r_.y1), 1),
             "x2": round(float(r_.x2), 1), "y2": round(float(r_.y2), 1),
             "S": round(float(r_.S), 4), "conf": round(float(r_.conf), 4)}
        if contrib is not None:
            c["contrib"] = {f: round(float(contrib.loc[i, f]), 3) for f in rel["features"]}
        cands.append(c)

    quality = {"brightness": bright, "contrast": contrast, "sharpness": sharp}
    quality_z = None
    if rel is not None:
        idx = {f: i for i, f in enumerate(rel["features"])}
        quality_z = {n: (quality[n] - rel["mean"][idx[n]]) / rel["scale"][idx[n]] for n in quality}
    return {
        "width": w, "height": h, "n": int(len(df)),
        "frame_p": float(df.S.max()) if len(df) else 0.0,
        "scores": [round(float(v), 4) for v in df.S],          # every candidate, for the histogram
        "candidates": cands,
        "quality": quality, "quality_z": quality_z,
        "timing": {"pre": float(r.speed.get("preprocess", 0)), "inf": float(r.speed.get("inference", 0)),
                   "post": float(r.speed.get("postprocess", 0)), "detector": (t1 - t0) * 1000,
                   "reliability": (t2 - t1) * 1000},
    }


def analyse(rgb, key=None):
    """Analyse an RGB uint8 array; identical images are served from a small LRU cache."""
    key = key or hashlib.sha1(rgb.tobytes()).hexdigest()
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    out = _analyse(rgb)
    _cache[key] = out
    while len(_cache) > 32:
        _cache.popitem(last=False)
    return out


def gps_from_exif(pil):
    try:
        gps = pil.getexif().get_ifd(0x8825)
        if not gps or 2 not in gps or 4 not in gps:
            return None
        to_deg = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        return [to_deg(gps[2]) * (-1 if gps.get(1) == "S" else 1),
                to_deg(gps[4]) * (-1 if gps.get(3) == "W" else 1)]
    except Exception:
        return None


# ---------------------------------------------------------------- alerts
def log_alert(source, frame_p, n, lat, lon, note):
    row = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "source": source,
           "person_likelihood": round(frame_p, 3), "candidates_shown": n,
           "lat": lat if lat is not None else "", "lon": lon if lon is not None else "", "operator_note": note}
    pd.DataFrame([row]).to_csv(ALERTS, mode="a", header=not os.path.exists(ALERTS), index=False)


def read_alerts(n=10):
    if not os.path.exists(ALERTS):
        return []
    return jsonable(pd.read_csv(ALERTS).tail(n).iloc[::-1])


# ---------------------------------------------------------------- performance data
def jsonable(df):
    """DataFrame -> list of dicts with NaN replaced by None (valid JSON)."""
    return json.loads(df.to_json(orient="records"))


@lru_cache(maxsize=1)
def load_eval():
    frames = [pd.read_csv(p) for p in sorted(glob.glob(os.path.join(RESULTS_DIR, "*.csv")))]
    frames = [f for f in frames if {"model", "test_set"} <= set(f.columns)]
    return pd.concat(frames, ignore_index=True) if frames else None


@lru_cache(maxsize=1)
def load_rel():
    m = os.path.join(REL_DIR, "metrics.csv")
    s = os.path.join(REL_DIR, "scored.csv.gz")
    g = os.path.join(REL_DIR, "gt_counts.csv")
    met = pd.read_csv(m) if os.path.exists(m) else None
    sc = (pd.read_csv(s, usecols=lambda c: c in ["test_set", "dataset", "deg_type", "level", "image",
                                                 "conf", "tp", "S_spec", "S_blind"])
          if os.path.exists(s) else None)
    gt = pd.read_csv(g) if os.path.exists(g) else None
    return met, sc, gt


def performance():
    ev = load_eval()
    met, sc, gt = load_rel()
    return {"eval": jsonable(ev) if ev is not None else None,
            "metrics": jsonable(met) if met is not None else None,
            "test_sets": sorted(sc.test_set.unique().tolist()) if sc is not None else [],
            "operating": sc is not None and gt is not None}


def _subset(ts):
    _, sc, gt = load_rel()
    d = sc if ts == "ALL" else sc[sc.test_set == ts]
    n_gt = int(gt.n_gt.sum() if ts == "ALL" else gt.n_gt[gt.test_set == ts].sum())
    n_img = int(len(gt) if ts == "ALL" else (gt.test_set == ts).sum())
    return d, n_gt, n_img


@lru_cache(maxsize=64)
def pr_curves(ts):
    d, n_gt, _ = _subset(ts)
    out = {}
    for col in ("conf", "S_spec", "S_blind"):
        o = np.argsort(-d[col].values, kind="stable")
        t = d.tp.values[o]
        ctp = np.cumsum(t)
        prec = np.maximum.accumulate((ctp / np.arange(1, len(t) + 1))[::-1])[::-1]
        rec = ctp / max(n_gt, 1)
        step = max(1, len(rec) // 1500)
        out[col] = {"recall": np.round(rec[::step], 4).tolist(), "precision": np.round(prec[::step], 4).tolist()}
    return out


def operating_point(ts, col, thr):
    d, n_gt, n_img = _subset(ts)
    keep = d[col].values >= thr
    found, alarms = int(d.tp.values[keep].sum()), int(keep.sum())
    return {"found": found, "alarms": alarms, "n_gt": n_gt, "n_img": n_img,
            "recall": found / max(n_gt, 1), "precision": found / max(alarms, 1)}
