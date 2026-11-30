"""
Reliability classifier + reliability-weighted survivor likelihood score.

Step 1  detect : run the trained detector on every test set at a low confidence threshold
                 (high recall), keep every detection, mark it correct (TP) or false alarm (FP)
                 against the ground truth (IoU >= 0.5), and record its features.
Step 2  fit    : logistic regression  P(detection is a real person | features).
                 2-fold cross-validation grouped by scene: every version of a scene (clean and
                 all degradations) is in the same fold, so each detection is scored by a model
                 that never saw that scene. Then compare ranking detections by plain YOLO
                 confidence vs. by the survivor likelihood score, at high recall.

Feature sets
  spec   (as in the project plan) confidence, box size, aspect ratio, relative area,
         degradation type + level (known for the test sets)
  blind  same box features, but degradation is *measured* from the image (brightness,
         contrast, sharpness, number of detections) instead of given -> usable on a real drone

Usage
  python reliability.py detect --weights best.pt --configs configs/test --out rel --imgsz 960
  python reliability.py fit --out rel
Outputs (in --out)
  detections.csv.gz   one row per detection with features, tp, fold
  gt_counts.csv       people per image
  scored.csv.gz       detections + survivor likelihood scores
  metrics.csv         per test set and score: AP, P@R50/70/80/90, R@P50/70, R_max, Brier
  summary.csv         P@R80 / P@R90 / AP: YOLO confidence vs survivor likelihood, side by side
  coefficients_*.csv  logistic regression weights (standardised features)
  reliability_model_*.json  complete model (scaling + weights + detector settings) for the app
  image_likelihood.csv  per image: survivor likelihood of the most likely detection
  pr_curves.png
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import re

import numpy as np

TYPES = ["LOW_LIGHT", "MOTION_BLUR", "NOISE_CONTRAST", "OCCLUSION"]
RECALL_TARGETS = [0.5, 0.7, 0.8, 0.9]
PRECISION_TARGETS = [0.5, 0.7]
DET_COLS = ["test_set", "dataset", "deg_type", "level", "image", "group", "fold",
            "conf", "cx", "cy", "w", "h", "img_w", "img_h",
            "brightness", "contrast", "sharpness", "n_det", "rank", "tp"]


# ---------------------------------------------------------------- helpers (no torch needed)
def parse_test_set(name):
    """test-set name -> (dataset, degradation type, level)"""
    if name.startswith("visdrone_"):
        rest = name[len("visdrone_"):]
        if rest == "clean":
            return "visdrone", "CLEAN", 0
        t, lvl = rest.rsplit("_L", 1)
        return "visdrone", t, int(lvl)
    return name, "CLEAN", 0


def group_of(dataset, stem):
    """Scenes that look alike share a group, so they always land in the same fold."""
    if dataset == "visdrone":                        # 0000001_02999_d_0000005 -> video sequence 0000001
        return "visdrone_" + stem.split("_")[0]
    if dataset == "sard":                            # gss1203 -> block of 100 consecutive frames
        return f"sard_{int(re.sub(r'[^0-9]', '', stem)) // 100}"
    if dataset == "uavsar":                          # 15m45d_frame12 -> flight + block of 10 frames
        flight, frame = stem.split("_frame")
        return f"uavsar_{flight}_{int(frame) // 10}"
    if dataset == "c2a":                             # collapsed_building_image0019_2 -> same background
        return "c2a_" + re.sub(r"_\d+$", "", stem)
    return f"{dataset}_{stem}"


def fold_of(group):
    return int(hashlib.sha256(group.encode()).hexdigest(), 16) % 2


def test_folder(cfg):
    for line in open(cfg):
        if line.startswith("test:"):
            return line.split(":", 1)[1].strip().strip('"')
    raise ValueError(f"no test: entry in {cfg}")


def load_gt(label_path, w, h):
    """YOLO label file -> (N, 4) xyxy pixels"""
    if not os.path.exists(label_path):
        return np.zeros((0, 4))
    rows = [list(map(float, l.split()[1:5])) for l in open(label_path) if l.strip()]
    if not rows:
        return np.zeros((0, 4))
    a = np.array(rows)
    cx, cy, bw, bh = a[:, 0] * w, a[:, 1] * h, a[:, 2] * w, a[:, 3] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)


def iou_matrix(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(det, gt, thr=0.5):
    """det sorted by confidence (high first). Greedy one-to-one matching, as in COCO/YOLO val."""
    tp = np.zeros(len(det), bool)
    if len(det) == 0 or len(gt) == 0:
        return tp
    iou = iou_matrix(det, gt)
    used = np.zeros(len(gt), bool)
    for i in np.where(iou.max(1) >= thr)[0]:
        cand = np.where(~used & (iou[i] >= thr))[0]
        if len(cand):
            used[cand[np.argmax(iou[i, cand])]] = True
            tp[i] = True
    return tp


def image_stats(img):
    """BGR uint8 image -> brightness, contrast, log sharpness (variance of Laplacian)"""
    g = img.astype(np.float32).mean(axis=2) if img.ndim == 3 else img.astype(np.float32)
    s = g[::2, ::2]
    lap = 4 * s[1:-1, 1:-1] - s[:-2, 1:-1] - s[2:, 1:-1] - s[1:-1, :-2] - s[1:-1, 2:]
    return float(g.mean() / 255), float(g.std() / 255), float(np.log1p(lap.var()))


def pr_metrics(score, tp, n_gt):
    """Rank detections by score; precision/recall over the ranking (recall counts missed people too)."""
    out = {}
    if len(score) == 0 or n_gt == 0:
        return out
    o = np.argsort(-score, kind="stable")
    t = tp[o].astype(float)
    ctp = np.cumsum(t)
    prec = ctp / np.arange(1, len(t) + 1)
    rec = ctp / n_gt
    pi = np.maximum.accumulate(prec[::-1])[::-1]          # interpolated precision
    out["R_max"] = rec[-1]
    out["AP"] = float(np.sum(np.diff(np.concatenate([[0.0], rec])) * pi))
    for r in RECALL_TARGETS:
        ok = rec >= r
        out[f"P@R{int(r * 100)}"] = float(pi[ok].max()) if ok.any() else np.nan
    for p in PRECISION_TARGETS:
        ok = pi >= p
        out[f"R@P{int(p * 100)}"] = float(rec[ok].max()) if ok.any() else 0.0
    out["Brier"] = float(np.mean((score - tp) ** 2))
    return out


# ---------------------------------------------------------------- step 1: detect
def detect(args):
    from ultralytics import YOLO

    os.makedirs(args.out, exist_ok=True)
    model = YOLO(args.weights)
    classes = [int(c) for c in args.classes.split(",")] if args.classes else None
    det_path = os.path.join(args.out, "detections.csv.gz")
    gt_rows = []
    with gzip.open(det_path, "wt") as f:
        f.write(",".join(DET_COLS) + "\n")
        for cfg in sorted(glob.glob(os.path.join(args.configs, "*.yaml"))):
            test_set = os.path.splitext(os.path.basename(cfg))[0]
            dataset, deg, lvl = parse_test_set(test_set)
            folder = test_folder(cfg)
            i = folder.rfind("images")                 # .../images/val -> .../labels/val,
            label_dir = folder[:i] + "labels" + folder[i + len("images"):]   # .../images -> .../labels
            assert os.path.isdir(label_dir), f"labels not found: {label_dir}"
            images = sorted(os.listdir(folder))
            if args.max_images:
                images = images[: args.max_images]
            n_det_total = n_tp = n_gt_total = 0
            for k in range(0, len(images), 64):
                chunk = [os.path.join(folder, n) for n in images[k:k + 64]]
                for r in model.predict(chunk, stream=True, conf=args.conf, iou=0.6, imgsz=args.imgsz,
                                       max_det=1000, device=args.device, classes=classes,
                                       half=args.device != "cpu", verbose=False):
                    stem = os.path.splitext(os.path.basename(r.path))[0]
                    h, w = r.orig_shape
                    xyxy = r.boxes.xyxy.cpu().numpy()
                    conf = r.boxes.conf.cpu().numpy()
                    o = np.argsort(-conf)
                    xyxy, conf = xyxy[o], conf[o]
                    gt = load_gt(os.path.join(label_dir, stem + ".txt"), w, h)
                    tp = match(xyxy, gt)
                    bright, contrast, sharp = image_stats(r.orig_img)
                    group = group_of(dataset, stem)
                    fold = fold_of(group)
                    head = f"{test_set},{dataset},{deg},{lvl},{stem},{group},{fold}"
                    lines = []
                    for i in range(len(conf)):
                        x1, y1, x2, y2 = xyxy[i]
                        lines.append(f"{head},{conf[i]:.5f},{(x1 + x2) / 2:.1f},{(y1 + y2) / 2:.1f},"
                                     f"{x2 - x1:.1f},{y2 - y1:.1f},{w},{h},{bright:.4f},{contrast:.4f},"
                                     f"{sharp:.4f},{len(conf)},{i},{int(tp[i])}\n")
                    f.writelines(lines)
                    gt_rows.append((test_set, dataset, deg, lvl, stem, group, fold, len(gt)))
                    n_det_total += len(conf)
                    n_tp += int(tp.sum())
                    n_gt_total += len(gt)
            print(f"{test_set:28s} images={len(images):4d} people={n_gt_total:6d} detections={n_det_total:7d} "
                  f"recall@conf{args.conf}={n_tp / max(n_gt_total, 1):.3f}", flush=True)
    with open(os.path.join(args.out, "gt_counts.csv"), "w") as f:
        f.write("test_set,dataset,deg_type,level,image,group,fold,n_gt\n")
        f.writelines(",".join(map(str, r)) + "\n" for r in gt_rows)
    with open(os.path.join(args.out, "detect_settings.json"), "w") as f:
        json.dump({"conf": args.conf, "imgsz": args.imgsz, "iou": 0.6, "max_det": 1000}, f)
    print(f"Saved {det_path}")


# ---------------------------------------------------------------- step 2: fit + compare
def apply_model(model, X):
    """Saved reliability model (dict from reliability_model_*.json) + feature table -> survivor likelihood"""
    z = (X[model["features"]].values - np.array(model["mean"])) / np.array(model["scale"])
    return 1 / (1 + np.exp(-(z @ np.array(model["coef"]) + model["intercept"])))


def features(df, kind):
    import pandas as pd
    X = pd.DataFrame(index=df.index)
    c = df["conf"].clip(1e-4, 1 - 1e-4)
    X["logit_conf"] = np.log(c / (1 - c))
    w, h = df["w"].clip(lower=1), df["h"].clip(lower=1)
    X["log_w"] = np.log(w)
    X["log_h"] = np.log(h)
    X["log_aspect"] = np.log(w / h)
    X["log_rel_area"] = np.log(w * h / (df["img_w"] * df["img_h"]))
    if kind == "spec":
        for t in TYPES:
            is_t = (df["deg_type"] == t).astype(float)
            X["deg_" + t] = is_t
            X["level_" + t] = is_t * df["level"]
            X["logit_conf_x_" + t] = X["logit_conf"] * is_t
    elif kind == "blind":
        X["brightness"] = df["brightness"]
        X["contrast"] = df["contrast"]
        X["sharpness"] = df["sharpness"]
        X["log_n_det"] = np.log1p(df["n_det"])
        X["logit_conf_x_brightness"] = X["logit_conf"] * df["brightness"]
        X["logit_conf_x_contrast"] = X["logit_conf"] * df["contrast"]
        X["logit_conf_x_sharpness"] = X["logit_conf"] * df["sharpness"]
    return X


def fit(args):
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    df = pd.read_csv(os.path.join(args.out, "detections.csv.gz"))
    gt = pd.read_csv(os.path.join(args.out, "gt_counts.csv"))
    print(f"{len(df):,} detections ({df.tp.mean():.1%} correct), {gt.n_gt.sum():,} people, "
          f"{gt.image.nunique():,} images")

    scores = {"yolo_conf": df["conf"].values}
    for kind in ("spec", "blind"):
        s = np.full(len(df), np.nan)
        for fold in (0, 1):
            tr, te = (df.fold != fold).values, (df.fold == fold).values
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
            m.fit(features(df[tr], kind), df.tp[tr])
            s[te] = m.predict_proba(features(df[te], kind))[:, 1]
        scores["survivor_" + kind] = s
        df["S_" + kind] = s
        # final model on everything, for the coefficient table
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
        X = features(df, kind)
        m.fit(X, df.tp)
        lr = m[-1]
        pd.DataFrame({"feature": ["intercept"] + list(X.columns),
                      "weight": [lr.intercept_[0]] + list(lr.coef_[0])}) \
            .to_csv(os.path.join(args.out, f"coefficients_{kind}.csv"), index=False)
        sc = m[0]
        settings_path = os.path.join(args.out, "detect_settings.json")
        with open(os.path.join(args.out, f"reliability_model_{kind}.json"), "w") as f:
            json.dump({"kind": kind, "features": list(X.columns),
                       "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
                       "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
                       "detector": json.load(open(settings_path)) if os.path.exists(settings_path) else {}},
                      f, indent=1)

    # metrics per test set + pooled groups
    groups = {ts: df.test_set == ts for ts in sorted(df.test_set.unique())}
    gts = {ts: int(gt.n_gt[gt.test_set == ts].sum()) for ts in groups}
    pooled = {
        "ALL": (np.ones(len(df), bool), int(gt.n_gt.sum())),
        "ALL_visdrone_degraded": ((df.dataset == "visdrone") & (df.deg_type != "CLEAN"),
                                  int(gt.n_gt[(gt.dataset == "visdrone") & (gt.deg_type != "CLEAN")].sum())),
        "ALL_visdrone_L3_L4": ((df.dataset == "visdrone") & (df.level >= 3),
                               int(gt.n_gt[(gt.dataset == "visdrone") & (gt.level >= 3)].sum())),
    }
    rows = []
    for name, (mask, n_gt) in list(pooled.items()) + [(k, (v, gts[k])) for k, v in groups.items()]:
        mask = np.asarray(mask)
        for sname, s in scores.items():
            r = {"test_set": name, "score": sname, "people": n_gt, "detections": int(mask.sum())}
            r.update(pr_metrics(s[mask], df.tp.values[mask], n_gt))
            rows.append(r)
    met = pd.DataFrame(rows).round(4)
    met.to_csv(os.path.join(args.out, "metrics.csv"), index=False)

    summ = met.pivot(index="test_set", columns="score", values=["P@R80", "P@R90", "AP"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.to_csv(os.path.join(args.out, "summary.csv"))

    df.drop(columns=[]).to_csv(os.path.join(args.out, "scored.csv.gz"), index=False)

    # image-level: survivor likelihood of the most likely detection in the frame
    # (max, not 1 - prod(1 - S): hundreds of weak detections would push that to ~1 in every frame)
    img = df.groupby(["test_set", "image"]).agg(
        p_survivor_yolo=("conf", "max"), p_survivor_spec=("S_spec", "max"),
        p_survivor_blind=("S_blind", "max"), candidates=("conf", "size")).reset_index()
    img = gt.merge(img, on=["test_set", "image"], how="left").fillna(0)
    img.to_csv(os.path.join(args.out, "image_likelihood.csv"), index=False)

    plot(df, gt, scores, args.out)
    show = ["ALL", "ALL_visdrone_degraded", "ALL_visdrone_L3_L4", "visdrone_clean", "sard", "uavsar", "c2a"]
    pd.set_option("display.width", 200)
    print(summ.loc[[s for s in show if s in summ.index]].round(3))


def plot(df, gt, scores, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sets = [s for s in ["visdrone_clean", "visdrone_LOW_LIGHT_L3", "visdrone_MOTION_BLUR_L3",
                        "visdrone_NOISE_CONTRAST_L3", "visdrone_OCCLUSION_L3", "sard", "uavsar", "c2a"]
            if (df.test_set == s).any()]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, ts in zip(axes.flat, sets):
        m = (df.test_set == ts).values
        n_gt = int(gt.n_gt[gt.test_set == ts].sum())
        for sname, s in scores.items():
            o = np.argsort(-s[m], kind="stable")
            t = df.tp.values[m][o]
            ctp = np.cumsum(t)
            prec = np.maximum.accumulate((ctp / np.arange(1, len(t) + 1))[::-1])[::-1]
            ax.plot(ctp / n_gt, prec, label=sname)
        ax.set_title(ts)
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "pr_curves.png"), dpi=120)
    print(f"Saved {os.path.join(out, 'pr_curves.png')}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect")
    d.add_argument("--weights", required=True)
    d.add_argument("--configs", default="configs/test")
    d.add_argument("--out", default="rel")
    d.add_argument("--imgsz", type=int, default=960)
    d.add_argument("--conf", type=float, default=0.01)
    d.add_argument("--device", default="0")
    d.add_argument("--classes", default=None, help="0 for COCO weights")
    d.add_argument("--max-images", type=int, default=0, help="per test set, for a quick test")
    f = sub.add_parser("fit")
    f.add_argument("--out", default="rel")
    args = ap.parse_args()
    detect(args) if args.cmd == "detect" else fit(args)


if __name__ == "__main__":
    main()
