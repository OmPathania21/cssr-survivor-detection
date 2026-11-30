"""
Evaluate one trained model on every test set and write a results table.

Examples:
  python evaluate.py --weights runs/yolov8s_all/weights/best.pt --name yolov8s_all
  python evaluate.py --weights yolov8s.pt --name coco_pretrained --classes 0   # "before training" baseline

Output: <out>/<name>.csv with one row per test set.
  P_bestF1, R_bestF1   precision/recall at the threshold Ultralytics picks (max F1)
  R_max                recall when every detection is kept (conf >= 0.001): the most the detector can find
  P_at_conf, R_at_conf precision/recall at fixed confidence thresholds 0.25 / 0.10 / 0.05
  P_at_R50/70/80/90    best precision while keeping recall >= 50/70/80/90 % (blank if never reached)
  mAP50, mAP50_95, ms_per_image
"""
import argparse
import csv
import glob
import os

import numpy as np
from ultralytics import YOLO

CONFS = [0.25, 0.10, 0.05]
RECALL_TARGETS = [0.5, 0.7, 0.8, 0.9]


def n_images(cfg):
    for line in open(cfg):
        if line.startswith("test:"):
            return len(os.listdir(line.split(":", 1)[1].strip().strip('"')))
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True, help="label for this model in the results table")
    ap.add_argument("--configs", default="configs/test", help="folder with test-set YAMLs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--classes", default=None,
                    help="for COCO weights use 0 (= person) so other classes are ignored")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    model = YOLO(args.weights)
    classes = [int(c) for c in args.classes.split(",")] if args.classes else None
    rows = []
    for cfg in sorted(glob.glob(os.path.join(args.configs, "*.yaml"))):
        test_set = os.path.splitext(os.path.basename(cfg))[0]
        r = model.val(data=cfg, split="test", imgsz=args.imgsz, batch=args.batch,
                      device=args.device, conf=0.001, iou=0.6, max_det=1000, classes=classes,
                      plots=False, verbose=False,
                      project=os.path.join(args.out, "val_runs"), name=f"{args.name}_{test_set}",
                      exist_ok=True)
        b = r.box
        px = np.asarray(b.px)                      # confidence grid 0..1 (1000 points)
        pc = np.asarray(b.p_curve).reshape(-1, len(px))[0] if len(b.p_curve) else np.zeros_like(px)
        rc = np.asarray(b.r_curve).reshape(-1, len(px))[0] if len(b.r_curve) else np.zeros_like(px)
        row = {
            "model": args.name,
            "test_set": test_set,
            "images": n_images(cfg),
            "people": int(r.nt_per_class.sum()) if getattr(r, "nt_per_class", None) is not None else "",
            "P_bestF1": round(float(b.mp), 4),
            "R_bestF1": round(float(b.mr), 4),
            "R_max": round(float(rc.max()), 4),
        }
        for c in CONFS:
            i = int(np.searchsorted(px, c))
            row[f"P@conf{c:.2f}"] = round(float(pc[i]), 4)
            row[f"R@conf{c:.2f}"] = round(float(rc[i]), 4)
        for t in RECALL_TARGETS:
            ok = rc >= t
            row[f"P@R{int(t * 100)}"] = round(float(pc[ok].max()), 4) if ok.any() else ""
        row["mAP50"] = round(float(b.map50), 4)
        row["mAP50_95"] = round(float(b.map), 4)
        row["ms_per_image"] = round(float(r.speed.get("inference", 0)), 2)
        rows.append(row)
        print(f"{test_set:28s} R_max={row['R_max']:.3f} R@0.10={row['R@conf0.10']:.3f} "
              f"P@0.10={row['P@conf0.10']:.3f} mAP50={row['mAP50']:.3f}", flush=True)

    path = os.path.join(args.out, f"{args.name}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
