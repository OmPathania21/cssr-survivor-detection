"""
Generate CSSR-style degraded copies of VisDrone (YOLO format).

  test/  <- ALL VisDrone val images, every type x level   (for stress testing)
  train/ <- 100 different VisDrone train images per type x level (for training)

Images are degraded, labels are copied unchanged (same people, same boxes).
Every image gets its own seeded RNG, so re-running gives identical output.

Usage:
  python3 make_degraded.py                   # build everything
  python3 make_degraded.py --split test --src /data/VisDrone_YOLO --out /tmp/VisDrone_DEGRADED
                                             # only the stress-test sets, custom folders (Kaggle)
"""
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

SRC = "VisDrone_YOLO"
OUT = "VisDrone_DEGRADED"
TRAIN_PER_SET = 100
SEED = 42
TYPES = ["LOW_LIGHT", "MOTION_BLUR", "NOISE_CONTRAST", "OCCLUSION"]
LEVELS = [1, 2, 3, 4]

# Severity parameters, index 0..3 = level 1..4
PARAMS = {
    "LOW_LIGHT": {               # collapsed interior / night
        "brightness": [0.65, 0.45, 0.32, 0.22],
        "gamma":      [1.2, 1.4, 1.6, 1.8],
        "noise_std":  [2, 4, 6, 8],          # dark images are noisy
    },
    "MOTION_BLUR": {             # drone movement / shake
        "length_px_at_1400w": [5, 9, 15, 23],  # scaled to image width
    },
    "NOISE_CONTRAST": {          # dust / haze
        "contrast":   [0.80, 0.65, 0.50, 0.35],
        "dust_alpha": [0.10, 0.20, 0.30, 0.40],
        "noise_std":  [5, 10, 15, 22],
        "dust_rgb":   [180, 165, 140],
    },
    "OCCLUSION": {               # debris partly covering people
        "frac_people_occluded": [0.30, 0.50, 0.70, 0.90],
        "box_coverage":         [0.20, 0.35, 0.50, 0.65],
        "background_debris":    [2, 4, 6, 8],   # extra clutter patches
        "drop_label_if_hidden": 0.75,           # person >75% covered -> label removed
    },
}


def rng_for(*parts):
    h = hashlib.sha256(("|".join(map(str, parts)) + f"|{SEED}").encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def read_labels(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [list(map(float, l.split()[1:5])) for l in f if l.strip()]


def add_noise(img, std, rng):
    """Mostly brightness noise (like a real sensor), with a little colour noise."""
    h, w, _ = img.shape
    lum = rng.normal(0, std, (h, w, 1))
    col = rng.normal(0, std * 0.3, (h, w, 3))
    return img + lum + col


def low_light(img, i, rng, **_):
    p = PARAMS["LOW_LIGHT"]
    out = 255.0 * (img / 255.0) ** p["gamma"][i] * p["brightness"][i]
    out *= np.array([0.92, 0.96, 1.08])     # slight cool cast
    return add_noise(out, p["noise_std"][i], rng)


def motion_blur(img, i, rng, **_):
    h, w, _ = img.shape
    length = max(2, round(PARAMS["MOTION_BLUR"]["length_px_at_1400w"][i] * w / 1400))
    ang = rng.uniform(0, np.pi)
    pad = length
    padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    acc = np.zeros_like(img)
    for k in range(length):
        t = k - (length - 1) / 2
        dx, dy = round(t * np.cos(ang)), round(t * np.sin(ang))
        acc += padded[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
    return acc / length


def noise_contrast(img, i, rng, **_):
    p = PARAMS["NOISE_CONTRAST"]
    mean = img.mean(axis=(0, 1), keepdims=True)
    out = img * p["contrast"][i] + mean * (1 - p["contrast"][i])
    a = p["dust_alpha"][i]
    out = out * (1 - a) + np.array(p["dust_rgb"], float) * a
    return add_noise(out, p["noise_std"][i], rng)


def rubble_texture(h, w, rng):
    """Grey/brown multi-scale noise that looks like broken concrete/debris."""
    base = np.array([[120, 115, 105], [95, 88, 78], [140, 130, 115], [80, 75, 70]], float)
    color = base[rng.integers(len(base))] + rng.normal(0, 10, 3)
    tex = np.zeros((h, w))
    for scale, amp in ((max(h, w) // 3 + 1, 30), (6, 18), (2, 10)):
        sh, sw = max(1, h // scale + 1), max(1, w // scale + 1)
        small = rng.normal(0, 1, (sh, sw)).astype(np.float32)
        tex += amp * np.asarray(Image.fromarray(small).resize((w, h), Image.BILINEAR))
    out = color[None, None, :] + tex[:, :, None]
    speck = rng.random((h, w)) < 0.04                      # dark gaps between chunks
    out[speck] *= 0.45
    return out


def occlusion(img, i, rng, boxes):
    p = PARAMS["OCCLUSION"]
    H, W, _ = img.shape
    out = img.copy()
    hidden = np.zeros((H, W), bool)
    cov = p["box_coverage"][i]
    for (xc, yc, bw, bh) in boxes:
        if rng.random() > p["frac_people_occluded"][i]:
            continue
        x0, y0 = (xc - bw / 2) * W, (yc - bh / 2) * H
        x1, y1 = (xc + bw / 2) * W, (yc + bh / 2) * H
        side = rng.choice(["bottom", "top", "left", "right"], p=[0.5, 0.1, 0.2, 0.2])
        ext = 0.5 * rng.random()                           # debris spills beyond the box
        if side in ("bottom", "top"):
            d = (y1 - y0) * cov
            px0, px1 = x0 - (x1 - x0) * ext, x1 + (x1 - x0) * ext
            py0, py1 = (y1 - d, y1 + d * ext) if side == "bottom" else (y0 - d * ext, y0 + d)
        else:
            d = (x1 - x0) * cov
            py0, py1 = y0 - (y1 - y0) * ext, y1 + (y1 - y0) * ext
            px0, px1 = (x0 - d * ext, x0 + d) if side == "left" else (x1 - d, x1 + d * ext)
        px0, py0 = int(max(0, px0)), int(max(0, py0))
        px1, py1 = int(min(W, np.ceil(px1))), int(min(H, np.ceil(py1)))
        if px1 - px0 >= 1 and py1 - py0 >= 1:
            out[py0:py1, px0:px1] = rubble_texture(py1 - py0, px1 - px0, rng)
            hidden[py0:py1, px0:px1] = True
    for _ in range(p["background_debris"][i]):            # clutter that is NOT a person
        pw, ph = int(W * rng.uniform(0.03, 0.10)), int(H * rng.uniform(0.03, 0.10))
        px, py = int(rng.integers(0, W - pw)), int(rng.integers(0, H - ph))
        out[py:py + ph, px:px + pw] = rubble_texture(ph, pw, rng)
        hidden[py:py + ph, px:px + pw] = True
    keep = []
    for k, (xc, yc, bw, bh) in enumerate(boxes):
        x0, y0 = int(max(0, (xc - bw / 2) * W)), int(max(0, (yc - bh / 2) * H))
        x1, y1 = int(min(W, np.ceil((xc + bw / 2) * W))), int(min(H, np.ceil((yc + bh / 2) * H)))
        region = hidden[y0:y1, x0:x1]
        if region.size == 0 or region.mean() <= p["drop_label_if_hidden"]:
            keep.append(k)
    return out, keep


FUNCS = {"LOW_LIGHT": low_light, "MOTION_BLUR": motion_blur,
         "NOISE_CONTRAST": noise_contrast, "OCCLUSION": occlusion}


def job(args):
    split_src, split_out, typ, lvl, name = args
    stem = os.path.splitext(name)[0]
    src_img = os.path.join(SRC, "images", split_src, name)
    src_lbl = os.path.join(SRC, "labels", split_src, stem + ".txt")
    d = os.path.join(OUT, split_out, typ, f"level_{lvl}")
    rng = rng_for(split_out, typ, lvl, name)
    img = np.asarray(Image.open(src_img).convert("RGB"), dtype=np.float32)
    out = FUNCS[typ](img, lvl - 1, rng, boxes=read_labels(src_lbl))
    dst_lbl = os.path.join(d, "labels", stem + ".txt")
    dropped = 0
    if typ == "OCCLUSION":
        out, keep = out
        lines = open(src_lbl).read().split("\n") if os.path.exists(src_lbl) else []
        lines = [l for l in lines if l.strip()]
        with open(dst_lbl, "w") as f:
            f.writelines(lines[k] + "\n" for k in keep)
        dropped = len(lines) - len(keep)
    else:
        copy_label(src_lbl, dst_lbl)
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(
        os.path.join(d, "images", name), quality=95)
    return split_out, typ, lvl, name, dropped


def _init_worker(src, out):
    global SRC, OUT
    SRC, OUT = src, out


def copy_label(src_lbl, dst_lbl):
    if os.path.exists(src_lbl):
        shutil.copy(src_lbl, dst_lbl)
    else:
        open(dst_lbl, "w").close()


def build_jobs(split="all"):
    val = sorted(f for f in os.listdir(os.path.join(SRC, "images", "val")) if f.endswith(".jpg"))
    train = sorted(f for f in os.listdir(os.path.join(SRC, "images", "train")) if f.endswith(".jpg"))
    # training sources: only images that contain people, a different 100 per set
    train = [f for f in train
             if read_labels(os.path.join(SRC, "labels", "train", f[:-4] + ".txt"))]
    random.Random(SEED).shuffle(train)
    jobs, k = [], 0
    for typ in TYPES:
        for lvl in LEVELS:
            for d in ("train", "test"):
                for sub in ("images", "labels"):
                    os.makedirs(os.path.join(OUT, d, typ, f"level_{lvl}", sub), exist_ok=True)
            if split in ("all", "test"):
                jobs += [("val", "test", typ, lvl, n) for n in val]
            if split in ("all", "train"):
                jobs += [("train", "train", typ, lvl, n) for n in train[k:k + TRAIN_PER_SET]]
            k += TRAIN_PER_SET
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-only", action="store_true")
    ap.add_argument("--split", choices=["all", "test", "train"], default="all")
    ap.add_argument("--src", default=SRC, help="VisDrone YOLO folder (images/, labels/)")
    ap.add_argument("--out", default=OUT, help="output folder")
    args = ap.parse_args()
    _init_worker(args.src, args.out)
    jobs = build_jobs(args.split)
    pool = dict(initializer=_init_worker, initargs=(args.src, args.out))

    if args.labels_only:
        # Unsafe: if labels changed, the set of training images "with people" changes too, so the
        # random selection shifts. Regenerate instead (delete the output folder and run without flags).
        raise SystemExit("--labels-only is disabled; regenerate with: python3 make_degraded.py")
        occ = [j for j in jobs if j[2] == "OCCLUSION"]
        with ProcessPoolExecutor(**pool) as ex:
            list(ex.map(job, occ, chunksize=8))
        for split_src, split_out, typ, lvl, name in jobs:
            if typ == "OCCLUSION":
                continue
            stem = name[:-4]
            copy_label(os.path.join(SRC, "labels", split_src, stem + ".txt"),
                       os.path.join(OUT, split_out, typ, f"level_{lvl}", "labels", stem + ".txt"))
        print(f"Re-copied labels; regenerated {len(occ)} occlusion images.")
        return

    print(f"Generating {len(jobs)} images ...")
    dropped = {}
    with ProcessPoolExecutor(**pool) as ex:
        for n, (_, typ, lvl, name, d) in enumerate(ex.map(job, jobs, chunksize=8), 1):
            dropped[(typ, lvl, name)] = d
            if n % 1000 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)

    manifest = "manifest.csv" if args.split == "all" else f"manifest_{args.split}.csv"
    with open(os.path.join(OUT, manifest), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "type", "level", "source_split", "image", "labels_dropped"])
        for split_src, split_out, typ, lvl, name in jobs:
            w.writerow([split_out, typ, lvl, split_src, name, dropped[(typ, lvl, name)]])
    with open(os.path.join(OUT, "params.json"), "w") as f:
        json.dump({"seed": SEED, "train_per_set": TRAIN_PER_SET, "params": PARAMS}, f, indent=2)
    print("Done.")


if __name__ == "__main__":
    main()
