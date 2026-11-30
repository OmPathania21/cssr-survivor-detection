"""
Does the rubble model detect real close-range people, or did it learn paste marks?

  A real_closeup   real labelled people cropped so they fill about 40% of the frame
  B real_partial   the same, with only the top half of the person in the frame
  C empty_patch    rubble composites with the pasted person replaced by a jagged
                   patch of plain rubble from the same image. A detection there is
                   a response to the patch, because no person remains.

Real people come from UAV-SAR and SARD test images (not used for training the detector
on those images). Results: reports/closeup_check.csv
"""
import csv, os, random, sys, time
import numpy as np
from PIL import Image
sys.path.insert(0, os.getcwd())
from ultralytics import YOLO
from reliability import iou_matrix, load_gt

N = 200
OUT = "reports/closeup_check.csv"
rnd = random.Random(42)
np_rng = np.random.default_rng(42)

def real_people():
    items = []
    for folder, lab in [("UAV_SAR_TEST/images", "UAV_SAR_TEST/labels"), ("SARD_CLEAN/test/images", "SARD_CLEAN/test/labels")]:
        for n in sorted(os.listdir(folder)):
            st = os.path.splitext(n)[0]
            with Image.open(f"{folder}/{n}") as im: w, h = im.size
            for b in load_gt(f"{lab}/{st}.txt", w, h):
                if min(b[2]-b[0], b[3]-b[1]) >= 30: items.append((f"{folder}/{n}", b))
    rnd.shuffle(items)
    return items

def crop_full(path, b):
    im = Image.open(path).convert("RGB"); bw, bh = b[2]-b[0], b[3]-b[1]; s = int(max(bw, bh)/0.4)
    cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2; x0, y0 = int(cx-s/2), int(cy-s/2)
    if x0 < 0 or y0 < 0 or x0+s > im.width or y0+s > im.height: return None
    return im.crop((x0, y0, x0+s, y0+s)), np.array([[b[0]-x0, b[1]-y0, b[2]-x0, b[3]-y0]])

def crop_top(path, b):
    im = Image.open(path).convert("RGB"); bw, bh = b[2]-b[0], (b[3]-b[1])/2; s = int(max(bw, bh)/0.4)
    cx = (b[0]+b[2])/2; y1 = int(b[1]+bh); x0, y0 = int(cx-s/2), y1-s
    if x0 < 0 or y0 < 0 or x0+s > im.width or y1 > im.height: return None
    return im.crop((x0, y0, x0+s, y1)), np.array([[b[0]-x0, b[1]-y0, b[2]-x0, y1-y0]])

def empty_patch(name):
    st = os.path.splitext(name)[0]
    im = Image.open(f"RUBBLE_COMPOSITE/test/images/{name}").convert("RGB"); W, H = im.size
    g = load_gt(f"RUBBLE_COMPOSITE/test/labels/{st}.txt", W, H)
    if not len(g): return None
    x1, y1, x2, y2 = [int(v) for v in g[0]]; w, h = x2-x1, y2-y1
    if w < 8 or h < 8: return None
    for _ in range(40):
        sx, sy = rnd.randint(0, max(0, W-w)), rnd.randint(0, max(0, H-h))
        if sx+w <= x1 or sx >= x2 or sy+h <= y1 or sy >= y2: break
    else:
        return None
    a = np.array(im); src = a[sy:sy+h, sx:sx+w].copy()
    m = np.ones((h, w), bool); d = 5                       # jagged edge, like a rough cut-out
    t = np_rng.integers(0, d, w); b = np_rng.integers(0, d, w); l = np_rng.integers(0, d, h); r = np_rng.integers(0, d, h)
    for i in range(w): m[:t[i], i] = False; m[h-b[i]:, i] = False
    for j in range(h): m[j, :l[j]] = False; m[j, w-r[j]:] = False
    roi = a[y1:y2, x1:x2]; roi[m] = src[m]
    return Image.fromarray(a), g[:1]

def build(fn, source):
    out = []
    for s in source:
        r = fn(*s) if isinstance(s, tuple) else fn(s)
        if r is not None: out.append(r)
        if len(out) == N: break
    return out

t0 = time.time()
people = real_people(); print("real people available", len(people), flush=True)
rub = sorted(os.listdir("RUBBLE_COMPOSITE/test/images")); rnd.shuffle(rub)
SETS = {"real_closeup": build(crop_full, people), "real_partial": build(crop_top, people), "empty_patch": build(empty_patch, rub)}
print({k: len(v) for k, v in SETS.items()}, f"{time.time()-t0:.0f}s", flush=True)
MODELS = [("new_rubble", "kaggle_output_rubble/runs/yolov8s_all_rubble/weights/best.pt", None), ("current", "models/best.pt", None), ("coco", "yolov8s.pt", [0])]
rows = []
for mn, w, cl in MODELS:
    m = YOLO(w)
    for sn, items in SETS.items():
        c = []
        for im, g in items:
            r = m.predict(np.array(im)[:, :, ::-1].copy(), conf=.01, iou=.6, imgsz=960, max_det=1000, classes=cl, device="mps", verbose=False)[0]
            x = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy()
            ov = iou_matrix(x, g).max(1) if len(x) else np.zeros(0)
            c.append([float(cf[ov >= t].max()) if (ov >= t).any() else 0.0 for t in (.5, .3)] + [int((cf >= .25).sum())])
        c = np.array(c); n = len(c)
        row = dict(model=mn, test=sn, images=n, hit_iou50_conf25=round(float((c[:, 0] >= .25).mean()), 3), hit_iou30_conf25=round(float((c[:, 1] >= .25).mean()), 3),
                   hit_iou30_conf10=round(float((c[:, 1] >= .10).mean()), 3), hit_iou30_conf01=round(float((c[:, 1] >= .01).mean()), 3),
                   median_score_iou30=round(float(np.median(c[:, 1])), 3), dets_per_image_conf25=round(float(c[:, 2].mean()), 2))
        rows.append(row); print(row, f"{time.time()-t0:.0f}s", flush=True)
        with open(OUT, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(row)); wr.writeheader(); wr.writerows(rows)
print("done", f"{time.time()-t0:.0f}s", flush=True)
