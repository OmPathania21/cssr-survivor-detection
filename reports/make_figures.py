"""
Report figures drawn from the trained model's saved detections (rel/scored.csv.gz).

  fig_scene_views.jpg   one scene: true labels, high-score detections, low-score detections
  fig_score_gallery.jpg random crops: correct and false detections at high and low scores
  fig_degradation.jpg   one typical VisDrone scene under each degradation

Rubble composites are not drawn because some backgrounds may be stock photos.
Usage:  python3 reports/make_figures.py
"""
import os, random, sys
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.getcwd())
from reliability import iou_matrix, load_gt

OUT = "reports/figures"
BLUE, RED, AMBER, GREEN, INK, BG = (42,120,214), (208,59,59), (250,178,25), (12,163,12), (20,20,20), (255,255,255)
def font(s):
    for p in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf"):
        if os.path.exists(p): return ImageFont.truetype(p, s)
    return ImageFont.load_default()
F, FB, FS = font(26), font(32), font(22)
d = pd.read_csv("rel/scored.csv.gz", usecols=["test_set","image","conf","cx","cy","w","h","tp"], dtype={"image":str})
gt = pd.read_csv("rel/gt_counts.csv", dtype={"image":str})
def folder(ts):
    if ts == "visdrone_clean": return "VisDrone_YOLO/images/val", "VisDrone_YOLO/labels/val"
    if ts == "uavsar": return "UAV_SAR_TEST/images", "UAV_SAR_TEST/labels"
    if ts == "sard": return "SARD_CLEAN/test/images", "SARD_CLEAN/test/labels"
    t, l = ts[len("visdrone_"):].rsplit("_L", 1)
    b = f"VisDrone_DEGRADED/test/{t}/level_{l}"
    return b + "/images", b + "/labels"
def load(ts, stem):
    i, l = folder(ts)
    im = Image.open(f"{i}/{stem}.jpg").convert("RGB")
    return im, load_gt(f"{l}/{stem}.txt", *im.size)
def dets(ts, stem, lo=0.0, hi=1.01):
    k = d[(d.test_set == ts) & (d.image == stem) & (d.conf >= lo) & (d.conf < hi)].sort_values("conf", ascending=False)
    return k, np.stack([k.cx-k.w/2, k.cy-k.h/2, k.cx+k.w/2, k.cy+k.h/2], 1) if len(k) else np.zeros((0,4))
def match(x, g, thr=.5):
    tp, used = np.zeros(len(x), bool), np.zeros(len(g), bool)
    if len(x) and len(g):
        iou = iou_matrix(x, g)
        for i in range(len(x)):
            c = np.where(~used & (iou[i] >= thr))[0]
            if len(c): used[c[np.argmax(iou[i, c])]] = True; tp[i] = True
    return tp, used
def rect(dr, b, c, w): dr.rectangle([float(v) for v in b], outline=c, width=w)
def legend(sheet, y, items, x=30):
    dr = ImageDraw.Draw(sheet)
    for c, t in items:
        dr.rectangle([x, y, x+30, y+24], outline=c, width=5); dr.text((x+40, y-2), t, fill=INK, font=F)
        x += 70 + int(dr.textlength(t, font=F)) + 20
def panel(im, boxes, title, sub, W, lw):
    k = W / im.width; p = im.resize((W, int(im.height*k))).copy(); dr = ImageDraw.Draw(p)
    for b, c in boxes: rect(dr, np.array(b)*k, c, lw)
    s = Image.new("RGB", (W, p.height+84), BG); s.paste(p, (0, 84)); dr = ImageDraw.Draw(s)
    dr.text((0, 4), title, fill=INK, font=FB); dr.text((0, 46), sub, fill=(80,80,80), font=FS)
    return s

# ---- scene chosen by rule: 20-60 people, clean recall at 0.25 closest to the 62.0% average
g0 = gt[(gt.test_set == "visdrone_clean") & gt.n_gt.between(20, 60)].copy()
hit = d[(d.test_set == "visdrone_clean") & (d.conf >= .25)].groupby("image").tp.sum()
g0["r"] = g0.image.map(hit).fillna(0) / g0.n_gt
SCENE = g0.assign(gap=(g0.r-.62).abs()).sort_values(["gap","image"]).image.iloc[0]
print("scene", SCENE, "people", int(g0[g0.image==SCENE].n_gt.iloc[0]), "recall", round(float(g0[g0.image==SCENE].r.iloc[0]),3))

# ---- Figure 1
im, g = load("visdrone_clean", SCENE)
kh, xh = dets("visdrone_clean", SCENE, .5); th, uh = match(xh, g)
kl, xl = dets("visdrone_clean", SCENE, .01, .25); _, xall = dets("visdrone_clean", SCENE, .01); tall, _ = match(xall, g)
a = dets("visdrone_clean", SCENE, .01)[0].conf.values
tl = tall[(a < .25)]
W = 1500; lw = 3
P = [panel(im, [(b, GREEN) for b in g], "A. What is actually there", f"{len(g)} labelled people", W, lw),
     panel(im, [(b, BLUE if t else RED) for b, t in zip(xh, th)], "B. High scores: confidence 0.50 or more", f"{int(th.sum())} correct, {int((~th).sum())} false alarms, {int((~uh).sum())} people not found at this threshold", W, lw),
     panel(im, [(b, BLUE if t else RED) for b, t in zip(xl, tl)], "C. Low scores: confidence 0.01 to 0.25", f"{int(tl.sum())} correct, {int((~tl).sum())} false alarms", W, lw)]
H = sum(p.height+30 for p in P)+50; s = Image.new("RGB", (W+60, H), BG); y = 20
legend(s, y-8, [(GREEN,"true label"),(BLUE,"correct detection"),(RED,"false alarm")]); y += 40
for p in P: s.paste(p, (30, y)); y += p.height+30
s.save(f"{OUT}/fig_scene_views.jpg", quality=86)
print("fig1", int(th.sum()), int((~th).sum()), int((~uh).sum()), int(tl.sum()), int((~tl).sum()))

# ---- Figure 2: random crops, boxes at least 40 px on both sides, three real-image sets
rnd = random.Random(42)
pool = d[d.test_set.isin(["visdrone_clean","uavsar","sard"]) & (d.w >= 40) & (d.h >= 40)]
cats = [("High score, correct", (pool.conf >= .6) & (pool.tp == 1), BLUE),
        ("Low score, correct", (pool.conf < .25) & (pool.tp == 1), BLUE),
        ("High score, false alarm", (pool.conf >= .5) & (pool.tp == 0), RED),
        ("Low score, false alarm", (pool.conf < .25) & (pool.tp == 0), RED)]
C = 280; rows = []
for name, m, c in cats:
    k = pool[m]; print(name, len(k))
    idx = list(k.index); rnd.shuffle(idx); idx = idx[:5]
    tiles = []
    for j in idx:
        r = k.loc[j]; im, _ = load(r.test_set, r.image)
        m_ = max(r.w, r.h)*0.9
        box = (int(r.cx-m_), int(r.cy-m_), int(r.cx+m_), int(r.cy+m_))
        t = im.crop(box); sc = C/t.width; t = t.resize((C, C)); dr = ImageDraw.Draw(t)
        rect(dr, [(r.cx-r.w/2-box[0])*sc, (r.cy-r.h/2-box[1])*sc, (r.cx+r.w/2-box[0])*sc, (r.cy+r.h/2-box[1])*sc], c, 4)
        dr.rectangle([0,0,96,36], fill=(255,255,255)); dr.text((6,3), f"{r.conf:.2f}", fill=INK, font=F)
        tiles.append(t)
    rows.append((name, c, tiles))
s = Image.new("RGB", (5*(C+14)+30, len(rows)*(C+56)+20), BG); dr = ImageDraw.Draw(s); y = 10
for name, c, tiles in rows:
    dr.text((16, y), name, fill=INK, font=FB); y += 44
    for i, t in enumerate(tiles): s.paste(t, (16+i*(C+14), y))
    y += C+12
s.save(f"{OUT}/fig_score_gallery.jpg", quality=86)

# ---- Figure 3: same scene, confidence 0.25
TYPES = [("LOW_LIGHT","Low light"),("MOTION_BLUR","Motion blur"),("NOISE_CONTRAST","Noise and contrast"),("OCCLUSION","Occlusion")]
W3 = 900
def fig3panel(ts, title, W):
    im, g = load(ts, SCENE); _, x = dets(ts, SCENE, .25); t, u = match(x, g)
    b = [(q, AMBER) for q in g[~u]] + [(q, BLUE if v else RED) for q, v in zip(x, t)]
    print(title, int(u.sum()), len(g), int((~t).sum()))
    return panel(im, b, title, f"found {int(u.sum())} of {len(g)} labelled people, {int((~t).sum())} false alarms", W, 3)
clean = fig3panel("visdrone_clean", "Clean image", W3)
grid = [[fig3panel(f"visdrone_{c}_L{l}", f"{nm}: level {l}", W3) for l in (2, 4)] for c, nm in TYPES]
h = clean.height
s = Image.new("RGB", (2*(W3+24)+24, 5*(h+24)+70), BG); legend(s, 14, [(BLUE,"found"),(AMBER,"missed"),(RED,"false alarm")])
s.paste(clean, (24, 60))
for r, row in enumerate(grid):
    for c, p in enumerate(row): s.paste(p, (24+c*(W3+24), 60+(r+1)*(h+24)))
s.save(f"{OUT}/fig_degradation.jpg", quality=84)
for f in os.listdir(OUT): print(f, round(os.path.getsize(f"{OUT}/{f}")/1e6,2), "MB", Image.open(f"{OUT}/{f}").size)
