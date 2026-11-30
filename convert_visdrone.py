"""
Convert original VisDrone2019-DET annotations to single-class YOLO labels.

VisDrone categories kept as `person` (class 0):
  1 = pedestrian  (standing / walking)
  2 = people      (sitting, crouching, lying, riding ...)
Everything else (vehicles, ignored regions = 0, others = 11) is dropped.

Annotation line: x,y,w,h,score,category,truncation,occlusion  (pixels, top-left)

Usage:  python3 convert_visdrone.py
Reads   downloads/visdrone_original/ann/VisDrone2019-DET-{train,val}/annotations
Writes  VisDrone_YOLO/labels/{train,val}       (old labels moved to labels_pedestrian_only/)
"""
import os
import shutil

from PIL import Image

ANN = "downloads/visdrone_original/ann/VisDrone2019-DET-{split}/annotations"
YOLO = "VisDrone_YOLO"
PERSON_CATEGORIES = {1, 2}


def convert(split):
    ann_dir = ANN.format(split=split)
    img_dir = os.path.join(YOLO, "images", split)
    out_dir = os.path.join(YOLO, "labels", split)
    os.makedirs(out_dir, exist_ok=True)
    n_img = n_box = n_skip = 0
    for name in sorted(os.listdir(img_dir)):
        if not name.endswith(".jpg"):
            continue
        stem = name[:-4]
        W, H = Image.open(os.path.join(img_dir, name)).size
        lines = []
        with open(os.path.join(ann_dir, stem + ".txt")) as f:
            for row in f:
                v = row.strip().rstrip(",").split(",")
                if len(v) < 6 or int(v[5]) not in PERSON_CATEGORIES:
                    continue
                x, y, w, h = map(float, v[:4])
                x0, y0 = max(0.0, x), max(0.0, y)               # clip to image
                x1, y1 = min(float(W), x + w), min(float(H), y + h)
                if x1 - x0 < 1 or y1 - y0 < 1:
                    n_skip += 1
                    continue
                lines.append(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                             f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n")
        with open(os.path.join(out_dir, stem + ".txt"), "w") as f:
            f.writelines(lines)
        n_img += 1
        n_box += len(lines)
    print(f"{split}: {n_img} images, {n_box} person boxes, {n_skip} degenerate boxes skipped")


def main():
    old, backup = os.path.join(YOLO, "labels"), os.path.join(YOLO, "labels_pedestrian_only")
    if os.path.isdir(old) and not os.path.exists(backup):
        shutil.move(old, backup)
        print(f"Old labels moved to {backup}")
    for split in ("train", "val"):
        convert(split)


if __name__ == "__main__":
    main()
