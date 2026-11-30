"""
Extract UAV-SAR-Human-Detection (Roboflow YOLOv8 export) as a TEST-ONLY set.

Most labels are polygons ("class x1 y1 x2 y2 ..."); they are converted to the
tight bounding box around the polygon. Plain 4-value lines are already boxes.
Decoy objects (chairs, bags) are intentionally unlabelled.

Output:
  UAV_SAR_TEST/images/<name>.jpg     e.g. 15m45d_frame12.jpg  (altitude_angle_frame)
  UAV_SAR_TEST/labels/<name>.txt     class 0 (person) x y w h

Usage:  python3 extract_uavsar.py
"""
import os
import re
import zipfile

ZIP = "downloads/UAV-SAR-Human-Detection-Dataset.v1i.yolov8.zip"
OUT = "UAV_SAR_TEST"


def to_box(values):
    if len(values) == 4:
        return values
    xs, ys = values[0::2], values[1::2]
    x0, x1 = max(0.0, min(xs)), min(1.0, max(xs))
    y0, y1 = max(0.0, min(ys)), min(1.0, max(ys))
    return [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]


def main():
    z = zipfile.ZipFile(ZIP)
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    n_img = n_box = 0
    for img in sorted(n for n in z.namelist() if "/images/" in n and n.lower().endswith(".jpg")):
        stem = re.sub(r"_jpg\.rf\..*", "", img.split("/")[-1])
        lbl = img.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        lines = []
        for l in z.read(lbl).decode().splitlines():
            if l.strip():
                x, y, w, h = to_box(list(map(float, l.split()[1:])))
                lines.append(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
        with open(os.path.join(OUT, "images", stem + ".jpg"), "wb") as f:
            f.write(z.read(img))
        with open(os.path.join(OUT, "labels", stem + ".txt"), "w") as f:
            f.writelines(lines)
        n_img += 1
        n_box += len(lines)
    print(f"{n_img} images, {n_box} person boxes")


if __name__ == "__main__":
    main()
