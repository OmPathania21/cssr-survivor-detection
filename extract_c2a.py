"""
Extract a CSSR-focused subset of C2A straight from the zip (no full unzip).

  train: 750 collapsed_building + 250 each of fire / flood / traffic_incident  (from C2A train)
  test : 300 collapsed_building                                               (from C2A test)

Output (YOLO format, single class `person`):
  C2A_SUBSET/{train,test}/images/*.png
  C2A_SUBSET/{train,test}/labels/*.txt         class x y w h
  C2A_SUBSET/{train,test}/labels_pose/*.txt    class x y w h pose
      pose: 0=bent 1=kneeling 2=lying 3=sitting 4=upright
  C2A_SUBSET/manifest.csv

Usage:  python3 extract_c2a.py
"""
import csv
import os
import random
import re
import zipfile

ZIP = "downloads/C2A_Dataset.zip"
ROOT = "new_dataset3"
OUT = "C2A_SUBSET"
SEED = 42
PLAN = {
    "train": {"collapsed_building": 750, "fire": 250, "flood": 250, "traffic_incident": 250},
    "test": {"collapsed_building": 300},
}


def scene_of(name):
    return re.sub(r"_image\d+.*", "", name)


def main():
    z = zipfile.ZipFile(ZIP)
    names = set(z.namelist())
    rng = random.Random(SEED)
    rows = []
    for split, quota in PLAN.items():
        for sub in ("images", "labels", "labels_pose"):
            os.makedirs(os.path.join(OUT, split, sub), exist_ok=True)
        prefix = f"{ROOT}/{split}/images/"
        imgs = sorted(os.path.basename(n) for n in names
                      if n.startswith(prefix) and n.endswith(".png"))
        for scene, k in quota.items():
            pool = [n for n in imgs if scene_of(n) == scene]
            for img in sorted(rng.sample(pool, k)):
                stem = img[:-4]
                files = {
                    "images": (f"{ROOT}/{split}/images/{img}", img),
                    "labels": (f"{ROOT}/{split}/labels/{stem}.txt", stem + ".txt"),
                    "labels_pose": (f"{ROOT}/All labels with Pose information/labels/{stem}.txt",
                                    stem + ".txt"),
                }
                for sub, (src, dst) in files.items():
                    with open(os.path.join(OUT, split, sub, dst), "wb") as f:
                        f.write(z.read(src))
                rows.append([split, scene, img])
        print(f"{split}: {sum(quota.values())} images extracted")
    with open(os.path.join(OUT, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "scene", "image"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
