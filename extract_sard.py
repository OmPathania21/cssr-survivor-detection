"""
Extract SARD (Roboflow export, no preprocessing/augmentation) and re-split it
by blocks of consecutive frames, to avoid near-duplicate video frames ending up
in both train and test.

  frame number = N in 'gssN_jpg.rf.<hash>.jpg'
  block        = N // BLOCK
  test if block % 5 == TEST_REMAINDER  (~20% of frames), else train
  frames within GAP numbers of a train/test boundary are dropped

Output:
  SARD_CLEAN/{train,test}/images/gssN.jpg
  SARD_CLEAN/{train,test}/labels/gssN.txt        class 0 (person) x y w h
  SARD_CLEAN/{train,test}/labels_pose/gssN.txt   pose_id x y w h   (see pose_classes.txt)
  SARD_CLEAN/manifest.csv

Usage:  python3 extract_sard.py
"""
import csv
import os
import re
import zipfile

ZIP = "downloads/SARD.v1i.yolov8.zip"
OUT = "SARD_CLEAN"
BLOCK = 100
TEST_REMAINDER = 2
GAP = 3


def split_of(n):
    return "test" if (n // BLOCK) % 5 == TEST_REMAINDER else "train"


def main():
    z = zipfile.ZipFile(ZIP)
    yaml = z.read("data.yaml").decode()
    names = [s.strip().strip("'\"") for s in re.search(r"names:\s*\[(.*?)\]", yaml).group(1).split(",")]

    for sp in ("train", "test"):
        for sub in ("images", "labels", "labels_pose"):
            os.makedirs(os.path.join(OUT, sp, sub), exist_ok=True)
    with open(os.path.join(OUT, "pose_classes.txt"), "w") as f:
        f.writelines(f"{i} {n}\n" for i, n in enumerate(names))

    images = [n for n in z.namelist() if "/images/" in n and n.lower().endswith(".jpg")]
    rows, counts = [], {"train": 0, "test": 0, "dropped_gap": 0}
    for img in sorted(images):
        base = img.split("/")[-1]
        n = int(re.match(r"gss(\d+)_jpg", base).group(1))
        sp = split_of(n)
        if any(split_of(m) != sp for m in range(max(0, n - GAP), n + GAP + 1)):
            counts["dropped_gap"] += 1
            rows.append(["dropped_gap", n, img])
            continue
        lbl = img.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        pose_lines = [l for l in z.read(lbl).decode().splitlines() if l.strip()]
        stem = f"gss{n}"
        with open(os.path.join(OUT, sp, "images", stem + ".jpg"), "wb") as f:
            f.write(z.read(img))
        with open(os.path.join(OUT, sp, "labels_pose", stem + ".txt"), "w") as f:
            f.writelines(l + "\n" for l in pose_lines)
        with open(os.path.join(OUT, sp, "labels", stem + ".txt"), "w") as f:
            f.writelines("0 " + l.split(maxsplit=1)[1] + "\n" for l in pose_lines)
        counts[sp] += 1
        rows.append([sp, n, img])

    with open(os.path.join(OUT, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "frame", "source_in_zip"])
        w.writerows(rows)
    print(counts)


if __name__ == "__main__":
    main()
