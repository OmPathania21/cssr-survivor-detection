"""
Extract the "Person in Rubble" composites from the Roboflow export (fork of
"Rubble and Person Detection", no preprocessing/augmentation) and re-split them
by background photo, so a background is never in both train and test.

  name = <index>_<background>_<x>_<y>_jpg.rf.<hash>.jpg
  test if sha256(background) % 5 == 0 (~20% of backgrounds), else train

Only images whose labels are Person in Rubble (class 1) are kept. The Person images
look like VisDrone and the Rubble images are satellite views, so both are excluded.
Images are composites: people or body parts pasted onto rubble photos.

Output:
  RUBBLE_COMPOSITE/{train,test}/images/<index>_<background>_<x>_<y>.jpg
  RUBBLE_COMPOSITE/{train,test}/labels/<same>.txt     class 0 (person) x y w h
  RUBBLE_COMPOSITE/manifest.csv

Usage:  python3 extract_rubble.py
"""
import csv
import glob
import hashlib
import os
import re
import zipfile

ZIP = glob.glob("downloads/Rubble and Person Detection*.zip")[0]
OUT = "RUBBLE_COMPOSITE"
CLASS = 1
NAME = re.compile(r"^(\d+)_(.+)_(\d+)_(\d+)_jpg\.rf\.[^.]+$")


def split_of(background):
    return "test" if int(hashlib.sha256(background.encode()).hexdigest(), 16) % 5 == 0 else "train"


def main():
    z = zipfile.ZipFile(ZIP)
    for sp in ("train", "test"):
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(OUT, sp, sub), exist_ok=True)
    rows, counts, seen, skipped = [], {"train": 0, "test": 0}, {}, {"duplicate": 0, "bad_name": 0}
    for lbl in sorted(n for n in z.namelist() if "/labels/" in n and n.endswith(".txt")):
        lines = [l.split() for l in z.read(lbl).decode().splitlines() if l.strip()]
        if not lines or any(int(l[0]) != CLASS for l in lines):
            continue
        base = os.path.basename(lbl)[:-4]
        m = NAME.match(base)
        if not m:
            skipped["bad_name"] += 1
            continue
        img = lbl.replace("/labels/", "/images/")[:-4] + ".jpg"
        data = z.read(img)
        digest = hashlib.md5(data).hexdigest()
        if digest in seen:                       # byte-identical copy
            skipped["duplicate"] += 1
            continue
        seen[digest] = base
        background = m.group(2)
        sp = split_of(background)
        stem = re.sub(r"_jpg\.rf\.[^.]+$", "", base)
        with open(os.path.join(OUT, sp, "images", stem + ".jpg"), "wb") as f:
            f.write(data)
        with open(os.path.join(OUT, sp, "labels", stem + ".txt"), "w") as f:
            f.writelines("0 " + " ".join(l[1:5]) + "\n" for l in lines)
        counts[sp] += 1
        rows.append([sp, background, stem, lbl.split("/")[0]])
    with open(os.path.join(OUT, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "background", "image", "roboflow_split"])
        w.writerows(rows)
    print(counts, skipped)


if __name__ == "__main__":
    main()
