"""
Write YOLO dataset configs (Ultralytics / YOLOv5 format).

Training configs (val = clean VisDrone val, used for checkpoint selection):
  train_all.yaml            VisDrone + VisDrone degraded + C2A + SARD   (main model)
  train_no_c2a.yaml         same, without C2A    (does synthetic C2A help?)
  train_visdrone_only.yaml  VisDrone + VisDrone degraded              (baseline data)

Test configs (<out>/test/*.yaml), never used for training:
  visdrone_clean, visdrone_<TYPE>_L<n> (16), c2a, sard, uavsar

All paths in the YAML files are absolute.

Usage:
  python3 make_configs.py                                   # this Mac / PC: everything in the project folder
  python3 make_configs.py --root /kaggle/input/x/project3 \\
      --degraded-test-root /kaggle/working/VisDrone_DEGRADED --out /kaggle/working/configs
"""
import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))
TYPES = ["LOW_LIGHT", "MOTION_BLUR", "NOISE_CONTRAST", "OCCLUSION"]
LEVELS = [1, 2, 3, 4]

VISDRONE = ["VisDrone_YOLO/images/train"]
DEGRADED = [f"VisDrone_DEGRADED/train/{t}/level_{l}/images" for t in TYPES for l in LEVELS]
C2A = ["C2A_SUBSET/train/images"]
SARD = ["SARD_CLEAN/train/images"]
VAL = "VisDrone_YOLO/images/val"

TRAIN = {
    "train_all": VISDRONE + DEGRADED + C2A + SARD,
    "train_no_c2a": VISDRONE + DEGRADED + SARD,
    "train_visdrone_only": VISDRONE + DEGRADED,
}

TEST = {"visdrone_clean": VAL,
        "c2a": "C2A_SUBSET/test/images",
        "sard": "SARD_CLEAN/test/images",
        "uavsar": "UAV_SAR_TEST/images"}
TEST.update({f"visdrone_{t}_L{l}": f"VisDrone_DEGRADED/test/{t}/level_{l}/images"
             for t in TYPES for l in LEVELS})

FOOTER = "\nnc: 1\nnames: ['person']\n"


def write(path, header, train, val, test=None):
    lines = [f"# {header}", "train:"]
    lines += [f'  - "{p}"' for p in train]
    lines.append(f'val: "{val}"')
    if test:
        lines.append(f'test: "{test}"')
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n" + FOOTER)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=HERE, help="folder containing the dataset folders")
    ap.add_argument("--degraded-test-root", default=None,
                    help="folder containing test/<TYPE>/level_<n> (default: <root>/VisDrone_DEGRADED)")
    ap.add_argument("--out", default=os.path.join(HERE, "configs"))
    args = ap.parse_args()

    def full(rel):
        if args.degraded_test_root and rel.startswith("VisDrone_DEGRADED/test/"):
            return os.path.join(args.degraded_test_root, rel[len("VisDrone_DEGRADED/"):])
        return os.path.join(args.root, rel)

    os.makedirs(os.path.join(args.out, "test"), exist_ok=True)
    for name, train in TRAIN.items():
        write(os.path.join(args.out, f"{name}.yaml"), f"Training set: {name}",
              [full(p) for p in train], full(VAL))
    for name, folder in TEST.items():
        # train/val/test all point to the test folder so any tool's split choice works
        p = full(folder)
        write(os.path.join(args.out, "test", f"{name}.yaml"),
              f"Test set: {name} (evaluation only)", [p], p, p)
    print(f"Wrote {len(TRAIN)} training configs and {len(TEST)} test configs to {args.out}")


if __name__ == "__main__":
    main()
