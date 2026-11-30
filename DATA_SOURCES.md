# Data sources and how to get everything back

The large data files were removed from this computer to free space. This file explains where each piece lives and how to restore it.

## 1. Fastest way: our own Kaggle copies

Kaggle account: `ompathania21`.

| What | Where | Contents |
|---|---|---|
| Main prepared data | Kaggle dataset **VisUROP**: https://www.kaggle.com/datasets/ompathania21/visurop | `project3/` with `VisDrone_YOLO`, `VisDrone_DEGRADED/train`, `C2A_SUBSET`, `SARD_CLEAN`, `UAV_SAR_TEST` and all `.py` scripts (the upload of `kaggle/project3_data.zip`, 4.5 GB) |
| Rubble composites | Kaggle dataset **VisUROP Rubble**: https://www.kaggle.com/datasets/ompathania21/visurop-rubble | `RUBBLE_COMPOSITE/{train,test}` (the upload of `kaggle/project3_rubble_data.zip`) |
| Main training run | Kaggle notebook `notebook48412c2fde`, Version 1, Output tab | `runs/yolov8s_all` (`best.pt`), `results/*.csv` |
| Reliability run | Kaggle notebook `notebook3268604602`, Output tab | `rel/` |
| Rubble model run | Kaggle notebook `notebookec7877ac62`, Output tab | `runs/yolov8s_all_rubble`, `results/yolov8s_all_rubble.csv` |

Both datasets are private, so you must be signed in as `ompathania21`. Anisha can be given access from each dataset's settings.

**To restore the local data folders:**
1. Sign in to Kaggle, open **VisUROP** and click **Download** to get a zip.
2. Unzip it, then move the folders inside `project3/` into this project folder (`VisDrone_YOLO`, `VisDrone_DEGRADED`, `C2A_SUBSET`, `SARD_CLEAN`, `UAV_SAR_TEST`).
3. Do the same for **VisUROP Rubble** to get `RUBBLE_COMPOSITE`.

## 2. Folders you can rebuild with our scripts

| Folder | How to rebuild | Time |
|---|---|---|
| `VisDrone_DEGRADED/test` (3.1 GB) | `python3 make_degraded.py --split test` (needs `VisDrone_YOLO`) | About 10 minutes |
| `VisDrone_DEGRADED/train` (0.9 GB) | `python3 make_degraded.py --split train` (needs `VisDrone_YOLO`) | A few minutes |
| `configs/` | `python3 make_configs.py` | Seconds |

`make_degraded.py` uses a fixed seed, so it recreates identical images. The training notebooks rebuild the degraded test images on Kaggle automatically.

## 3. Original public sources

Use these only if the Kaggle copies are lost. Each needs the matching script in this folder.

| Dataset | Full name | Source | Script |
|---|---|---|---|
| VisDrone2019-DET | Vision Meets Drones | Images: https://github.com/VisDrone/VisDrone-Dataset (Task 1, train and val). Original annotations are kept in `downloads/visdrone_original/ann` | `convert_visdrone.py` |
| C2A | Combination to Application | https://www.kaggle.com/datasets/rgbnihal/c2a-dataset ; paper: https://arxiv.org/abs/2408.04922 . Save as `downloads/C2A_Dataset.zip` | `extract_c2a.py` |
| SARD | Search and Rescue image Dataset | Roboflow Universe, forked from `dataset-ay6sw/sard-peykp`. Export a version with **no preprocessing and no augmentation**, YOLOv8 format, saved as `downloads/SARD.v1i.yolov8.zip` | `extract_sard.py` |
| UAV-SAR | UAV Search and Rescue Human Detection Dataset | Roboflow Universe, search "UAV-SAR Human Detection". YOLOv8 export saved as `downloads/UAV-SAR-Human-Detection-Dataset.v1i.yolov8.zip` | `extract_uavsar.py` |
| Rubble and Person Detection | (name of the Roboflow project) | https://universe.roboflow.com/senior-project-r4kzm/rubble-and-person-detection ; our fork: `om-pathania/rubble-and-person-detection-ow22q`, version 1 (no preprocessing, no augmentation). YOLOv8 zip saved in `downloads/` | `extract_rubble.py` |
| MS COCO weights | Microsoft Common Objects in Context | `yolov8s.pt` downloads automatically through Ultralytics | none |

The Roboflow sources above were written from memory of the project. Check the exact workspace names on Roboflow before relying on them.

## 4. What stays on this computer

These are small and needed by the app and the report:

- `app.py`, `reliability.py` and all other `.py` scripts
- `models/` (`best.pt` and the reliability model) used by the app
- `results/`, `rel/` and `reports/` (results, report, PPT and figures)
- `samples/` (demo images for the app)
- `kaggle/*.ipynb` (the Kaggle notebooks)
- `downloads/visdrone_original/` (28 MB of original VisDrone annotations)
- `kaggle_output/runs` and `kaggle_output_rubble/runs` (training charts and both models' weights)

## 5. What each script needs

| Task | Needs these local folders |
|---|---|
| Run the app (`streamlit run app.py`) | `models`, `results`, `rel`, `samples` only |
| Redraw report figures (`reports/make_figures.py`) | `VisDrone_YOLO`, `VisDrone_DEGRADED/test`, `UAV_SAR_TEST`, `SARD_CLEAN`, `rel` |
| Close-up control test (`reports/closeup_check.py`) | `UAV_SAR_TEST`, `SARD_CLEAN`, `RUBBLE_COMPOSITE`, both models |
| Train or evaluate again | Use the Kaggle notebooks with the Kaggle datasets |
