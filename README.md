# CSSR Survivor Detection

Finding people in drone and camera images of collapsed-structure search and rescue (CSSR) scenes, using a YOLOv8 detector and a reliability classifier. The repository includes the trained model, an operator web app, the full evaluation results and the project report.

UROP project UR2526CSE937 · Om Pathania and Anisha Singh · Mentor: Dr. J Sujithra

## Results at a glance

The trained model was compared with standard YOLOv8s (pretrained on COCO), at confidence 0.25:

- **UAV-SAR** (real search-and-rescue drone images, never used in training): 95.8% of people found, against 35.9%
- **SARD:** 85.3% against 39.5%
- **VisDrone, clean:** 62.0% against 20.9%
- **Overall F1 on clean test images:** 0.74 (72% of people found, 77% of alarms correct)

Limits:
- The reliability classifier ranks detections almost the same as YOLO's own confidence, so it gives no real gain.
- The model misses close-range people and body parts in rubble.
- It has not been tested on real people in real collapsed buildings.
- It finds visible people only, and cannot tell whether someone is alive or injured.

The full results are in [reports/CSSR_Survivor_Detection_Report.pdf](reports/CSSR_Survivor_Detection_Report.pdf).

## Quick start: run the app

You need Python 3.10 or newer and about 2 GB of free space for the packages.

**1. Get the code**
```bash
git clone https://github.com/<OmPathania21>/cssr-survivor-detection.git
cd cssr-survivor-detection
```

**2. Create a virtual environment and install the packages**

macOS or Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**3. Start the app**
```bash
python server.py
```
Open http://localhost:8000 in your browser (works on phones and tablets too: set `HOST=0.0.0.0` to reach it from another device on your network; the Camera tab needs https or localhost). Press **Ctrl + C** in the terminal to stop it.

The previous Streamlit console is still available with `streamlit run app.py`.

**4. Try it**
- **Live analysis:** upload images from the `samples/` folder, a video, or a camera photo.
- **Model performance:** interactive charts of all the results.
- **How it works:** the method explained.

For best results, use drone-style images like the samples. The model was trained on people seen from above, so close-up selfies will not work well.

**Using a phone:** connect the phone to the same Wi-Fi network and open the **Network URL** that the terminal prints.

## How it works

1. **Detector:** YOLOv8s, fine-tuned at 960 px, keeps every detection with confidence 0.01 or more, so few people are missed.
2. **Reliability classifier:** a logistic regression that estimates whether each detection is a real person, from its confidence, box shape and image conditions.
3. **Person likelihood:** the classifier's probability, used to rank candidates and raise alerts.
4. **Operator:** a person reviews each alert and confirms it.

## Repository layout

| Path | What it is |
|---|---|
| `server.py`, `engine.py`, `web/` | Operator web app: FastAPI backend and a responsive HTML/JS front end (no Streamlit) |
| `app.py` | Previous Streamlit operator app (kept for reference) |
| `reliability.py` | Records detections, fits the reliability classifier and compares scores |
| `train.py`, `evaluate.py` | Train a model; score it on all test sets |
| `make_degraded.py` | Adds low light, blur, noise and occlusion at four levels |
| `make_configs.py` | Writes the dataset configuration files |
| `convert_visdrone.py`, `extract_*.py` | Prepare each dataset in YOLO format |
| `models/` | The trained detector (`best.pt`) and the reliability model used by the app |
| `results/`, `rel/` | Evaluation results and reliability analysis |
| `samples/` | Demo images for the app |
| `kaggle/` | Kaggle notebooks for training, the reliability run and the rubble experiment |
| `kaggle_output*/` | Training charts and results from Kaggle |
| `reports/` | Project report (PDF and Word), presentation, figures and checks |
| `DATA_SOURCES.md` | Where every dataset comes from and how to download it |

## Reproducing the results

The app works without any datasets. To retrain or re-evaluate:

1. **Get the data:** follow [DATA_SOURCES.md](DATA_SOURCES.md). The prepared datasets are on Kaggle, and the original public sources and preparation scripts are listed there.
2. **Train:** training ran on a Kaggle T4 GPU and took about 7 hours. Import `kaggle/project3_train.ipynb` into Kaggle, attach the dataset, set `QUICK_TEST = False` and use **Save & Run All**.
3. **Reliability analysis:** import `kaggle/project3_reliability.ipynb`, attach the dataset and the training output, and run it (about 40 minutes).

To prepare the data locally instead:
```bash
python3 convert_visdrone.py
python3 make_degraded.py --split all
python3 make_configs.py
python3 train.py --data configs/train_all.yaml --imgsz 960 --cache ram
```

## Datasets

- **VisDrone:** Vision Meets Drones
- **C2A:** Combination to Application (disaster scenes with pasted people)
- **SARD:** Search and Rescue image Dataset
- **UAV-SAR:** UAV Search and Rescue human detection dataset (test only)
- **Rubble and Person Detection:** Roboflow composites (used only in the rubble experiment)

Each dataset keeps its own licence. See [DATA_SOURCES.md](DATA_SOURCES.md) for links.
