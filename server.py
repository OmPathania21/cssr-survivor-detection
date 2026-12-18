"""
CSSR Survivor Detection: web operator console (FastAPI + static HTML/JS, no Streamlit).

Run:  python server.py            (or: uvicorn server:app --reload)
Open: http://localhost:8000
"""
import io
import os
import tempfile
import uuid
from collections import OrderedDict

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

import engine

WEB = os.path.join(engine.HERE, "web")
app = FastAPI(title="CSSR Survivor Detection", docs_url="/api/docs", openapi_url="/api/openapi.json")
VIDEOS = OrderedDict()          # video id -> {"name", "frames": [{"t", "p", "n", "jpeg"}]}


def read_rgb(data: bytes):
    try:
        pil = Image.open(io.BytesIO(data))
        gps = engine.gps_from_exif(pil)
        return np.array(ImageOps.exif_transpose(pil).convert("RGB")), gps
    except Exception:
        raise HTTPException(400, "Could not read that file as an image")


@app.get("/api/info")
def info():
    return engine.model_info()


@app.post("/api/analyse")
def analyse(file: UploadFile = File(...)):
    rgb, gps = read_rgb(file.file.read())
    return {**engine.analyse(rgb), "gps": gps}


@app.post("/api/video")
def video(file: UploadFile = File(...), every: int = Form(15), show: float = Form(0.25)):
    import cv2
    every = max(1, min(every, 300))
    suffix = os.path.splitext(file.filename or "")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(file.file.read())
    cap = cv2.VideoCapture(tmp.name)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        frames, idx = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % every == 0:
                rgb = np.ascontiguousarray(frame[:, :, ::-1])
                res = engine.analyse(rgb)
                ok_, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                frames.append({"t": idx / fps, "p": res["frame_p"],
                               "n": sum(1 for s in res["scores"] if s >= show), "jpeg": jpg.tobytes()})
            idx += 1
    finally:
        cap.release()
        os.unlink(tmp.name)
    if not frames:
        raise HTTPException(400, "No frames could be read from that video")
    vid = uuid.uuid4().hex[:12]
    VIDEOS[vid] = {"name": file.filename, "frames": frames}
    while len(VIDEOS) > 4:
        VIDEOS.popitem(last=False)
    return {"id": vid, "name": file.filename,
            "frames": [{"t": f["t"], "p": f["p"], "n": f["n"]} for f in frames]}


def _frame(vid, i):
    v = VIDEOS.get(vid)
    if not v or not (0 <= i < len(v["frames"])):
        raise HTTPException(404, "Frame not found (the server keeps the last 4 videos)")
    return v["frames"][i]


@app.get("/api/video/{vid}/frame/{i}.jpg")
def frame_image(vid: str, i: int):
    return Response(_frame(vid, i)["jpeg"], media_type="image/jpeg")


@app.get("/api/video/{vid}/frame/{i}")
def frame_analysis(vid: str, i: int):
    rgb, _ = read_rgb(_frame(vid, i)["jpeg"])
    return {**engine.analyse(rgb), "gps": None}


class Alert(BaseModel):
    source: str
    person_likelihood: float
    candidates_shown: int
    lat: float | None = None
    lon: float | None = None
    note: str = ""


@app.post("/api/alerts")
def post_alert(a: Alert):
    engine.log_alert(a.source, a.person_likelihood, a.candidates_shown, a.lat, a.lon, a.note)
    return {"ok": True}


@app.get("/api/alerts")
def get_alerts():
    return engine.read_alerts()


@app.get("/api/performance")
def performance():
    return engine.performance()


@app.get("/api/pr")
def pr(test_set: str = "ALL"):
    try:
        return engine.pr_curves(test_set)
    except Exception:
        raise HTTPException(404, "No reliability data (rel/ folder) found")


@app.get("/api/operating")
def operating(test_set: str = "ALL", score: str = "S_blind", thr: float = 0.3):
    if score not in ("conf", "S_spec", "S_blind"):
        raise HTTPException(400, "bad score")
    try:
        return engine.operating_point(test_set, score, thr)
    except Exception:
        raise HTTPException(404, "No reliability data (rel/ folder) found")


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
