"""FastAPI backend: all linear algebra (projection, QR, SVD, circulant shift) lives
in chord_recognition.py; this file only exposes it over HTTP."""
import io
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import chord_recognition as cr

Method = Literal["A", "B", "C"]     # A hand-built, B SVD-learned, C cosine baseline
STATE: dict = {"B4": None, "svals": None, "cache": {}}


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Train Method B once at startup: pool synthetic chroma, rotate to root C, SVD.
    train = cr.make_training(np.random.default_rng(0), voicings=6, noise=0.05)
    STATE["B4"], STATE["svals"] = cr.learn_B(train, 4)  # top-4 left singular vectors
    yield


app = FastAPI(title="Chord Recognition API", lifespan=lifespan)


def get_bases(method: Method, k: int) -> list[np.ndarray]:
    """Return the 24 orthonormal bases (12 x k) for a method; cached."""
    key = (method, k)
    if key not in STATE["cache"]:
        if method == "A":
            pair = cr.build_A(k)
        elif method == "B":
            pair = [B[:, :k] for B in STATE["B4"]]  # first k singular vectors
        else:   # cosine = rank-1 binary template
            T = cr.cosine_templates()
            pair = [T[0][:, None], T[12][:, None]]
        STATE["cache"][key] = cr.expand_to_24(pair) # circulant shifts, Eq. (7)
    return STATE["cache"][key]


class Frame(BaseModel):
    chroma: list[float] = Field(min_length=12, max_length=12)
    method: Method = "B"
    k: int = Field(3, ge=1, le=4)


@app.post("/api/analyze")
def analyze(f: Frame):
    x = np.array(f.chroma, dtype=float)
    if not np.all(np.isfinite(x)) or np.linalg.norm(x) < 1e-12:
        raise HTTPException(422, "chroma must be finite and non-zero")
    x = x / np.linalg.norm(x)   # unit length
    res = cr.residual_matrix(x[None, :], get_bases(f.method, f.k))[0]   # ||x - Px||^2
    order = np.argsort(res)
    return {"best": int(order[0]), "runner_up": int(order[1]), "residuals": res.tolist()}


@app.post("/api/file")
async def analyze_file(
    audio: UploadFile = File(...),
    method: Method = Query("B"),
    k: int = Query(3, ge=1, le=4),
    window: int = Query(7, ge=1, le=31),
):
    data = await audio.read()
    if len(data) > 20_000_000:
        raise HTTPException(413, "file too large (max 20 MB)")
    try:
        y, _ = librosa.load(io.BytesIO(data), sr=cr.SR, mono=True)
    except Exception as e:
        raise HTTPException(400, f"could not decode audio: {e}")
    X = cr.chroma_frames(y)
    pred = cr.majority_filter(cr.predict_projection(X, get_bases(method, k)), window)
    segs, s = [], 0
    for i in range(1, len(pred) + 1):
        if i == len(pred) or pred[i] != pred[s]:
            segs.append({"start": s * cr.HOP / cr.SR, "end": i * cr.HOP / cr.SR,
                         "chord": cr.chord_name(int(pred[s]))})
            s = i
    return {"segments": segs}


@app.get("/api/info")
def info():
    return {"singular_values": {"major": STATE["svals"][0].tolist(),
                                "minor": STATE["svals"][1].tolist()}}


dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if dist.exists():       # serve the built frontend
    app.mount("/", StaticFiles(directory=dist, html=True), name="web")
