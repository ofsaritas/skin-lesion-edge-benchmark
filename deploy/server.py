"""Cloud tier: FastAPI service running the large model on GPU and returning a FHIR R4B Bundle.

Start:  python deploy/server.py --model <registry key>   (listens on 127.0.0.1:8000)
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import Response
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "deploy"))
from common import CLASSES, IMG_SIZE, RESULTS, RUNS  # noqa: E402
from fhir_report import build_bundle  # noqa: E402
from metrics import MEL  # noqa: E402
from models import REGISTRY, build  # noqa: E402

app = FastAPI(title="Dermoscopy cloud tier")
STATE = {}


def preprocess(img: Image.Image, mean, std):
    """Same geometry as the training cache: centre square -> 256 -> centre 224."""
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((256, 256), Image.BICUBIC)
    x = np.asarray(img, np.float32)[16:240, 16:240] / 255.0
    x = (x - np.array(mean, np.float32)) / np.array(std, np.float32)
    return x.transpose(2, 0, 1)[None]


def load(key):
    lr = json.loads((RESULTS / "chosen_lr.json").read_text())[key]
    m = build(key, pretrained=False)
    m.load_state_dict(torch.load(RUNS / "main" / f"{key}_lr{lr:g}_s0" / "best.pt", map_location="cpu"))
    cal = json.loads((RESULTS / "calibration.json").read_text())[key]["0"]
    STATE.update(model=m.cuda().eval(), key=key, T=cal["T"], thr=cal["mel_thr"]["0.8"])


@app.post("/analyze")
async def analyze(image: UploadFile = File(...), patient_id: str = Form("anonymous"), image_id: str = Form("unknown")):
    t0 = time.perf_counter()
    img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    m = STATE["model"]
    x = torch.from_numpy(preprocess(img, m.norm_mean, m.norm_std)).cuda()
    t1 = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        logits = m(x).float()
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    p = torch.softmax(logits / STATE["T"], 1)[0].cpu().numpy()
    body = build_bundle(p.tolist(), CLASSES, REGISTRY[STATE["key"]].label, f"{STATE['key']}-seed0", "cloud", True,
                        patient_id, image_id, bool(p[MEL] >= STATE["thr"]), 1 - p.max())
    t3 = time.perf_counter()
    return Response(body, media_type="application/fhir+json", headers={
        "X-Decode-Preprocess-ms": f"{(t1 - t0) * 1e3:.3f}", "X-Inference-ms": f"{(t2 - t1) * 1e3:.3f}",
        "X-FHIR-ms": f"{(t3 - t2) * 1e3:.3f}"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(REGISTRY))
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    load(a.model)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
