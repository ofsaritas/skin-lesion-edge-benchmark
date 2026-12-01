"""Edge tier simulation: ONNX Runtime on CPU (1 thread, phone proxy) + uncertainty gate.

Reads original test JPEGs, runs the edge model, refers to the cloud service when
the cascade policy says so, and logs per-stage latency for every case. Network
transfer is measured on loopback; uplink scenarios are added analytically.
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "deploy"))
from common import CLASSES, DATA, MALIGNANT, RESULTS, RUNS  # noqa: E402
from fhir_report import build_bundle  # noqa: E402
from metrics import MEL  # noqa: E402
from models import REGISTRY, build  # noqa: E402
from server import preprocess  # noqa: E402

UPLINKS = {"4G (10 Mbit/s, 60 ms RTT)": (10e6, 0.060), "5G (50 Mbit/s, 25 ms RTT)": (50e6, 0.025),
           "Clinic Wi-Fi (100 Mbit/s, 10 ms RTT)": (100e6, 0.010)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edge", default="mobilenetv3_l")
    ap.add_argument("--int8", type=int, default=1)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--url", default="http://127.0.0.1:8000/analyze")
    a = ap.parse_args()

    ops = pd.read_csv(RESULTS / "cascade_operating_points.csv")
    edge_key = a.edge + ("_int8" if a.int8 else "")
    op = ops[(ops.status == "ok") & (ops.set == "ham_test") & (ops.edge == edge_key) & (ops.safety)].sort_values("referral").iloc[0]
    tau = json.loads(op.taus_by_seed)["0"]
    cal = json.loads((RESULTS / "calibration.json").read_text())[edge_key]["0"]
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    onnx = RUNS / "onnx" / f"{a.edge}_s0{'.int8' if a.int8 else ''}.onnx"
    sess = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
    m = build(a.edge, pretrained=False)

    idx = pd.read_csv(DATA / "index" / "ham_test.csv").sample(a.n, random_state=0)
    rows = []
    with httpx.Client(timeout=60) as client:
        client.post(a.url, files={"image": ("w.jpg", open(idx.path.iloc[0], "rb").read(), "image/jpeg")})  # warm-up
        for r in idx.itertuples():
            raw = open(r.path, "rb").read()
            t0 = time.perf_counter()
            x = preprocess(Image.open(io.BytesIO(raw)).convert("RGB"), m.norm_mean, m.norm_std)
            t1 = time.perf_counter()
            z = sess.run(None, {"input": x})[0][0] / cal["T"]
            p = np.exp(z - z.max())
            p /= p.sum()
            t2 = time.perf_counter()
            u = 1 - p.max()
            refer = bool(u > tau or p.argmax() in MALIGNANT or p[MEL] >= cal["mel_thr"]["0.8"])
            row = {"image": r.image, "dx": CLASSES[r.dx], "jpeg_bytes": len(raw), "edge_preprocess_ms": (t1 - t0) * 1e3,
                   "edge_infer_ms": (t2 - t1) * 1e3, "referred": refer}
            if refer:
                t3 = time.perf_counter()
                resp = client.post(a.url, files={"image": ("x.jpg", raw, "image/jpeg")},
                                   data={"patient_id": "anon", "image_id": r.image})
                t4 = time.perf_counter()
                row |= {"cloud_roundtrip_loopback_ms": (t4 - t3) * 1e3,
                        "cloud_preprocess_ms": float(resp.headers["X-Decode-Preprocess-ms"]),
                        "cloud_infer_ms": float(resp.headers["X-Inference-ms"]),
                        "cloud_fhir_ms": float(resp.headers["X-FHIR-ms"]),
                        "fhir_bytes": len(resp.content),
                        "final": json.loads(resp.content)["entry"][1]["resource"]["valueCodeableConcept"]["coding"][0]["code"]}
                for name, (bw, rtt) in UPLINKS.items():
                    row[f"e2e_ms[{name}]"] = (row["edge_preprocess_ms"] + row["edge_infer_ms"] + row["cloud_roundtrip_loopback_ms"]
                                              + (len(raw) * 8 / bw + rtt) * 1e3)
            else:
                t3 = time.perf_counter()
                body = build_bundle(p.tolist(), CLASSES, REGISTRY[a.edge].label + (" INT8" if a.int8 else ""), f"{edge_key}-seed0",
                                    "edge", False, "anon", r.image, False, u)
                t4 = time.perf_counter()
                row |= {"edge_fhir_ms": (t4 - t3) * 1e3, "fhir_bytes": len(body), "final": CLASSES[int(p.argmax())]}
                for name in UPLINKS:
                    row[f"e2e_ms[{name}]"] = row["edge_preprocess_ms"] + row["edge_infer_ms"] + row["edge_fhir_ms"]
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "deploy_latency_per_case.csv", index=False)
    e2e = [c for c in df.columns if c.startswith("e2e_ms")]
    summ = df.groupby("referred")[["edge_infer_ms", "cloud_infer_ms", "cloud_roundtrip_loopback_ms", "fhir_bytes", *e2e]].median()
    summ.loc["all (median)"] = df[["edge_infer_ms", "fhir_bytes", *e2e]].median()
    summ.loc["all (p95)"] = df[e2e].quantile(0.95)
    summ.to_csv(RESULTS / "deploy_latency_summary.csv")
    print(f"referral rate {df.referred.mean():.3f}; mean JPEG {df.jpeg_bytes.mean() / 1024:.0f} KiB")
    print(summ.T.to_string(float_format="%.1f"))


if __name__ == "__main__":
    main()
