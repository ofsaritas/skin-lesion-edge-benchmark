"""Deployability: ONNX export, ONNX Runtime parity/latency, INT8 static quantization.

Stages
  export   : ONNX fp32 + INT8 (QDQ, per-channel, 256 calibration images) for every model
  int8eval : INT8 logits of every seed for the S-tier models -> runs/int8/<model>_int8_s<seed>
  latency  : ONNX Runtime CPU latency (run on an idle machine)
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from common import DATA, IMG_SIZE, RESULTS, RUNS
from models import REGISTRY, build, enable_vmamba_cpu

ONNX_DIR = RUNS / "onnx"
INT8_SETS = ["ham_val", "ham_test", "isic_val", "isic_test", "pad"]
EDGE_MODELS = ["mobilenetv3_l", "efficientnet_b0", "mobilevit_s",
               "repvit_m0_9", "mobileone_s1", "mobilenetv4_s", "starnet_s2", "fasternet_t0"]
EXPORT_TIMEOUT = 2400


def chosen_lr(key):
    return json.loads((RESULTS / "chosen_lr.json").read_text())[key]


def run_dir(key, seed):
    return RUNS / "main" / f"{key}_lr{chosen_lr(key):g}_s{seed}"


def preprocess(arr_uint8, mean, std):
    o = (arr_uint8.shape[1] - IMG_SIZE) // 2
    x = arr_uint8[:, o:o + IMG_SIZE, o:o + IMG_SIZE].astype(np.float32) / 255.0
    x = (x - np.array(mean, np.float32)) / np.array(std, np.float32)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def load_cpu_model(key, seed):
    m = build(key, pretrained=False)
    m.load_state_dict(torch.load(run_dir(key, seed) / "best.pt", map_location="cpu"))
    if REGISTRY[key].vmamba:
        enable_vmamba_cpu()
    from timm.utils.model import reparameterize_model  # no-op for non-reparameterisable models
    return reparameterize_model(m.eval())


def export_onnx(key, seed, path):
    m = load_cpu_model(key, seed)
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    torch.onnx.export(m, x, str(path), opset_version=17, input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, do_constant_folding=True)
    return m


def quantize(fp32, int8, calib_x):
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Calib(CalibrationDataReader):
        def __init__(self, x):
            self.it = iter([{"input": x[i:i + 1]} for i in range(len(x))])

        def get_next(self):
            return next(self.it, None)

    pre = fp32.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
    quantize_static(str(pre), str(int8), Calib(calib_x), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.Percentile, extra_options={"CalibPercentile": 99.99})
    pre.unlink()


def ort_predict(path, x, threads=os.cpu_count(), bs=32):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {"input": x[i:i + bs]})[0] for i in range(0, len(x), bs)])


def export_child(key, seed):
    """Runs in a subprocess so a hanging/huge export can be timed out."""
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    fp32 = ONNX_DIR / f"{key}_s{seed}.onnx"
    t = time.time()
    m = export_onnx(key, seed, fp32)
    row = {"model": key, "seed": seed, "onnx_export": "ok", "export_s": time.time() - t,
           "onnx_fp32_MB": fp32.stat().st_size / 2**20}
    mean, std = m.norm_mean, m.norm_std
    xval = preprocess(np.load(DATA / "cache" / "ham_val.npy", mmap_mode="r")[:64], mean, std)
    with torch.no_grad():
        ref = m(torch.from_numpy(xval)).numpy()
    out = ort_predict(fp32, xval)
    row["ort_max_abs_diff"] = float(np.abs(out - ref).max())
    row["ort_argmax_agree"] = float((out.argmax(1) == ref.argmax(1)).mean())
    row["int8"] = "pending"  # recorded now so a quantisation timeout does not mask a successful export
    json.dump(row, open(ONNX_DIR / f"{key}_s{seed}.json", "w"))
    try:
        rng = np.random.default_rng(0)
        tr = np.load(DATA / "cache" / "ham_train.npy", mmap_mode="r")
        calib = preprocess(tr[np.sort(rng.choice(len(tr), 256, replace=False))], mean, std)
        int8 = ONNX_DIR / f"{key}_s{seed}.int8.onnx"
        quantize(fp32, int8, calib)
        row["int8"] = "ok"
        row["onnx_int8_MB"] = int8.stat().st_size / 2**20
        q = ort_predict(int8, xval)
        row["int8_argmax_agree_fp32"] = float((q.argmax(1) == ref.argmax(1)).mean())
    except Exception as e:
        row["int8"] = f"failed: {type(e).__name__}: {str(e)[:150]}"
    json.dump(row, open(ONNX_DIR / f"{key}_s{seed}.json", "w"))
    print("ROW" + json.dumps(row))


def stage_export(keys, seed=0):
    rows = []
    for key in keys:
        res = ONNX_DIR / f"{key}_s{seed}.json"
        if not res.exists():
            try:
                r = subprocess.run([sys.executable, __file__, "--child", key, "--seed", str(seed)],
                                   capture_output=True, text=True, timeout=EXPORT_TIMEOUT)
                if not res.exists():
                    err = (r.stderr.strip().splitlines() or ["unknown"])[-1]
                    json.dump({"model": key, "seed": seed, "onnx_export": f"failed: {err[:200]}"}, open(res, "w"))
            except subprocess.TimeoutExpired:
                if res.exists():  # export finished, quantisation did not
                    row = json.load(open(res))
                    row["int8"] = f"failed: timeout > {EXPORT_TIMEOUT}s"
                    json.dump(row, open(res, "w"))
                else:
                    json.dump({"model": key, "seed": seed, "onnx_export": f"failed: timeout > {EXPORT_TIMEOUT}s"}, open(res, "w"))
        rows.append(json.load(open(res)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "export_matrix.csv", index=False)


def stage_int8eval(keys):
    for key in keys:
        for seed in range(5):
            out = RUNS / "int8" / f"{key}_int8_s{seed}"
            if (out / "logits.npz").exists():
                continue
            if not (ONNX_DIR / f"{key}_s{seed}.int8.onnx").exists():
                subprocess.run([sys.executable, __file__, "--child", key, "--seed", str(seed)], timeout=EXPORT_TIMEOUT)
            m = build(key, pretrained=False)
            logits = {s: ort_predict(ONNX_DIR / f"{key}_s{seed}.int8.onnx",
                                     preprocess(np.load(DATA / "cache" / f"{s}.npy"), m.norm_mean, m.norm_std))
                      for s in INT8_SETS}
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / "logits.npz", **logits)
            print("int8 logits", out.name, flush=True)


def ort_latency(path, threads, iters=200):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    x = np.random.randn(1, 3, IMG_SIZE, IMG_SIZE).astype(np.float32)
    for _ in range(20):
        s.run(None, {"input": x})
    t = []
    for _ in range(iters):
        t0 = time.perf_counter()
        s.run(None, {"input": x})
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


def stage_latency(keys):
    rows = []
    for key in keys:
        row = {"model": key}
        for kind, path in (("fp32", ONNX_DIR / f"{key}_s0.onnx"), ("int8", ONNX_DIR / f"{key}_s0.int8.onnx")):
            if path.exists():
                row[f"ort_{kind}_ms_1thread"] = ort_latency(path, 1)
                row[f"ort_{kind}_ms_allthreads"] = ort_latency(path, os.cpu_count())
        rows.append(row)
        print(row, flush=True)
    df, path = pd.DataFrame(rows), RESULTS / "ort_latency.csv"
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old[~old.model.isin(df.model)], df], ignore_index=True)
    df.to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["export", "int8eval", "latency"])
    ap.add_argument("--models", nargs="*", default=[k for k, s in REGISTRY.items() if s.timm_name or s.vmamba or s.vim])
    ap.add_argument("--child")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    if a.child:
        export_child(a.child, a.seed)
    elif a.stage == "export":
        stage_export(a.models)
    elif a.stage == "int8eval":
        stage_int8eval([m for m in a.models if m in EDGE_MODELS])
    elif a.stage == "latency":
        stage_latency(a.models)


if __name__ == "__main__":
    main()
