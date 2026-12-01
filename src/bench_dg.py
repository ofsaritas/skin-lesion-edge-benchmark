"""Efficiency and deployability of DermGate-Lite (V5 fusion, seed 0) in its re-parameterised inference form.

Writes results/dermgate_efficiency.csv. Run on an idle machine.
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import DATA, IMG_SIZE, RESULTS, RUNS
from dermgate import DermGate, JNDAdapter
from export import preprocess
from meta import load_meta
from models import REGISTRY
from metrics import softmax

ONNX = RUNS / "onnx"
FIELDS = ("age", "age_missing", "sex", "site")


class Wrapper(nn.Module):
    """Flat tensor interface for ONNX: (image, age, age_missing, sex, site) -> logits."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, age, age_missing, sex, site):
        return self.m(x, {"age": age, "age_missing": age_missing, "sex": sex, "site": site}, "fusion")


def load(run_dir=None, backbone=None):
    bb = backbone or json.loads((RUNS / "dermgate" / "backbone.json").read_text())["backbone"]
    m = DermGate(REGISTRY[bb].timm_name, pretrained=False)
    m.load_state_dict(torch.load((run_dir or RUNS / "dermgate" / "v5_fusion_s0") / "best.pt", map_location="cpu"))
    return Wrapper(m.eval().reparameterize()).eval(), bb


def inputs(name, n=None, dev="cpu"):
    m = load_meta(name, dev)
    x = preprocess(np.load(DATA / "cache" / f"{name}.npy", mmap_mode="r")[: n or None], *NORM)
    sl = slice(0, len(x))
    return (torch.from_numpy(x), m["age"][sl], m["age_missing"][sl], m["sex"][sl], m["site"][sl])


def latency(fn, iters, warm=10):
    for _ in range(warm):
        fn()
    t = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


def ort_session(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_run(sess, args, bs=64):
    names = [i.name for i in sess.get_inputs()]
    out = []
    for i in range(0, len(args[0]), bs):
        feed = {n: a[i:i + bs].numpy() for n, a in zip(names, args)}
        out.append(sess.run(None, feed)[0])
    return np.concatenate(out)


def main():
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path)
    ap.add_argument("--backbone")
    ap.add_argument("--out", default="dermgate_efficiency.csv")
    a = ap.parse_args()
    global NORM
    model, bb = load(a.run, a.backbone)
    NORM = (model.m.norm_mean, model.m.norm_std)
    row = {"model": "dermgate_v5", "backbone": bb, "params_M": sum(p.numel() for p in model.parameters()) / 1e6}
    one = tuple(a[:1] for a in inputs("ham_test", 4))

    from fvcore.nn import FlopCountAnalysis
    fca = FlopCountAnalysis(model, one).unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    row["gflops"] = fca.total() / 1e9

    gm = model.cuda()
    g1 = tuple(a.cuda() for a in one)
    for name, dt in (("fp32", torch.float32), ("fp16", torch.float16)):
        def f():
            with torch.no_grad(), torch.autocast("cuda", dtype=dt, enabled=dt != torch.float32):
                gm(*g1)
            torch.cuda.synchronize()
        row[f"gpu_ms_{name}"] = latency(f, 300, 50)
    model = gm.cpu()

    for threads in (1, os.cpu_count()):
        torch.set_num_threads(threads)
        with torch.no_grad():
            row[f"cpu_ms_{'1thread' if threads == 1 else 'allthreads'}"] = latency(lambda: model(*one), 100)

    ONNX.mkdir(parents=True, exist_ok=True)
    fp32 = ONNX / "dermgate_v5_s0.onnx"
    names = ["input", *FIELDS]
    torch.onnx.export(model, one, str(fp32), opset_version=17, input_names=names, output_names=["logits"],
                      dynamic_axes={n: {0: "batch"} for n in names + ["logits"]}, do_constant_folding=True)
    row["onnx_fp32_MB"] = fp32.stat().st_size / 2**20
    test = inputs("ham_test")
    with torch.no_grad():
        ref = torch.cat([model(*(a[i:i + 64] for a in test)) for i in range(0, len(test[0]), 64)]).numpy()
    s = ort_session(fp32, os.cpu_count())
    out = ort_run(s, test)
    row["ort_max_abs_diff"] = float(np.abs(out - ref).max())
    for threads in (1, os.cpu_count()):
        sess = ort_session(fp32, threads)
        feed = {n: a.numpy() for n, a in zip(names, one)}
        row[f"ort_fp32_ms_{'1thread' if threads == 1 else 'allthreads'}"] = latency(lambda: sess.run(None, feed), 200, 20)

    # INT8 post-training static quantisation (same settings as export.py)
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    cal = inputs("ham_train")
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(cal[0]), 256, replace=False))

    class Calib(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{n: a[i:i + 1].numpy() for n, a in zip(names, cal)} for i in pick])

        def get_next(self):
            return next(self.it, None)

    pre, int8 = ONNX / "dermgate_v5_s0.pre.onnx", ONNX / "dermgate_v5_s0.int8.onnx"
    try:
        quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
        quantize_static(str(pre), str(int8), Calib(), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.Percentile, extra_options={"CalibPercentile": 99.99})
        row["int8"] = "ok"
        row["onnx_int8_MB"] = int8.stat().st_size / 2**20
        for threads in (1, os.cpu_count()):
            sess = ort_session(int8, threads)
            feed = {n: a.numpy() for n, a in zip(names, one)}
            row[f"ort_int8_ms_{'1thread' if threads == 1 else 'allthreads'}"] = latency(lambda: sess.run(None, feed), 200, 20)
        q = ort_run(ort_session(int8, os.cpu_count()), test)
        y = pd.read_csv(DATA / "index" / "ham_test.csv").dx.values
        bal = lambda p: np.mean([(p.argmax(1)[y == c] == c).mean() for c in np.unique(y)])
        row["int8_argmax_agree_fp32"] = float((q.argmax(1) == ref.argmax(1)).mean())
        row["ham_test_bacc_fp32_ort"], row["ham_test_bacc_int8"] = bal(out), bal(q)
    except Exception as e:  # report, do not hide
        row["int8"] = f"failed: {type(e).__name__}: {str(e)[:150]}"

    torch.set_num_threads(1)
    ad = JNDAdapter(alpha=1.0).eval()
    xa = torch.rand(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        row["jnd_adapter_cpu_ms_1thread"] = latency(lambda: ad(xa), 100)
    pd.DataFrame([row]).to_csv(RESULTS / a.out, index=False)
    print(row)


if __name__ == "__main__":
    main()
