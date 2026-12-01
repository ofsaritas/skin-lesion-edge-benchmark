"""Informatics benchmark: size, FLOPs, GPU/CPU latency, throughput, memory, energy.

Run on an otherwise idle machine (training must be finished). Uses the seed-0
checkpoint at each model's chosen LR; weights do not change cost.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from common import IMG_SIZE, RESULTS, RUNS
from models import REGISTRY, build, enable_vmamba_cpu

WARM_GPU, ITERS_GPU = 50, 300


def ckpt_dir(key):
    lr = json.loads((RESULTS / "chosen_lr.json").read_text())[key]
    return RUNS / "main" / f"{key}_lr{lr:g}_s0"


def load_model(key):
    m = build(key, pretrained=False)
    m.load_state_dict(torch.load(ckpt_dir(key) / "best.pt", map_location="cpu"))
    from timm.utils.model import reparameterize_model  # inference form of RepViT/MobileOne; no-op otherwise
    return reparameterize_model(m.eval())


# ---------------- FLOPs ----------------
def flops(model):
    from fvcore.nn import FlopCountAnalysis
    sys.path.insert(0, str(RUNS.parent / "third_party" / "VMamba" / "classification" / "models"))
    from csms6s import flops_selective_scan_fn, selective_scan_flop_jit

    def mamba_inner(inputs, outputs):
        B, two_di, L = inputs[0].type().sizes()
        di = two_di // 2
        k = inputs[1].type().sizes()[-1]
        rn2 = inputs[3].type().sizes()[0]
        r = inputs[4].type().sizes()[1]
        n = (rn2 - r) // 2
        d = inputs[5].type().sizes()[0]
        # Each direction is one call; the architecture applies out_proj once to their sum,
        # so each call is charged half of it.
        f = B * L * di * (k + rn2 + r + d / 2)
        return f + flops_selective_scan_fn(B=B, L=L, D=di, N=n, with_D=True, with_Z=True)

    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device="cuda")
    fca = FlopCountAnalysis(model, x).set_op_handle(
        "prim::PythonOp.SelectiveScanCuda", lambda i, o: selective_scan_flop_jit(i, o, verbose=False),
        "prim::PythonOp.MambaInnerFn", mamba_inner,
        "aten::silu", None, "aten::neg", None, "aten::exp", None, "aten::flip", None)
    fca.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    total = fca.total()
    return total / 1e9, sorted(fca.unsupported_ops().keys())


# ---------------- GPU ----------------
def gpu_latency(model, dtype):
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device="cuda")
    times = []
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        for i in range(WARM_GPU + ITERS_GPU):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            model(x)
            e.record()
            torch.cuda.synchronize()
            if i >= WARM_GPU:
                times.append(s.elapsed_time(e))
    return float(np.median(times)), float(np.percentile(times, 95))


def peak_mem(model, bs):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    x = torch.randn(bs, 3, IMG_SIZE, IMG_SIZE, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        model(x)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**20, (torch.cuda.max_memory_allocated() - base) / 2**20


def throughput_energy(model, bs=64, iters=60):
    import pynvml
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    x = torch.randn(bs, 3, IMG_SIZE, IMG_SIZE, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(15):
            model(x)
        torch.cuda.synchronize()
        idle_w = pynvml.nvmlDeviceGetPowerUsage(h) / 1000
        e0, t0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h), time.perf_counter()
        for _ in range(iters):
            model(x)
        torch.cuda.synchronize()
        e1, t1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h), time.perf_counter()
    n = bs * iters
    return n / (t1 - t0), (e1 - e0) / 1000 / n, (e1 - e0) / 1000 / (t1 - t0)


# ---------------- CPU (PyTorch eager) ----------------
def cpu_latency(model, threads, iters):
    torch.set_num_threads(threads)
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    times = []
    with torch.no_grad():
        for i in range(5 + iters):
            t = time.perf_counter()
            model(x)
            if i >= 5:
                times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def cpu_name():
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True).stdout.strip()
        return out.splitlines()[0]
    except Exception:
        return platform.processor()


def bench_one(key):
    spec = REGISTRY[key]
    model = load_model(key).cuda()
    n_params = sum(p.numel() for p in model.parameters())
    row = {"model": key, "label": spec.label, "family": spec.family, "tier": spec.tier, "pretrain": spec.pretrain,
           "params_M": n_params / 1e6, "size_fp32_MB": n_params * 4 / 2**20, "size_fp16_MB": n_params * 2 / 2**20}
    row["gflops"], unsupported = flops(model)
    row["flops_unsupported_ops"] = ";".join(unsupported)
    row["gpu_ms_fp32"], row["gpu_ms_fp32_p95"] = gpu_latency(model, torch.float32)
    row["gpu_ms_fp16"], row["gpu_ms_fp16_p95"] = gpu_latency(model, torch.float16)
    row["vram_peak_bs1_MB"], row["vram_act_bs1_MB"] = peak_mem(model, 1)
    row["vram_peak_bs64_MB"], row["vram_act_bs64_MB"] = peak_mem(model, 64)
    row["gpu_img_per_s_bs64"], row["gpu_J_per_img"], row["gpu_avg_W"] = throughput_energy(model)

    model = model.cpu()
    if spec.vmamba:
        enable_vmamba_cpu()
    slow = bool(spec.vmamba or spec.vim)
    row["cpu_ms_1thread"] = cpu_latency(model, 1, 10 if slow else 50)
    row["cpu_ms_allthreads"] = cpu_latency(model, os.cpu_count(), 20 if slow else 100)
    row["cpu_threads"] = os.cpu_count()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[k for k, s in REGISTRY.items() if s.timm_name or s.vmamba or s.vim])
    ap.add_argument("--one", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:  # child process: one model, isolated CUDA context
        print("ROW" + json.dumps(bench_one(a.one)))
        return
    rows = []
    for key in a.models:
        r = subprocess.run([sys.executable, __file__, "--one", key], capture_output=True, text=True)
        line = [l for l in r.stdout.splitlines() if l.startswith("ROW")]
        if line:
            rows.append(json.loads(line[0][3:]))
            print(f"{key}: {rows[-1]['gpu_ms_fp16']:.2f} ms fp16, {rows[-1]['gflops']:.2f} GFLOPs, cpu1t {rows[-1]['cpu_ms_1thread']:.1f} ms", flush=True)
        else:
            print(f"{key}: FAILED\n{r.stderr[-1500:]}", flush=True)
    df = pd.DataFrame(rows)
    df["gpu"] = torch.cuda.get_device_name(0)
    df["cpu"] = cpu_name()
    path = RESULTS / "efficiency.csv"
    if path.exists():  # merge: re-measured models replace their old rows
        old = pd.read_csv(path)
        df = pd.concat([old[~old.model.isin(df.model)], df], ignore_index=True)
    df.to_csv(path, index=False)


if __name__ == "__main__":
    main()
