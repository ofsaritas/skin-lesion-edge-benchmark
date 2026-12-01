"""Smartphone-like acquisition corruptions on the internal test split.

Six corruptions x 3 severities are applied to the 256 px cache before the
standard centre crop; every seed of every model is re-evaluated.
"""
import io
import json

import kornia.filters as KF
import numpy as np
import pandas as pd
import torch
from PIL import Image

from analyze import RUN_RE, chosen_lrs, labels
from common import DATA, RESULTS, RUNS
from metrics import MEL
from models import REGISTRY, build
from train import Pipeline, predict

CORRUPTIONS = {
    "gaussian_blur": [1.0, 2.0, 3.0],      # sigma (px at 256)
    "motion_blur": [5, 9, 15],             # kernel size
    "jpeg": [50, 20, 10],                  # quality
    "brightness": [0.15, 0.30, 0.45],      # additive shift (darker / brighter alternate)
    "contrast": [0.75, 0.55, 0.35],        # factor
    "noise": [0.03, 0.06, 0.10],           # gaussian sigma on [0,1]
}


def corrupt(x_uint8, kind, level, seed=0):
    g = torch.Generator(device=x_uint8.device).manual_seed(seed)
    if kind == "jpeg":
        out = []
        for im in x_uint8.permute(0, 2, 3, 1).cpu().numpy():
            buf = io.BytesIO()
            Image.fromarray(im).save(buf, "JPEG", quality=level)
            out.append(np.asarray(Image.open(buf)))
        return torch.from_numpy(np.stack(out)).to(x_uint8.device).permute(0, 3, 1, 2).contiguous()
    x = x_uint8.float() / 255
    if kind == "gaussian_blur":
        k = int(2 * round(3 * level) + 1)
        x = KF.gaussian_blur2d(x, (k, k), (level, level))
    elif kind == "motion_blur":
        angle = torch.rand(len(x), generator=g, device=x.device) * 360 - 180
        x = KF.motion_blur(x, level, angle, torch.zeros(len(x), device=x.device), border_type="reflect")
    elif kind == "brightness":
        sign = torch.where(torch.arange(len(x), device=x.device) % 2 == 0, 1.0, -1.0).view(-1, 1, 1, 1)
        x = x + sign * level
    elif kind == "contrast":
        m = x.mean((1, 2, 3), keepdim=True)
        x = (x - m) * level + m
    elif kind == "noise":
        x = x + torch.randn(x.shape, generator=g, device=x.device) * level
    return (x.clamp(0, 1) * 255).round().to(torch.uint8)


def main():
    dev = "cuda"
    y = labels("ham_test")
    x0 = torch.from_numpy(np.load(DATA / "cache" / "ham_test.npy")).to(dev).permute(0, 3, 1, 2).contiguous()
    variants = {"clean_0": x0}
    for kind, levels in CORRUPTIONS.items():
        for sev, lv in enumerate(levels, 1):
            variants[f"{kind}_{sev}"] = corrupt(x0, kind, lv)
    lrs = chosen_lrs()
    rows = []
    for d in sorted((RUNS / "main").iterdir()):
        m = RUN_RE.match(d.name)
        if not m or m["abl"] or float(m["lr"]) != lrs.get(m["model"]) or not (d / "best.pt").exists():
            continue
        out = RUNS / "robust" / d.name / "logits.npz"
        if not out.exists():
            model = build(m["model"], pretrained=False)
            model.load_state_dict(torch.load(d / "best.pt", map_location="cpu"))
            model = model.to(dev).eval()
            pipe = Pipeline(model.norm_mean, model.norm_std, False).to(dev)
            logits = {k: predict(model, pipe, v) for k, v in variants.items()}
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, **logits)
            del model
            torch.cuda.empty_cache()
        z = np.load(out)
        for k in z.files:
            kind, sev = k.rsplit("_", 1)
            pred = z[k].argmax(1)
            rows.append({"model": m["model"], "seed": int(m["seed"]), "corruption": kind, "severity": int(sev),
                         "bacc": np.mean([(pred[y == c] == c).mean() for c in np.unique(y)]),
                         "mel_recall": (pred[y == MEL] == MEL).mean()})
        print("robust", d.name, flush=True)
    df = pd.DataFrame(rows)
    clean = df[df.corruption == "clean"].set_index(["model", "seed"]).bacc
    df["bacc_drop"] = df.apply(lambda r: clean[(r.model, r.seed)] - r.bacc, axis=1)
    df.to_csv(RESULTS / "robustness_per_run.csv", index=False)
    s = df[df.corruption != "clean"].groupby(["model", "corruption"]).bacc_drop.mean().unstack()
    s["mean_drop"] = s.mean(1)
    s.insert(0, "label", [REGISTRY[k].label for k in s.index])
    s.to_csv(RESULTS / "robustness_summary.csv")
    print(s.sort_values("mean_drop").to_string(float_format="%.3f"))


if __name__ == "__main__":
    main()
