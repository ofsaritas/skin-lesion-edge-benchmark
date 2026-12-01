"""Smartphone-adaptation data-efficiency curve (pre-registration Amendment 2, item 5).

Fraction 0 = the HAM-trained model before adaptation (its PAD logits sliced to pad_test).
"""
import json
import re

import numpy as np
import pandas as pd

from analyze import labels
from common import RESULTS, RUNS
from metrics import MEL
from models import REGISTRY

CHOSEN = json.loads((RUNS / "main" / "chosen_lr.json").read_text())
MODELS = ("mobilenetv3_l", "convnext_t", "vmamba_t", "swinv2_t")
RE = re.compile(r"^(?P<model>.+)_lr[0-9.e-]+_s(?P<seed>\d)_pad(?P<frac>\d+)$")


def bacc(y, pred):
    return np.mean([(pred[y == c] == c).mean() for c in np.unique(y)])


def main():
    y_pad, y_ham = labels("pad_test"), labels("ham_test")
    pad_rows = pd.read_csv(__import__("common").DATA / "index" / "pad_test.csv").pad_row.values
    rows = []
    for m in MODELS:
        for s in range(3):
            z = np.load(RUNS / "main" / f"{m}_lr{CHOSEN[m]:g}_s{s}" / "logits.npz")
            rows.append({"model": m, "seed": s, "pad_frac": 0.0, "n_pad_train": 0,
                         "pad_test_bacc": bacc(y_pad, z["pad"][pad_rows].argmax(1)),
                         "pad_test_mel_recall": (z["pad"][pad_rows].argmax(1)[y_pad == MEL] == MEL).mean(),
                         "ham_test_bacc": bacc(y_ham, z["ham_test"].argmax(1))})
    per_class = np.bincount(labels("pad_train"))
    n_of = lambda f: int(sum(np.ceil(f * n) for n in per_class if n))  # same class-stratified subset as train.py
    for d in sorted((RUNS / "pad_ft").glob("*_pad*")):
        mm = RE.match(d.name)
        if not mm or not (d / "logits.npz").exists():
            continue
        z = np.load(d / "logits.npz")
        frac = int(mm["frac"]) / 100
        rows.append({"model": mm["model"], "seed": int(mm["seed"]), "pad_frac": frac, "n_pad_train": n_of(frac),
                     "pad_test_bacc": bacc(y_pad, z["pad_test"].argmax(1)),
                     "pad_test_mel_recall": (z["pad_test"].argmax(1)[y_pad == MEL] == MEL).mean(),
                     "ham_test_bacc": bacc(y_ham, z["ham_test"].argmax(1))})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "pad_adaptation_per_run.csv", index=False)
    s = df.groupby(["model", "pad_frac"])[["n_pad_train", "pad_test_bacc", "pad_test_mel_recall", "ham_test_bacc"]].agg(["mean", "std"])
    s.to_csv(RESULTS / "pad_adaptation_summary.csv")
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
