"""Recomputes the two result files whose generating code was not kept, and compares.

tex/per_model_ci.txt (Online Resource 2) and results/ablation_imbalance.csv.
Written 2026-12-01. Reads stored logits only and overwrites nothing.

Run from src/:  python recheck_extras.py
"""
import io

import numpy as np
import pandas as pd

from analyze import chosen_lrs, labels, load_calibrated
from common import RESULTS, ROOT, RUNS
from metrics import clinical

NBOOT = 2000


def bacc(y, pred):
    return np.mean([(pred[y == c] == c).mean() for c in np.unique(y)])


def check_ci(lrs):
    text = (ROOT / "analysis" / "per_model_ci.txt").read_text(encoding="utf-8")
    old = pd.read_csv(io.StringIO(text[text.index("model\tpoint"):]), sep="\t").set_index("model")
    y = labels("ham_test")
    draws = np.random.default_rng(0).integers(0, len(y), (NBOOT, len(y)))
    worst = 0.0
    for m, r in old.iterrows():
        preds = [np.load(RUNS / "main" / f"{m}_lr{lrs[m]:g}_s{s}" / "logits.npz")["ham_test"].argmax(1) for s in range(5)]
        point = np.mean([bacc(y, p) for p in preds])
        boot = [np.mean([bacc(y[i], p[i]) for p in preds]) for i in draws]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        d = max(abs(point - r.point), abs(lo - r.lo), abs(hi - r.hi))
        worst = max(worst, d)
        print(f"{m:18s} new {point:.6f} {lo:.6f} {hi:.6f} | stored {r.point:.6f} {r.lo:.6f} {r.hi:.6f}", flush=True)
    print(f"per_model_ci max abs difference {worst:.6f}")


def check_imbalance(lrs):
    old = pd.read_csv(RESULTS / "ablation_imbalance.csv")
    yval = labels("ham_val")
    worst = 0.0
    for _, r in old.iterrows():
        suffix = "" if r.imbalance == "weighted_ce" else "_sampler"
        d = RUNS / "main" / f"{r.model}_lr{lrs[r.model]:g}_s0{suffix}"
        probs, _, thr, _ = load_calibrated(d, yval)
        c = clinical(probs[r["set"]], labels(r["set"]), thr)
        diff = max(abs(c["bacc"] - r.bacc), abs(c["macro_f1"] - r.macro_f1))
        worst = max(worst, diff)
    print(f"ablation_imbalance rows {len(old)} max abs difference {worst:.6f}")


if __name__ == "__main__":
    lrs = chosen_lrs()
    check_imbalance(lrs)
    check_ci(lrs)
