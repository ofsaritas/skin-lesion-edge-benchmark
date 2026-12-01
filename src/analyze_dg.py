"""DermGate-Lite ablations and hypotheses H4-H6 (pre-registration Amendment 3).

Calibration/thresholds follow analyze.py: fitted on ham_val per run, applied unchanged.
"""
import json

import numpy as np
import pandas as pd

from analyze import bacc_fn, labels, load_calibrated, mel_sens_fn, paired_bootstrap, prior_corrected
from common import RESULTS, RUNS
from metrics import clinical

import sys
PHASE = sys.argv[sys.argv.index("--phase") + 1] if "--phase" in sys.argv else "dermgate"
DG = RUNS / PHASE
SUFFIX = "" if PHASE == "dermgate" else f"_{PHASE}"
SETS = ["ham_test", "isic_test", "pad", "pad_test"]
VARIANTS = {  # label -> run-dir pattern (seed formatted in)
    "V0 backbone": None,
    "V1 +DGX": "v1_image_s{}",
    "V2 +DGX causal (1-dir)": "v2_image_s{}",
    "V3 +DGX +SSM": "v3_image_s{}",
    "V4 +DGX +KD": "v4_image_s{}",
    "V5 DermGate-Lite (staged)": "v5_fusion_s{}",
    "V5-image (stage 1 only)": "v5_image_s{}",
    "V5-meta (stage 2 only)": "v5_meta_s{}",
    "V6 joint end-to-end": "v6_joint_s{}",
    "V7 staged w/o warm-up": "v7_fusion_s{}",
    "V8 late concatenation": "v8_concat_s{}",
}
PAD_VARIANTS = {"no adaptation": "v5_fusion_s{}", "JND adapter a=1": "v5a1_adapter_s{}",
                "JND adapter a=8": "v5a8_adapter_s{}", "fusion fine-tune": "v5ft_ft_fusion_s{}"}


def run_dirs(pattern, seeds, backbone, chosen):
    if pattern is None:
        return [RUNS / "main" / f"{backbone}_lr{chosen[backbone]:g}_s{s}" for s in seeds]
    return [DG / pattern.format(s) for s in seeds]


def load_runs(dirs, yv, alias=None):
    runs = []
    for d in dirs:
        if not (d / "logits.npz").exists():
            return []
        probs, t, thr, _ = load_calibrated(d, yv)
        if alias:  # e.g. evaluate HAM with the adapter bypassed
            for k, v in alias.items():
                if v in probs:
                    probs[k] = probs[v]
        runs.append({"probs": probs, "thr": thr, "pc": prior_corrected(d, yv)})
    return runs


def main():
    yv = labels("ham_val")
    ys = {s: labels(s) for s in ["ham_val", *SETS]}
    bb = json.loads((DG / "backbone.json").read_text())["backbone"]
    chosen = json.loads((RUNS / "main" / "chosen_lr.json").read_text())
    rows, groups = [], {}
    for name, pat in VARIANTS.items():
        rs = load_runs(run_dirs(pat, range(5), bb, chosen), yv)
        if not rs:
            continue
        groups[name] = rs
        for s in SETS:
            per = [clinical(r["probs"][s], ys[s], r["thr"]) | {"ece_prior_ts": clinical(r["pc"][s], ys[s])["ece"]} for r in rs if s in r["probs"]]
            if per:
                rows.append({"variant": name, "set": s, "n_seeds": len(per)} |
                            {f"{k}_mean": np.nanmean([p.get(k, np.nan) for p in per]) for k in ("bacc", "macro_f1", "macro_auc", "mel_sens@0.8", "malignant_auc", "ece_prior_ts")} |
                            {"bacc_sd": np.std([p["bacc"] for p in per])})
    cloud = load_runs([RUNS / "main" / f"swinv2_l_lr{chosen['swinv2_l']:g}_s{s}" for s in range(5)], yv)
    groups["SwinV2-L (cloud)"] = cloud
    pd.DataFrame(rows).to_csv(RESULTS / f"dermgate_ablation{SUFFIX}.csv", index=False)

    tests = []
    y = ys["ham_test"]
    v5 = groups.get("V5 DermGate-Lite (staged)")
    if v5:
        d, lo, hi, p = paired_bootstrap(v5, cloud, y, bacc_fn("ham_test"))
        tests.append({"hypothesis": "H4 V5 vs SwinV2-L (non-inferiority, margin 3 pts)", "metric": "bacc", "diff": d, "ci_lo": lo, "ci_hi": hi, "p": p, "supported_accuracy_part": lo > -0.03})
        d, lo, hi, p = paired_bootstrap(v5, cloud, y, mel_sens_fn("ham_test", 0.8))
        tests.append({"hypothesis": "H4-secondary V5 vs SwinV2-L", "metric": "mel_sens@0.8", "diff": d, "ci_lo": lo, "ci_hi": hi, "p": p})
        for other in ("V6 joint end-to-end", "V7 staged w/o warm-up", "V8 late concatenation", "V5-image (stage 1 only)", "V0 backbone", "V1 +DGX"):
            if other in groups:
                d, lo, hi, p = paired_bootstrap(v5, groups[other], y, bacc_fn("ham_test"))
                tests.append({"hypothesis": f"V5 vs {other}" + (" (H5)" if other.startswith("V6") else ""), "metric": "bacc",
                              "diff": d, "ci_lo": lo, "ci_hi": hi, "p": p, "supported": (lo > 0) if other.startswith("V6") else np.nan})
    for a, b in (("V1 +DGX", "V0 backbone"), ("V2 +DGX causal (1-dir)", "V1 +DGX"), ("V3 +DGX +SSM", "V1 +DGX"), ("V4 +DGX +KD", "V1 +DGX")):
        if a in groups and b in groups:
            d, lo, hi, p = paired_bootstrap(groups[a], groups[b], y, bacc_fn("ham_test"))
            tests.append({"hypothesis": f"{a} vs {b}", "metric": "bacc", "diff": d, "ci_lo": lo, "ci_hi": hi, "p": p})

    # H6: smartphone stage (seeds 0-2); HAM is evaluated with the adapter bypassed
    pad_rows, pad_groups = [], {}
    yp, yh = ys["pad_test"], ys["ham_test"]
    for name, pat in PAD_VARIANTS.items():
        rs = load_runs([DG / pat.format(s) for s in range(3)], yv, alias=None)
        if not rs:
            continue
        pad_groups[name] = rs
        for s in ("pad_test", "ham_test"):
            key = s if not (name.startswith("JND") and s == "ham_test") else "ham_test__noadapter"
            vals = [np.mean([(r["probs"][key].argmax(1)[ys[s] == c] == c).mean() for c in np.unique(ys[s])]) for r in rs if key in r["probs"]]
            pad_rows.append({"variant": name, "set": s, "bacc_mean": np.mean(vals), "bacc_sd": np.std(vals), "n_seeds": len(vals)})
        if name.startswith("JND"):
            vals = [np.mean([(r["probs"]["ham_test"].argmax(1)[yh == c] == c).mean() for c in np.unique(yh)]) for r in rs]
            pad_rows.append({"variant": name + " (adapter also applied to dermoscopy)", "set": "ham_test", "bacc_mean": np.mean(vals), "bacc_sd": np.std(vals), "n_seeds": len(vals)})
    pd.DataFrame(pad_rows).to_csv(RESULTS / f"dermgate_pad{SUFFIX}.csv", index=False)
    base = pad_groups.get("no adaptation")
    for name in ("JND adapter a=1", "JND adapter a=8", "fusion fine-tune"):
        if base and name in pad_groups:
            d, lo, hi, p = paired_bootstrap(pad_groups[name], base, yp, bacc_fn("pad_test"))
            tests.append({"hypothesis": f"H6 {name} vs no adaptation" if "a=1" in name else f"{name} vs no adaptation",
                          "metric": "pad_test bacc", "diff": d, "ci_lo": lo, "ci_hi": hi, "p": p, "supported": (lo > 0) if "a=1" in name else np.nan})
    pd.DataFrame(tests).to_csv(RESULTS / f"dermgate_tests{SUFFIX}.csv", index=False)
    print(pd.DataFrame(rows).query("set == 'ham_test'")[["variant", "bacc_mean", "bacc_sd", "mel_sens@0.8_mean", "ece_prior_ts_mean"]].to_string(index=False, float_format="%.3f"))
    print(pd.DataFrame(pad_rows).to_string(index=False, float_format="%.3f"))
    print(pd.DataFrame(tests).to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
