"""Turns saved logits into the paper's clinical tables and pre-registered tests.

Per run: temperature and melanoma thresholds are fitted on ham_val only, then
applied unchanged to every other set. Seed-level metrics are averaged; paired
bootstrap CIs resample test images and average the metric over seeds.
"""
import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from common import CLASSES, DATA, RESULTS, RUNS
from metrics import MEL, clinical, delong, fit_temperature, softmax, threshold_at_spec
from models import REGISTRY

SPECS = (0.8, 0.9)
NBOOT = 2000
TEST_SETS = ["ham_test", "isic_val", "isic_test", "pad", "derm7pt_derm", "derm7pt_clinic", "ddi"]
RUN_RE = re.compile(r"^(?P<model>.+)_lr(?P<lr>[0-9.e-]+)_s(?P<seed>\d+)(?P<abl>_\w+)?$")


def labels(name):
    return pd.read_csv(DATA / "index" / f"{name}.csv").dx.values


def chosen_lrs():
    seed0 = defaultdict(dict)
    for d in (RUNS / "main").glob("*_s0"):
        m = RUN_RE.match(d.name)
        if m and (d / "meta.json").exists():
            seed0[m["model"]][float(m["lr"])] = json.loads((d / "meta.json").read_text())["best_val_bacc"]
    rows = [{"model": k, "lr": lr, "val_bacc": v} for k, d in seed0.items() for lr, v in d.items()]
    pd.DataFrame(rows).sort_values(["model", "lr"]).to_csv(RESULTS / "lr_search.csv", index=False)
    return {k: max(d, key=d.get) for k, d in seed0.items()}


TRAIN_PRIOR = None


def train_prior():
    global TRAIN_PRIOR
    if TRAIN_PRIOR is None:
        TRAIN_PRIOR = np.bincount(labels("ham_train"), minlength=len(CLASSES)) / len(labels("ham_train"))
    return TRAIN_PRIOR


def load_calibrated(run_dir, yval):
    z = dict(np.load(run_dir / "logits.npz"))
    t = fit_temperature(z["ham_val"], yval)
    probs = {s: softmax(v / t) for s, v in z.items()}
    thr = {spec: threshold_at_spec(probs["ham_val"][:, MEL], yval == MEL, spec) for spec in SPECS}
    return probs, t, thr, {s: softmax(v) for s, v in z.items()}


def prior_corrected(run_dir, yval):
    """Exploratory: undo the inverse-frequency loss weighting (add log training prior), then TS on validation."""
    z = {s: v + np.log(train_prior()) for s, v in np.load(run_dir / "logits.npz").items()}
    t = fit_temperature(z["ham_val"], yval)
    return {s: softmax(v / t) for s, v in z.items()}


def collect(extra_dirs=()):
    """model -> list of (seed, calibrated probs, thresholds, raw probs)."""
    yval = labels("ham_val")
    lrs = chosen_lrs()
    runs = defaultdict(list)
    for d in sorted((RUNS / "main").iterdir()):
        m = RUN_RE.match(d.name)
        if not m or m["abl"] or not (d / "logits.npz").exists() or float(m["lr"]) != lrs.get(m["model"]):
            continue
        probs, t, thr, raw = load_calibrated(d, yval)
        runs[m["model"]].append(dict(seed=int(m["seed"]), probs=probs, T=t, thr=thr, raw=raw, pc=prior_corrected(d, yval)))
    for base in extra_dirs:  # e.g. runs/int8/<model>_s<seed>
        for d in sorted(base.glob("*_s*")):
            model, seed = d.name.rsplit("_s", 1)
            if (d / "logits.npz").exists():
                probs, t, thr, raw = load_calibrated(d, yval)
                runs[model].append(dict(seed=int(seed), probs=probs, T=t, thr=thr, raw=raw, pc=prior_corrected(d, yval)))
    return runs, lrs


def per_run_table(runs, ys):
    rows = []
    for model, rs in runs.items():
        for r in rs:
            for s, p in r["probs"].items():
                if s not in ys:
                    continue
                row = {"model": model, "seed": r["seed"], "set": s, "T": r["T"]}
                row |= clinical(p, ys[s], r["thr"])
                row["ece_uncal"] = clinical(r["raw"][s], ys[s])["ece"]
                pc = clinical(r["pc"][s], ys[s])
                row["ece_prior_ts"], row["brier_prior_ts"], row["acc_prior_ts"] = pc["ece"], pc["brier"], pc["acc"]
                rows.append(row)
    return pd.DataFrame(rows)


def label_of(model):
    base = model.replace("_int8", "")
    return REGISTRY[base].label + (" (INT8)" if model.endswith("_int8") else "")


def summarize(df):
    metrics = [c for c in df.columns if c not in ("model", "seed", "set")]
    g = df.groupby(["model", "set"])[metrics]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).join(g.size().rename("n_seeds"))
    out = out.reset_index()
    out.insert(1, "label", out.model.map(label_of))
    out.insert(2, "family", out.model.str.replace("_int8", "").map(lambda k: REGISTRY[k].family))
    out.insert(3, "tier", out.model.str.replace("_int8", "").map(lambda k: REGISTRY[k].tier))
    return out


# ---------------- paired bootstrap on seed-averaged metrics ----------------
def _boot_metric(rs, y, idx, fn):
    return np.mean([fn(r, y[idx], idx) for r in rs])


def bacc_fn(s):
    def f(r, y, idx):
        pred = r["probs"][s][idx].argmax(1)
        return np.mean([(pred[y == c] == c).mean() for c in np.unique(y)])
    return f


def mel_sens_fn(s, spec):
    def f(r, y, idx):
        hit = r["probs"][s][idx, MEL] >= r["thr"][spec]
        return hit[y == MEL].mean() if (y == MEL).any() else np.nan
    return f


def paired_bootstrap(ra, rb, y, fn, seed=0):
    rng = np.random.default_rng(seed)
    full = np.arange(len(y))
    point = _boot_metric(ra, y, full, fn) - _boot_metric(rb, y, full, fn)
    diffs = np.empty(NBOOT)
    for b in range(NBOOT):
        idx = rng.integers(0, len(y), len(y))
        diffs[b] = _boot_metric(ra, y, idx, fn) - _boot_metric(rb, y, idx, fn)
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return point, lo, hi, min(p, 1.0)


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(pvals) - k) * pvals[i])
        adj[i] = min(run, 1.0)
    return adj


PREREGISTERED = {"mobilenetv3_l", "efficientnet_b0", "mobilevit_s", "vim_ti", "convnext_t", "swinv2_t", "vmamba_t",
                  "mambaout_t", "convnext_b", "swinv2_b", "vmamba_b", "swinv2_l", "mobilenetv3_l_int8"}


def hypothesis_tests(runs, summary, ys):
    """H1/H2 use only the 12 pre-registered models (later additions must not change the comparators)."""
    rows = []
    s = "ham_test"
    all_runs, runs = runs, {k: v for k, v in runs.items() if k in PREREGISTERED}
    y = ys[s]
    tier_of = {m: REGISTRY[m.replace("_int8", "")].tier for m in all_runs}
    fam_of = {m: REGISTRY[m.replace("_int8", "")].family for m in all_runs}
    test_bacc = summary[summary.set == s].set_index("model").bacc_mean

    # H1: SSM vs best non-SSM of the same tier (TOST, +-2 points)
    for tier in ("S", "M", "L"):
        ssm = [m for m in runs if tier_of[m] == tier and fam_of[m] == "SSM"]
        other = [m for m in runs if tier_of[m] == tier and fam_of[m] in ("CNN", "Transformer")]
        if not ssm or not other:
            continue
        # comparator chosen on validation, not test
        val_bacc = summary[summary.set == "ham_val"].set_index("model").bacc_mean if "ham_val" in summary.set.values else test_bacc
        ref = max(other, key=lambda m: val_bacc.get(m, -1))
        for m in ssm:
            d, lo, hi, p = paired_bootstrap(runs[m], runs[ref], y, bacc_fn(s))
            rows.append(dict(hypothesis="H1", tier=tier, model=m, comparator=ref, metric="bacc", diff=d, ci_lo=lo, ci_hi=hi, p=p,
                             margin=0.02, supported=bool(lo > -0.02 and hi < 0.02)))

    # Pairwise family comparisons within tier (all pairs), Holm-adjusted
    pair_rows = []
    for tier in ("S", "M", "L"):
        ms = [m for m in all_runs if tier_of[m] == tier and not m.endswith("_int8")]  # secondary: all models
        for i, a in enumerate(ms):
            for b in ms[i + 1:]:
                d, lo, hi, p = paired_bootstrap(all_runs[a], all_runs[b], y, bacc_fn(s))
                pa = np.mean([r["probs"][s][:, MEL] for r in all_runs[a]], 0)
                pb = np.mean([r["probs"][s][:, MEL] for r in all_runs[b]], 0)
                pd_, auc_a, auc_b = delong(y == MEL, pa, pb)
                pair_rows.append(dict(tier=tier, a=a, b=b, bacc_diff=d, ci_lo=lo, ci_hi=hi, p_boot=p,
                                      mel_auc_a=auc_a, mel_auc_b=auc_b, p_delong=pd_))
    pairs = pd.DataFrame(pair_rows)
    if len(pairs):
        pairs["p_boot_holm"] = holm(pairs.p_boot.values)
        pairs["p_delong_holm"] = holm(pairs.p_delong.values)

    # H2: INT8 MobileNetV3 vs best model (chosen on validation), melanoma sensitivity @80% spec
    edge = "mobilenetv3_l_int8" if "mobilenetv3_l_int8" in runs else "mobilenetv3_l"
    val = summary[summary.set == "ham_val"].set_index("model").bacc_mean
    best = max((m for m in runs if not m.endswith("_int8")), key=lambda m: val.get(m, -1))
    for spec in SPECS:
        d, lo, hi, p = paired_bootstrap(runs[edge], runs[best], y, mel_sens_fn(s, spec))
        rows.append(dict(hypothesis="H2", tier="-", model=edge, comparator=best, metric=f"mel_sens@{spec}",
                         diff=d, ci_lo=lo, ci_hi=hi, p=p, margin=0.05, supported=bool(lo > -0.05)))
    d, lo, hi, p = paired_bootstrap(runs[edge], runs[best], y, bacc_fn(s))
    rows.append(dict(hypothesis="H2-secondary", tier="-", model=edge, comparator=best, metric="bacc",
                     diff=d, ci_lo=lo, ci_hi=hi, p=p, margin=np.nan, supported=np.nan))
    return pd.DataFrame(rows), pairs, best


def main():
    RESULTS.mkdir(exist_ok=True)
    runs, lrs = collect(extra_dirs=[RUNS / "int8", RUNS / "edge_extra"])
    (RESULTS / "chosen_lr.json").write_text(json.dumps(lrs, indent=1))
    calib = {m: {str(r["seed"]): {"T": r["T"], "mel_thr": {str(k): float(v) for k, v in r["thr"].items()}} for r in rs}
             for m, rs in runs.items()}
    (RESULTS / "calibration.json").write_text(json.dumps(calib, indent=1))
    sets = {s for rs in runs.values() for r in rs for s in r["probs"]}
    ys = {s: labels(s) for s in ["ham_val", *TEST_SETS] if s in sets}
    per_run = per_run_table(runs, ys)
    per_run.to_csv(RESULTS / "per_run_metrics.csv", index=False)
    summary = summarize(per_run)
    summary.to_csv(RESULTS / "summary_metrics.csv", index=False)
    hyp, pairs, best = hypothesis_tests(runs, summary, ys)
    hyp.to_csv(RESULTS / "hypothesis_tests.csv", index=False)
    pairs.to_csv(RESULTS / "pairwise_within_tier.csv", index=False)
    cols = ["label", "tier", "n_seeds", "bacc_mean", "bacc_sd", "macro_f1_mean", "macro_auc_mean", "mel_sens@0.8_mean", "malignant_auc_mean", "ece_mean"]
    for s in ys:
        print(f"\n== {s}")
        print(summary[summary.set == s][cols].sort_values("bacc_mean", ascending=False).to_string(index=False, float_format="%.3f"))
    print("\nBest (by val):", best)
    print(hyp.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
