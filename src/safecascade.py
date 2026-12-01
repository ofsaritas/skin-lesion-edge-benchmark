"""SafeCascade (pre-registration Amendment 2): KD edge model + prior-corrected calibration
+ conformal malignancy gate + acquisition-shift (energy) gate + uncertainty gate.

Everything is fitted on ham_val and applied unchanged to the test sets; edge and
cloud runs are paired by seed.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from analyze import labels
from common import CLASSES, MALIGNANT, RESULTS, RUNS
from metrics import MEL, fit_temperature, softmax, threshold_at_spec

CHOSEN = json.loads((RUNS / "main" / "chosen_lr.json").read_text())
PRIOR = np.bincount(labels("ham_train"), minlength=len(CLASSES)) / len(labels("ham_train"))
SETS = ["ham_test", "isic_test", "pad"]
ALPHAS = (0.02, 0.05, 0.10)
NBOOT = 2000


def edge_dirs():
    out = {}
    for m in ("mobilenetv3_l", "efficientnet_b0"):
        lr = CHOSEN[m]
        out[f"{m}"] = [RUNS / "main" / f"{m}_lr{lr:g}_s{s}" for s in range(5)]
        out[f"{m}_kd"] = [RUNS / "kd" / f"{m}_lr{lr:g}_s{s}_kd" for s in range(5)]
        out[f"{m}_int8"] = [RUNS / "int8" / f"{m}_int8_s{s}" for s in range(5)]
    return {k: v for k, v in out.items() if all((d / "logits.npz").exists() for d in v)}


def load(d, yval, prior_correct):
    z = dict(np.load(d / "logits.npz"))
    if prior_correct:
        z = {s: v + np.log(PRIOR) for s, v in z.items()}
    t = fit_temperature(z["ham_val"], yval)
    p = {s: softmax(v / t) for s, v in z.items()}
    energy = {s: -np.log(np.exp(v - v.max(1, keepdims=True)).sum(1)) - v.max(1) for s, v in z.items()}
    return p, energy, threshold_at_spec(p["ham_val"][:, MEL], yval == MEL, 0.8)


def crc_lambda(pmal_val_malignant, alpha):
    """Conformal risk control for loss 1[P_mal < lambda] on malignant calibration cases."""
    s = np.sort(pmal_val_malignant)
    n = len(s)
    k = int(np.floor(alpha * (n + 1) - 1))  # max number of calibration malignant cases allowed below lambda
    return 0.0 if k < 0 else s[min(k, n - 1)] if k < n else 1.0


def bacc(y, pred):
    return np.mean([(pred[y == c] == c).mean() for c in np.unique(y)])


def system(edge, cloud, s, y, lam, e_thr, tau, use_ood=True):
    pe, pc = edge["p"][s], cloud["p"][s]
    pmal = pe[:, MALIGNANT].sum(1)
    refer = (pmal >= lam) | np.isin(pe.argmax(1), MALIGNANT) | ((1 - pe.max(1)) > tau)
    if use_ood:
        refer |= edge["energy"][s] > e_thr
    pred = np.where(refer, pc.argmax(1), pe.argmax(1))
    mel = np.where(refer, pc[:, MEL] >= cloud["thr"], pe[:, MEL] >= edge["thr"])
    mal = np.isin(y, MALIGNANT)
    return {"referral": refer.mean(), "edge_miss_rate": (mal & ~refer).sum() / max(mal.sum(), 1),
            "bacc": bacc(y, pred), "mel_sens": mel[y == MEL].mean() if (y == MEL).any() else np.nan,
            "ood_flag_rate": (edge["energy"][s] > e_thr).mean() if use_ood else np.nan}


def main():
    yv = labels("ham_val")
    ys = {s: labels(s) for s in ["ham_val", *SETS]}
    cloud_runs = []
    for s in range(5):
        d = RUNS / "main" / f"swinv2_l_lr{CHOSEN['swinv2_l']:g}_s{s}"
        p, e, thr = load(d, yv, prior_correct=False)
        cloud_runs.append({"p": p, "thr": thr})
    rows, ood_rows = [], []
    for edge_key, dirs in edge_dirs().items():
        for prior_correct in (False, True):
            edges = []
            for d in dirs:
                p, e, thr = load(d, yv, prior_correct)
                edges.append({"p": p, "energy": e, "thr": thr})
            # acquisition-shift gate: AUROC dermoscopic test vs smartphone
            for i, ed in enumerate(edges):
                sc = np.concatenate([ed["energy"]["ham_test"], ed["energy"]["pad"]])
                lab = np.r_[np.zeros(len(ed["energy"]["ham_test"])), np.ones(len(ed["energy"]["pad"]))]
                msp = np.concatenate([1 - ed["p"]["ham_test"].max(1), 1 - ed["p"]["pad"].max(1)])
                ood_rows.append({"edge": edge_key, "prior_correct": prior_correct, "seed": i,
                                 "auroc_energy": roc_auc_score(lab, sc), "auroc_msp": roc_auc_score(lab, msp)})
            for alpha in ALPHAS:
                for use_ood in (False, True):
                    per_seed = []
                    for ed, cl in zip(edges, cloud_runs):
                        pv = ed["p"]["ham_val"]
                        lam = crc_lambda(pv[np.isin(yv, MALIGNANT), :][:, MALIGNANT].sum(1), alpha)
                        e_thr = np.quantile(ed["energy"]["ham_val"], 0.95)
                        cloud_val = bacc(yv, cl["p"]["ham_val"].argmax(1))
                        # tau: least referral whose validation system bacc is within 1 point of the cloud model
                        tau = 1.0
                        for t in np.sort(1 - pv.max(1))[::-1]:
                            if system(ed, cl, "ham_val", yv, lam, e_thr, t, use_ood)["bacc"] >= cloud_val - 0.01:
                                tau = t
                                break
                            tau = t
                        per_seed.append({s: system(ed, cl, s, ys[s], lam, e_thr, tau, use_ood) for s in ["ham_val", *SETS]}
                                        | {"lam": lam, "tau": tau})
                    for s in ["ham_val", *SETS]:
                        r = {k: np.nanmean([ps[s][k] for ps in per_seed]) for k in per_seed[0][s]}
                        r_sd = {f"{k}_sd": np.nanstd([ps[s][k] for ps in per_seed]) for k in ("referral", "edge_miss_rate", "bacc", "mel_sens")}
                        rows.append({"edge": edge_key, "prior_correct": prior_correct, "alpha": alpha, "ood_gate": use_ood, "set": s,
                                     "lambda_mean": np.mean([ps["lam"] for ps in per_seed]),
                                     "tau_mean": np.mean([ps["tau"] for ps in per_seed])} | r | r_sd)
    # reference points
    for s in ["ham_val", *SETS]:
        y = ys[s]
        rows.append({"edge": "cloud_only(swinv2_l)", "set": s, "referral": 1.0, "edge_miss_rate": 0.0,
                     "bacc": np.mean([bacc(y, c["p"][s].argmax(1)) for c in cloud_runs]),
                     "mel_sens": np.mean([(c["p"][s][:, MEL] >= c["thr"])[y == MEL].mean() for c in cloud_runs])})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "safecascade.csv", index=False)
    pd.DataFrame(ood_rows).groupby(["edge", "prior_correct"])[["auroc_energy", "auroc_msp"]].agg(["mean", "std"]).to_csv(RESULTS / "acquisition_shift_auroc.csv")
    show = df[(df.set == "ham_test") & ((df.prior_correct == True) | df.prior_correct.isna())]
    print(show[["edge", "alpha", "ood_gate", "referral", "edge_miss_rate", "bacc", "mel_sens"]].to_string(index=False, float_format="%.3f"))
    print(pd.DataFrame(ood_rows).groupby(["edge", "prior_correct"])[["auroc_energy", "auroc_msp"]].mean())


if __name__ == "__main__":
    main()
