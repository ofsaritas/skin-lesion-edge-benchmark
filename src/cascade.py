"""Uncertainty-gated edge->cloud cascade (pre-registered H3) and decision-curve analysis.

Edge and cloud runs are paired by seed. All gating thresholds and operating
points are chosen on ham_val and applied unchanged to the test sets.
"""
import json

import numpy as np
import pandas as pd

from analyze import collect, labels
from common import MALIGNANT, RESULTS, RUNS
from metrics import MEL, malignant_score

NBOOT = 2000
SETS = ["ham_test", "isic_test", "pad"]
UNCERTAINTY = {
    "max_softmax": lambda p: 1 - p.max(1),
    "entropy": lambda p: -(p * np.log(p + 1e-12)).sum(1),
    "margin": lambda p: 1 - np.diff(np.sort(p, 1)[:, -2:], axis=1)[:, 0],
}


def decide(edge, cloud, s, tau, unc, safety):
    """Final class and melanoma flag for every image of set s, plus the referral mask."""
    pe, pc = edge["probs"][s], cloud["probs"][s]
    refer = UNCERTAINTY[unc](pe) > tau
    if safety:  # anything the edge calls malignant, or flags as melanoma, goes to the cloud
        refer |= np.isin(pe.argmax(1), MALIGNANT) | (pe[:, MEL] >= edge["thr"][0.8])
    pred = np.where(refer, pc.argmax(1), pe.argmax(1))
    mel = np.where(refer, pc[:, MEL] >= cloud["thr"][0.8], pe[:, MEL] >= edge["thr"][0.8])
    return pred, mel, refer


def bacc(y, pred):
    return np.mean([(pred[y == c] == c).mean() for c in np.unique(y)])


def sens(y, mel):
    return mel[y == MEL].mean() if (y == MEL).any() else np.nan


def sweep(pairs, ys, unc, safety, n=101):
    """Referral curve on validation; tau grid from validation quantiles of edge uncertainty."""
    rows = []
    for q in np.linspace(0, 1, n):
        res = []
        for e, c in pairs:
            u = UNCERTAINTY[unc](e["probs"]["ham_val"])
            tau = np.quantile(u, 1 - q) if q < 1 else -np.inf
            out = {}
            for s in ["ham_val", *[s for s in SETS if s in ys]]:
                pred, mel, refer = decide(e, c, s, tau, unc, safety)
                out[s] = (bacc(ys[s], pred), sens(ys[s], mel), refer.mean())
            res.append((tau, out))
        row = {"unc": unc, "safety": safety, "target_q": q}
        for s in res[0][1]:
            for k, name in enumerate(("bacc", "mel_sens", "referral")):
                row[f"{s}_{name}"] = np.nanmean([r[1][s][k] for r in res])
        row["taus"] = json.dumps([r[0] for r in res])
        rows.append(row)
    return pd.DataFrame(rows)


def reference(pairs, ys, which):
    out = {}
    for s in ["ham_val", *[s for s in SETS if s in ys]]:
        vals = []
        for e, c in pairs:
            r = e if which == "edge" else c
            p = r["probs"][s]
            vals.append((bacc(ys[s], p.argmax(1)), sens(ys[s], p[:, MEL] >= r["thr"][0.8])))
        out[s] = tuple(np.nanmean(vals, 0))
    return out


def choose(curve, cloud_ref, margin_bacc=0.01, margin_sens=0.02):
    ok = curve[(curve.ham_val_bacc >= cloud_ref["ham_val"][0] - margin_bacc) &
               (curve.ham_val_mel_sens >= cloud_ref["ham_val"][1] - margin_sens)]
    return ok.sort_values("ham_val_referral").iloc[0] if len(ok) else None


def bootstrap_h3(pairs, ys, s, taus, unc, safety, seed=0):
    rng = np.random.default_rng(seed)
    y = ys[s]
    dec = [decide(e, c, s, t, unc, safety) for (e, c), t in zip(pairs, taus)]
    cl = [(c["probs"][s].argmax(1), c["probs"][s][:, MEL] >= c["thr"][0.8]) for _, c in pairs]

    def stat(idx):
        db = np.mean([bacc(y[idx], d[0][idx]) - bacc(y[idx], k[0][idx]) for d, k in zip(dec, cl)])
        ds = np.mean([sens(y[idx], d[1][idx]) - sens(y[idx], k[1][idx]) for d, k in zip(dec, cl)])
        return db, ds
    point = stat(np.arange(len(y)))
    boots = np.array([stat(rng.integers(0, len(y), len(y))) for _ in range(NBOOT)])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
    return point, lo, hi, np.mean([d[2].mean() for d in dec])


def random_referral(pairs, ys, s, rate, reps=200, seed=0):
    rng = np.random.default_rng(seed)
    y = ys[s]
    vals = []
    for e, c in pairs:
        pe, pc = e["probs"][s], c["probs"][s]
        for _ in range(reps // len(pairs)):
            refer = rng.random(len(y)) < rate
            vals.append((bacc(y, np.where(refer, pc.argmax(1), pe.argmax(1))),
                         sens(y, np.where(refer, pc[:, MEL] >= c["thr"][0.8], pe[:, MEL] >= e["thr"][0.8]))))
    return np.nanmean(vals, 0)


def oracle(pairs, ys, s):
    y = ys[s]
    vals = []
    for e, c in pairs:
        pe, pc = e["probs"][s], c["probs"][s]
        refer = pe.argmax(1) != y
        vals.append((bacc(y, np.where(refer, pc.argmax(1), pe.argmax(1))), refer.mean()))
    return np.mean(vals, 0)


def decision_curve(runs, ys, models, s="ham_test"):
    y = np.isin(ys[s], MALIGNANT)
    rows = []
    prev = y.mean()
    for pt in np.linspace(0.02, 0.6, 59):
        w = pt / (1 - pt)
        rows.append({"model": "treat_all", "pt": pt, "net_benefit": prev - (1 - prev) * w})
        rows.append({"model": "treat_none", "pt": pt, "net_benefit": 0.0})
        for m in models:
            nb = []
            for r in runs[m]:
                pos = malignant_score(r["probs"][s]) >= pt
                nb.append((pos & y).mean() - (pos & ~y).mean() * w)
            rows.append({"model": m, "pt": pt, "net_benefit": np.mean(nb)})
    return pd.DataFrame(rows)


def main():
    runs, _ = collect(extra_dirs=[RUNS / "int8", RUNS / "edge_extra"])
    sets = {s for rs in runs.values() for r in rs for s in r["probs"]}
    ys = {s: labels(s) for s in ["ham_val", *SETS] if s in sets}
    summ = pd.read_csv(RESULTS / "summary_metrics.csv")
    val = summ[summ.set == "ham_val"].set_index("model").bacc_mean
    cloud_key = max((m for m in runs if not m.endswith("_int8")), key=lambda m: val.get(m, -1))
    edges = [m for m in ("mobilenetv3_l", "mobilenetv3_l_int8", "dermgate_v5", "dermgate2_v5") if m in runs]

    rows, curves = [], []
    for edge_key in edges:
        e_by = {r["seed"]: r for r in runs[edge_key]}
        pairs = [(e_by[r["seed"]], r) for r in runs[cloud_key] if r["seed"] in e_by]
        cloud_ref, edge_ref = reference(pairs, ys, "cloud"), reference(pairs, ys, "edge")
        for unc in UNCERTAINTY:
            for safety in (False, True):
                curve = sweep(pairs, ys, unc, safety)
                curve.insert(0, "edge", edge_key)
                curves.append(curve)
                op = choose(curve, cloud_ref)
                if op is None:
                    rows.append({"edge": edge_key, "cloud": cloud_key, "unc": unc, "safety": safety, "status": "no operating point meets H3 margins on validation"})
                    continue
                taus = json.loads(op.taus)
                for s in [s for s in SETS if s in ys]:
                    (db, ds), lo, hi, rate = bootstrap_h3(pairs, ys, s, taus, unc, safety)
                    rnd = random_referral(pairs, ys, s, rate)
                    orc = oracle(pairs, ys, s)
                    rows.append({
                        "edge": edge_key, "cloud": cloud_key, "unc": unc, "safety": safety, "set": s, "status": "ok",
                        "val_referral": op.ham_val_referral, "referral": rate,
                        "cascade_bacc": cloud_ref[s][0] + db, "cloud_bacc": cloud_ref[s][0], "edge_bacc": edge_ref[s][0],
                        "bacc_diff": db, "bacc_ci_lo": lo[0], "bacc_ci_hi": hi[0],
                        "cascade_mel_sens": cloud_ref[s][1] + ds, "cloud_mel_sens": cloud_ref[s][1], "edge_mel_sens": edge_ref[s][1],
                        "mel_sens_diff": ds, "mel_sens_ci_lo": lo[1], "mel_sens_ci_hi": hi[1],
                        "random_bacc_same_rate": rnd[0], "random_mel_sens_same_rate": rnd[1],
                        "oracle_bacc": orc[0], "oracle_referral": orc[1],
                        "H3_supported": bool(rate <= 0.30 and lo[0] > -0.01 and lo[1] > -0.02) if s == "ham_test" else np.nan,
                        "taus_by_seed": json.dumps(dict(zip([e["seed"] for e, _ in pairs], taus))),
                    })
    pd.concat(curves).drop(columns="taus").to_csv(RESULTS / "cascade_curves.csv", index=False)
    pd.DataFrame(rows).to_csv(RESULTS / "cascade_operating_points.csv", index=False)
    dca_models = list(dict.fromkeys([cloud_key, *edges, *[m for m in ("convnext_t", "swinv2_t", "vmamba_t") if m in runs]]))
    decision_curve(runs, ys, dca_models).to_csv(RESULTS / "decision_curve.csv", index=False)
    print(pd.DataFrame(rows).to_string(float_format="%.3f"))


if __name__ == "__main__":
    main()
