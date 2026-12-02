from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from metrics import MEL, fit_temperature, softmax, threshold_at_spec

NBOOT = 10000
SEED = 20261202


def load_scores(model, seed, chosen_lrs, validation, test):
    if model.endswith("_int8"):
        directory = ROOT / "runs/int8" / f"{model}_s{seed}"
    else:
        directory = ROOT / "runs/main" / f"{model}_lr{chosen_lrs[model]}_s{seed}"
    with np.load(directory / "logits.npz") as logits:
        val = logits["ham_val"]
        held_out = logits["ham_test"]
    assert val.shape == (len(validation), 7)
    assert held_out.shape == (len(test), 7)
    return val, held_out


def bootstrap_weights(groups):
    _, group_ids = np.unique(groups, return_inverse=True)
    count = group_ids.max() + 1
    rng = np.random.default_rng(SEED)
    return group_ids, rng.multinomial(count, np.full(count, 1 / count), size=NBOOT)


def run():
    torch.set_num_threads(1)
    validation = pd.read_csv(ROOT / "data/index/ham_val.csv").dx.to_numpy()
    test = pd.read_csv(ROOT / "data/index/ham_test.csv")
    y = test.dx.to_numpy()
    split = pd.read_csv(ROOT / "data/index/ham_split.csv")
    assert split.loc[split.split.eq("test"), ["image", "dx", "lesion_id"]].reset_index(drop=True).equals(test[["image", "dx", "lesion_id"]])
    base = pd.read_csv(ROOT / "results/hypothesis_tests.csv")
    lr = pd.read_csv(ROOT / "results/lr_search.csv", dtype={"lr": str})
    chosen = lr.loc[lr.groupby("model").val_bacc.idxmax()].set_index("model").lr.to_dict()
    scores = {}
    for model in sorted(set(base.model) | set(base.comparator)):
        scores[model] = [load_scores(model, seed, chosen, validation, test) for seed in range(5)]

    overlaps = json.loads((ROOT / "yeni_analiz/ham_ortusme_ozet.json").read_text())["linked_lesion_reasons"]
    subsets = {"all": np.ones(len(y), dtype=bool), "excluding_linked": ~test.lesion_id.isin(overlaps).to_numpy()}
    assert subsets["excluding_linked"].sum() == 1496
    boot = {name: bootstrap_weights(test.lesion_id.to_numpy()[mask]) for name, mask in subsets.items()}
    outputs = []
    for row in base.itertuples(index=False):
        level = None if row.metric == "bacc" else float(row.metric.split("@")[1])
        hits = []
        specs = []
        for model in (row.model, row.comparator):
            per_seed = []
            per_spec = []
            for val, tst in scores[model]:
                if level is None:
                    hit = tst.argmax(1) == y
                else:
                    temperature = fit_temperature(val, validation)
                    threshold = threshold_at_spec(softmax(val / temperature)[:, MEL], validation == MEL, level)
                    hit = softmax(tst / temperature)[:, MEL] >= threshold
                    per_spec.append((~hit[y != MEL]).mean())
                per_seed.append(hit)
            hits.append(np.mean(per_seed, axis=0))
            specs.append(np.mean(per_spec) if per_spec else np.nan)
        difference = hits[0] - hits[1]
        for name, mask in subsets.items():
            group_ids, weights = boot[name]
            labels = [MEL] if level is not None else np.unique(y)
            numerators = []
            denominators = []
            for label in labels:
                use = y[mask] == label
                ids = group_ids[use]
                numerators.append(np.bincount(ids, weights=difference[mask][use], minlength=weights.shape[1]))
                denominators.append(np.bincount(ids, minlength=weights.shape[1]))
            num = np.asarray(numerators)
            den = np.asarray(denominators)
            point = (num.sum(axis=1) / den.sum(axis=1)).mean()
            if name == "all":
                assert np.isclose(point, row.diff, atol=1e-12), (row.model, point, row.diff)
            boot_den = (den @ weights.T).astype(float)
            boot_den[boot_den == 0] = np.nan
            draws = ((num @ weights.T) / boot_den).mean(axis=0)
            valid = draws[np.isfinite(draws)]
            lo, hi = np.percentile(valid, [2.5, 97.5])
            supported = ""
            if row.hypothesis == "H1":
                supported = lo > -row.margin and hi < row.margin
            elif row.hypothesis == "H2":
                supported = lo > -row.margin
            outputs.append(dict(hypothesis=row.hypothesis, tier=row.tier, model=row.model,
                                comparator=row.comparator, metric=row.metric, subset=name,
                                n_images=int(mask.sum()), n_lesions=weights.shape[1],
                                difference=point, ci95_low=lo, ci95_high=hi, margin=row.margin,
                                criterion_met=supported, excluded_draws=NBOOT-len(valid),
                                bootstrap_draws=NBOOT, bootstrap_seed=SEED,
                                full_test_specificity_model=specs[0], full_test_specificity_comparator=specs[1]))
    result = pd.DataFrame(outputs)
    result.to_csv(ROOT / "yeni_analiz/ham_h1_h2_lesion_bootstrap.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    run()
