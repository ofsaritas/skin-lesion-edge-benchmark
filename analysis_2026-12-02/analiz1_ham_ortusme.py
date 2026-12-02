"""Part 1: HAM10000 split overlap audit and test-set sensitivity analysis.
Uses only stored files and stored logits. Trains nothing, changes no split.
Run from this folder:  python analiz1_ham_ortusme.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
CLASSES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]  # src/common.py

idx = pd.read_csv(ROOT / "data/index/ham_split.csv")
idx["image"] = idx["image"].astype(str)
report = {}

# ---- 1. identifier overlaps and per-split counts
sets_img = {s: set(g.image) for s, g in idx.groupby("split")}
sets_les = {s: set(g.lesion_id) for s, g in idx.groupby("split")}
report["rows"] = len(idx)
report["image_ids_unique"] = bool(idx.image.is_unique)
report["per_split"] = {s: {"images": len(sets_img[s]), "lesions": len(sets_les[s])} for s in ["train", "val", "test"]}
pairs = [("train", "val"), ("train", "test"), ("val", "test")]
report["image_id_overlap"] = {f"{a}-{b}": len(sets_img[a] & sets_img[b]) for a, b in pairs}
report["lesion_id_overlap"] = {f"{a}-{b}": len(sets_les[a] & sets_les[b]) for a, b in pairs}

# ---- 2. published pairs (source csv of the authors' repository; figure checked by eye)
src = pd.read_csv(OUT / "kaynak_newly_discovered_duplicates.csv")
src["a"] = src.from_img.str.replace(".jpg", "", regex=False)
src["b"] = src.to_img.str.replace(".jpg", "", regex=False)
by_img = idx.set_index("image")
rows = []
for i, r in src.iterrows():
    row = {"pair": i + 1, "similarity": r.similarity, "image_a": r.a, "image_b": r.b, "source": "Fig5 / authors' newly_discovered_duplicates.csv"}
    ok = r.a in by_img.index and r.b in by_img.index
    row["found_in_index"] = ok
    if ok:
        A, B = by_img.loc[r.a], by_img.loc[r.b]
        row.update(lesion_a=A.lesion_id, lesion_b=B.lesion_id, split_a=A.split, split_b=B.split, dx_a=CLASSES[int(A.dx)], dx_b=CLASSES[int(B.dx)],
                   different_lesion_id=A.lesion_id != B.lesion_id, crosses_splits=A.split != B.split,
                   direction="-".join(sorted([A.split, B.split])) if A.split != B.split else "same split")
    rows.append(row)
P = pd.DataFrame(rows)
P.to_csv(OUT / "ham_ortusme_ciftleri.csv", index=False)
report["pairs_in_source"] = len(src)
report["pairs_found_in_index"] = int(P.found_in_index.sum())
report["pairs_with_different_lesion_id"] = int(P.different_lesion_id.sum())
report["pairs_crossing_splits"] = int(P.crosses_splits.sum())
report["crossing_by_direction"] = P[P.crosses_splits].direction.value_counts().to_dict()

# connected groups (union of pair edges AND shared lesion_id) among images in the pairs
parent = {}
def find(x):
    parent.setdefault(x, x)
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x
def union(a, b):
    parent[find(a)] = find(b)
for _, r in P.iterrows():
    union(r.image_a, r.image_b)
n_pair_images = len(set(P.image_a) | set(P.image_b))
report["unique_images_in_pairs"] = n_pair_images
report["unique_lesions_in_pairs"] = len(set(P.lesion_a) | set(P.lesion_b))
report["image_in_more_than_one_pair"] = int(len(P) * 2 - n_pair_images)
groups = {}
for im in set(P.image_a) | set(P.image_b):
    groups.setdefault(find(im), set()).add(im)
report["pair_groups"] = len(groups)
report["pair_group_sizes"] = sorted(len(g) for g in groups.values())

# ---- 3. sensitivity on the test split.
# A test lesion is "linked" if (a) its lesion_id also occurs in train or val, or (b) it is in a published pair
# whose partner lies in train or val. All images of every linked test lesion are excluded.
test = idx[idx.split == "test"]
linked_les = {}
for l in set(test.lesion_id) & (sets_les["train"] | sets_les["val"]):
    linked_les.setdefault(l, set()).add("same lesion_id elsewhere")
for _, r in P.iterrows():
    for me, other, sm, so in ((r.image_a, r.image_b, r.split_a, r.split_b), (r.image_b, r.image_a, r.split_b, r.split_a)):
        if sm == "test" and so in ("train", "val"):
            linked_les.setdefault(by_img.loc[me].lesion_id, set()).add(f"published pair with {so} image {other}")
report["test_lesions_linked_to_train_or_val"] = len(linked_les)
excl_mask = test.lesion_id.isin(linked_les).to_numpy()
report["test_images_excluded"] = int(excl_mask.sum())
report["test_lesions_excluded"] = int(test[excl_mask].lesion_id.nunique())
report["test_images_total"] = len(test)
report["test_lesions_total"] = int(test.lesion_id.nunique())
report["excluded_by_class"] = test[excl_mask].dx.map(lambda v: CLASSES[int(v)]).value_counts().to_dict()
report["linked_lesion_reasons"] = {k: sorted(v) for k, v in linked_les.items()}

# order check: logits row order = data/index/ham_test.csv
ht = pd.read_csv(ROOT / "data/index/ham_test.csv")
report["ham_test_csv_order_equals_split_test_order"] = bool((ht.image.astype(str).to_numpy() == test.image.to_numpy()).all())
report["ham_test_csv_labels_equal"] = bool((ht.dx.to_numpy() == test.dx.to_numpy()).all())
y = test.dx.to_numpy().astype(int)

sens = []
for name, d, lr in (("ConvNeXt-Base", "convnext_b", "0.0003"), ("SwinV2-Large", "swinv2_l", "3e-05")):
    for s in range(5):
        p = ROOT / f"runs/main/{d}_lr{lr}_s{s}/logits.npz"
        z = np.load(p)["ham_test"]
        pred = z.argmax(1)
        full = balanced_accuracy_score(y, pred)
        keep = ~excl_mask
        sub = balanced_accuracy_score(y[keep], pred[keep])
        acc_full = (pred == y).mean(); acc_sub = (pred[keep] == y[keep]).mean()
        sens.append(dict(model=name, seed=s, file=str(p.relative_to(ROOT)), key="ham_test", balanced_acc_all=full, balanced_acc_excluded=sub,
                         diff=sub - full, acc_all=acc_full, acc_excluded=acc_sub, n_all=len(y), n_kept=int(keep.sum()),
                         classes_kept=int(len(set(y[keep])))))
S = pd.DataFrame(sens)
S.to_csv(OUT / "ham_duyarlilik_seed_bazinda.csv", index=False)
M = S.groupby("model")[["balanced_acc_all", "balanced_acc_excluded", "diff", "acc_all", "acc_excluded"]].mean()
M["n_seeds"] = 5
M.to_csv(OUT / "ham_duyarlilik_ozet.csv")
report["sensitivity_mean_over_5_seeds"] = M.round(4).to_dict("index")
(OUT / "ham_ortusme_ozet.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k != "linked_lesion_reasons"}, indent=1, default=str))
print(P.to_string())
print(S.round(4).to_string())
