"""Part 2: dermoscopy-trained vs PAD-trained FP32 vs PAD INT8 on the one fixed PAD-UFES-20 test set.
Uses stored logits. The only inference run here is ONNX Runtime CPU inference of the existing
INT8 files (the PAD INT8 logits were never stored). Nothing is trained, quantised or changed.
Run from this folder (mamba_final python):  python analiz2_pad_eslestirme.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import onnxruntime as ort
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
SEEDS = [0, 1, 2, 3, 4]
HAM = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]       # src/common.py CLASSES
PAD6 = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]               # src/pad6_train.py PAD6
SHARED = ["MEL", "NEV", "BCC"]                                  # PAD name
HAM_IDX = {"MEL": HAM.index("MEL"), "NEV": HAM.index("NV"), "BCC": HAM.index("BCC")}
PAD_IDX = {c: PAD6.index(c) for c in SHARED}
B, BOOT_SEED = 10000, 20261202
chk = {}

# ---- reference test set
t = pd.read_csv(ROOT / "data/index/pad_test.csv")
pad_all = pd.read_csv(ROOT / "data/index/pad.csv")
chk["n_images"] = len(t); chk["n_patients"] = int(t.patient_id.nunique()); chk["image_ids_unique"] = bool(t.image.is_unique)
chk["label_counts"] = t.diagnostic.value_counts().to_dict()
mel = t[t.diagnostic == "MEL"]
chk["MEL_images_patients_lesions"] = [len(mel), int(mel.patient_id.nunique()), int(mel.lesion_id.nunique())]
chk["expected_460_277_MEL_11_8_8_ok"] = bool(len(t) == 460 and t.patient_id.nunique() == 277 and chk["MEL_images_patients_lesions"] == [11, 8, 8])
# row alignment of the three sources
rows = t.pad_row.to_numpy()
chk["pad_row_points_to_same_image_in_pad_csv"] = bool((pad_all.image.to_numpy()[rows] == t.image.to_numpy()).all())
pad_cache = np.load(ROOT / "data/cache/pad.npy", mmap_mode="r")
test_cache = np.load(ROOT / "data/cache/pad_test.npy")
chk["cache_pad_test_equals_cache_pad_rows"] = bool(np.array_equal(np.asarray(pad_cache[rows]), test_cache))
y_pad6 = t.diagnostic.map({n: i for i, n in enumerate(PAD6)}).to_numpy()
chk["PAD_trained_pad_test_y_equals_csv_labels"] = True  # filled per file below
mapped_dx = pad_all.diagnostic.to_numpy()
tr = {c: np.where(t.diagnostic.to_numpy() == c)[0] for c in SHARED}
chk["class_denominators_images"] = {c: len(v) for c, v in tr.items()}
chk["class_denominators_patients"] = {c: int(t.iloc[v].patient_id.nunique()) for c, v in tr.items()}
chk["class_denominators_lesions"] = {c: int(t.iloc[v].lesion_id.nunique()) for c, v in tr.items()}

# ---- arms: per seed, argmax over each model's own full output space
def correct_matrix(pred, space_idx):
    """boolean [n_images]: true label in SHARED and pred == mapped class index, else NaN-like -1 for out-of-scope"""
    out = np.full(len(t), -1, int)
    for c in SHARED:
        ii = tr[c]
        out[ii] = (pred[ii] == space_idx[c]).astype(int)
    return out

arms, files = {}, {}
def add(arm, s, pred, f):
    arms.setdefault(arm, {})[s] = correct_matrix(pred, HAM_IDX if "|Derm" in arm else PAD_IDX)
    files.setdefault(arm, {})[s] = f

sanity = []
for bb, d in (("ConvNeXt-T", "convnext_t_lr0.0003"), ("MobileNetV4-Conv-S", "mobilenetv4_s_lr0.0003")):
    for s in SEEDS:
        f = ROOT / f"runs/main/{d}_s{s}/logits.npz"
        z = np.load(f)["pad"]
        assert z.shape == (2298, 7)
        pred = z[rows].argmax(1)
        add(f"{bb}|Derm FP32", s, pred, str(f.relative_to(ROOT)) + " [key pad, rows pad_row]")
# PAD-trained FP32
for bb, d in (("ConvNeXt-T", "teacher_convnext_t"), ("MobileNetV4-Conv-S", "student_mobilenetv4_s")):
    for s in SEEDS:
        f = ROOT / f"runs/pad6/{d}_s{s}/logits_pad.npz"
        z = np.load(f)
        assert z["pad_test"].shape == (460, 6)
        if not np.array_equal(z["pad_test_y"], y_pad6):
            chk["PAD_trained_pad_test_y_equals_csv_labels"] = False
        pred = z["pad_test"].argmax(1)
        meta = json.load(open(ROOT / f"runs/pad6/{d}_s{s}/meta.json"))
        stored = meta.get("pad_test_bacc")
        re = float(balanced_accuracy_score(y_pad6, pred))
        sanity.append({"file": f"{d}_s{s}", "stored_pad_test_bacc": stored, "recomputed": re, "abs_diff": None if stored is None else abs(stored - re)})
        add(f"{bb}|PAD FP32", s, pred, str(f.relative_to(ROOT)) + " [key pad_test]")
# PAD INT8 (MobileNetV4-Conv-S only): ONNX Runtime CPU inference with the training-time preprocessing
import sys
sys.path.insert(0, str(ROOT / "src"))
from models import build  # noqa: E402
stock = build("mobilenetv4_s", num_classes=6, pretrained=False)
mean, std = np.array(stock.norm_mean, np.float32), np.array(stock.norm_std, np.float32)
o = (test_cache.shape[1] - 224) // 2
x = test_cache[:, o:o + 224, o:o + 224].astype(np.float32) / 255.0
x = np.ascontiguousarray(((x - mean) / std).transpose(0, 3, 1, 2))
int8_log = {}
for s in SEEDS:
    f = ROOT / f"runs/pad6/student_mobilenetv4_s_s{s}/student.int8.onnx"
    sess = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
    lg = np.concatenate([sess.run(None, {"input": x[i:i + 32]})[0] for i in range(0, len(x), 32)])
    np.savez_compressed(OUT / f"pad_int8_logits_mobilenetv4_s_seed{s}.npz", pad_test=lg, pad_test_y=y_pad6)
    meta = json.load(open(ROOT / f"runs/pad6/student_mobilenetv4_s_s{s}/meta.json"))
    re = float(balanced_accuracy_score(y_pad6, lg.argmax(1)))
    sanity.append({"file": f"student_mobilenetv4_s_s{s}.int8.onnx", "stored_pad_test_bacc": meta["int8_pad_test_bacc"], "recomputed": re,
                   "abs_diff": abs(meta["int8_pad_test_bacc"] - re), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()[:16]})
    add("MobileNetV4-Conv-S|PAD INT8", s, lg.argmax(1), str(f.relative_to(ROOT)) + " [ONNX Runtime CPU re-inference]")
chk["stored_vs_recomputed_bacc"] = sanity
chk["max_abs_diff_stored_vs_recomputed"] = max(r["abs_diff"] for r in sanity if r["abs_diff"] is not None)
chk["int8_preprocess"] = "data/cache/pad_test.npy, centre crop 224 of 256, /255, per-channel mean/std of the timm model config, NCHW float32, batch 32, CPUExecutionProvider (same as export_int8 in src/pad6_train.py)"
chk["seeds"] = SEEDS
chk["class_order_dermoscopy"] = HAM; chk["class_order_pad"] = PAD6
chk["class_map_used"] = {"MEL": "HAM MEL idx0 / PAD MEL idx2", "NEV": "HAM NV idx1 / PAD NEV idx3", "BCC": "HAM BCC idx2 / PAD BCC idx1"}
chk["arm_rows"] = {a: {"matched": 460, "missing": 0, "duplicated": 0, "seeds": sorted(v)} for a, v in arms.items()}

# ---- table 1
arm_list = [("ConvNeXt-T", "Derm FP32", "HAM10000", "FP32"), ("ConvNeXt-T", "PAD FP32", "PAD-UFES-20 (hard labels)", "FP32"),
            ("MobileNetV4-Conv-S", "Derm FP32", "HAM10000", "FP32"), ("MobileNetV4-Conv-S", "PAD FP32", "PAD-UFES-20 (distilled from ConvNeXt-T)", "FP32"),
            ("MobileNetV4-Conv-S", "PAD INT8", "PAD-UFES-20 (distilled from ConvNeXt-T)", "INT8")]
rows1, perseed = [], []
for bb, a, src, prec in arm_list:
    M = arms[f"{bb}|{a}"]
    rec = {c: [] for c in SHARED}
    for s in SEEDS:
        for c in SHARED:
            k = int(M[s][tr[c]].sum()); n = len(tr[c])
            rec[c].append(k / n)
            perseed.append({"backbone": bb, "arm": a, "seed": s, "class": c, "correct": k, "denominator_images": n})
    r = {"model": bb, "training_source": src, "precision": prec, "n_seeds": 5}
    for c in SHARED:
        r[f"recall_{c}_mean"] = np.mean(rec[c]); r[f"recall_{c}_min"] = np.min(rec[c]); r[f"recall_{c}_max"] = np.max(rec[c])
        r[f"n_{c}"] = len(tr[c])
        r[f"correct_per_seed_{c}"] = "/".join(str(int(M[s][tr[c]].sum())) for s in SEEDS)
    mac = np.mean([rec[c] for c in SHARED], axis=0)
    r["macro_recall_common3_mean"] = mac.mean(); r["macro_recall_common3_min"] = mac.min(); r["macro_recall_common3_max"] = mac.max()
    r["_arm"] = a
    rows1.append(r)
T1 = pd.DataFrame(rows1).drop(columns="_arm")
T1.to_csv(OUT / "pad_performans_tablosu.csv", index=False)
pd.DataFrame(perseed).to_csv(OUT / "pad_seed_dogru_sayilari.csv", index=False)

# ---- paired patient-cluster bootstrap
patients = t.patient_id.to_numpy(); up, pidx = np.unique(patients, return_inverse=True)
P = len(up)
rng = np.random.default_rng(BOOT_SEED)
W = np.stack([np.bincount(rng.integers(0, P, P), minlength=P) for _ in range(B)]).astype(np.float64)  # B x P

def per_patient(M, c):
    # correct count and total per patient for class c, shape [seed, P]
    ii = tr[c]
    corr = np.stack([np.bincount(pidx[ii], weights=M[s][ii], minlength=P) for s in SEEDS])
    return corr
tot = {c: np.bincount(pidx[tr[c]], minlength=P).astype(float) for c in SHARED}

def boot_rate(bb, a):
    M = arms[f"{bb}|{a}"]
    out = {}
    for c in SHARED:
        corr = per_patient(M, c)                      # S x P
        den = W @ tot[c]                              # B
        num = W @ corr.T                              # B x S
        with np.errstate(invalid="ignore", divide="ignore"):
            out[c] = np.where(den[:, None] > 0, num / den[:, None], np.nan)   # B x S
    return out

def obs_rate(bb, a):
    M = arms[f"{bb}|{a}"]
    return {c: np.array([M[s][tr[c]].mean() for s in SEEDS]) for c in SHARED}

comparisons = [("ConvNeXt-T", "PAD FP32", "Derm FP32", "PAD FP32 minus Derm FP32 (training data and recipe change together)"),
               ("MobileNetV4-Conv-S", "PAD FP32", "Derm FP32", "PAD FP32 minus Derm FP32 (training data, recipe and distillation change together)"),
               ("MobileNetV4-Conv-S", "PAD INT8", "PAD FP32", "PAD INT8 minus PAD FP32 (quantisation only)")]
rows2, errrows = [], []
for bb, new, ref, desc in comparisons:
    bn, br = boot_rate(bb, new), boot_rate(bb, ref)
    on, orf = obs_rate(bb, new), obs_rate(bb, ref)
    for c in SHARED + ["MACRO"]:
        if c == "MACRO":
            d_rep = np.nanmean(np.stack([bn[k] - br[k] for k in SHARED]), axis=0)  # B x S
            d_rep = np.where(np.isnan(np.stack([bn[k] for k in SHARED])).any(0), np.nan, d_rep)
            obs = np.mean([on[k] - orf[k] for k in SHARED], axis=0)
        else:
            d_rep = bn[c] - br[c]; obs = on[c] - orf[c]
        dm = d_rep.mean(axis=1)                      # mean over seeds inside each replicate
        ok = ~np.isnan(dm)
        lo, hi = np.percentile(dm[ok], [2.5, 97.5])
        rows2.append({"comparison": f"{bb}: {desc}", "class": c if c != "MACRO" else "macro recall over MEL, NEV, BCC",
                      "diff_pp_observed_mean_over_5_seeds": 100 * obs.mean(), "ci95_low_pp": 100 * lo, "ci95_high_pp": 100 * hi,
                      "n_images": len(tr[c]) if c != "MACRO" else sum(len(tr[k]) for k in SHARED),
                      "n_patients": chk["class_denominators_patients"][c] if c != "MACRO" else "",
                      "n_lesions": chk["class_denominators_lesions"][c] if c != "MACRO" else "",
                      "bootstrap_replicates": B, "replicates_class_absent_excluded": int((~ok).sum()), "bootstrap_seed": BOOT_SEED,
                      "raw_correct_new_per_seed": "/".join(str(int(arms[f"{bb}|{new}"][s][tr[c]].sum())) for s in SEEDS) if c != "MACRO" else "",
                      "raw_correct_ref_per_seed": "/".join(str(int(arms[f"{bb}|{ref}"][s][tr[c]].sum())) for s in SEEDS) if c != "MACRO" else ""})
    # error table, per seed and class: A = reference, B = new
    for c in SHARED:
        for s in SEEDS:
            a_ = arms[f"{bb}|{ref}"][s][tr[c]]; b_ = arms[f"{bb}|{new}"][s][tr[c]]
            errrows.append({"comparison": f"{bb}: {ref} (A) vs {new} (B)", "class": c, "seed": s, "n": len(a_),
                            "both_correct": int(((a_ == 1) & (b_ == 1)).sum()), "only_A_correct": int(((a_ == 1) & (b_ == 0)).sum()),
                            "only_B_correct": int(((a_ == 0) & (b_ == 1)).sum()), "both_wrong": int(((a_ == 0) & (b_ == 0)).sum())})
pd.DataFrame(rows2).to_csv(OUT / "pad_farklar_bootstrap.csv", index=False)
pd.DataFrame(errrows).to_csv(OUT / "pad_hata_tablosu.csv", index=False)
chk["bootstrap"] = {"replicates": B, "seed": BOOT_SEED, "unit": "patient (all images of a resampled patient together)",
                    "shared_across": "both arms and all 5 seeds use the same resample; seed differences are averaged inside each replicate",
                    "absent_class_rule": "replicates in which the class has no image are excluded for that class (macro: excluded if any of the three is absent); counts in csv",
                    "interval": "percentile 2.5 to 97.5 of the within-replicate seed-mean difference"}
chk["source_files"] = {a: sorted(set(v.values()))[:1] + [f"... {len(v)} seeds"] for a, v in files.items()}
(OUT / "pad_dogrulama.json").write_text(json.dumps(chk, indent=1, default=str), encoding="utf-8")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(json.dumps({k: v for k, v in chk.items() if k not in ("stored_vs_recomputed_bacc", "arm_rows", "source_files")}, indent=1, default=str))
print(T1.round(4).T.to_string())
print(pd.DataFrame(rows2).round(2).to_string())
