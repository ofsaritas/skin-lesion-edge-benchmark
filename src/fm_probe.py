"""Frozen foundation-model linear probes on the existing splits.

Stage 1: each backbone is frozen. Center-crop 224 features are cached per split.
Stage 2: a logistic-regression head is fitted on the cached features only.
  pad6: PAD six diagnoses, frozen patient split, C chosen on pad_val, scored on pad_test.
  ham7: HAM seven classes, C chosen on ham_val, scored on ham_test, isic_test and
        the whole PAD set through the HAM label map (dermoscopy -> phone, zero-shot).
No backbone weight is updated. Gated checkpoints that cannot be loaded are skipped and
retried on the next run, so a Hugging Face token added later is picked up.

Run from src/:  python -u fm_probe.py            (resumable, single instance)
"""
import argparse
import json
import os
import time
import traceback

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

from common import DATA, IMG_SIZE, RESULTS, RUNS

OUT = RUNS / "fm_probe"
FEATS = OUT / "feats"
LOCK = OUT / "lock.json"
PAD6 = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
SPLITS = ["pad_train", "pad_val", "pad_test", "ham_train", "ham_val", "ham_test", "isic_test", "pad"]
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
C_GRID = np.logspace(-4, 2, 13)
NBOOT = 2000


def timm_vit(name):
    def load():
        import timm
        m = timm.create_model(name, pretrained=True, num_classes=0, img_size=IMG_SIZE)
        return m, IMNET_MEAN, IMNET_STD, m
    return load


def hf_clip(repo):
    def load():
        from transformers import CLIPModel
        m = CLIPModel.from_pretrained(repo)
        return m, CLIP_MEAN, CLIP_STD, m.get_image_features
    return load


def open_clip_model(repo):
    def load():
        import open_clip
        m, _, pre = open_clip.create_model_and_transforms(f"hf-hub:{repo}")
        norm = [t for t in pre.transforms if t.__class__.__name__ == "Normalize"][0]
        return m, tuple(norm.mean), tuple(norm.std), m.encode_image
    return load


MODELS = {
    "dinov2_l": timm_vit("vit_large_patch14_dinov2.lvd142m"),
    "dinov3_l": timm_vit("vit_large_patch16_dinov3.lvd1689m"),
    "monet": hf_clip("chanwkim/monet"),
    "biomedclip": open_clip_model("microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"),
}
# Gated on Hugging Face and dropped on 22.10.2026; run explicitly with --models if access is granted.
GATED = {
    "dermfm_zero": open_clip_model("redlessone/DermFM-Zero"),
    "dermlip_panderm_b": open_clip_model("redlessone/DermLIP_PanDerm-base-w-PubMed-256"),
}
MODELS_ALL = MODELS | GATED


def acquire_lock():
    if LOCK.exists():
        pid = json.loads(LOCK.read_text()).get("pid")
        import psutil
        if pid and psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower():
            print(f"another instance runs (pid {pid}), exiting", flush=True)
            raise SystemExit(0)
    LOCK.write_text(json.dumps({"pid": os.getpid(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}))


@torch.no_grad()
def extract(key):
    todo = [s for s in SPLITS if not (FEATS / key / f"{s}.npy").exists()]
    if not todo:
        return True
    try:
        model, mean, std, encode = MODELS_ALL[key]()
    except Exception as e:
        print(f"SKIP {key}: cannot load ({type(e).__name__}: {str(e)[:200]})", flush=True)
        return False
    model = model.cuda().eval()
    mean = torch.tensor(mean, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(std, device="cuda").view(1, 3, 1, 1)
    (FEATS / key).mkdir(parents=True, exist_ok=True)
    for split in todo:
        arr = np.load(DATA / "cache" / f"{split}.npy", mmap_mode="r")
        o = (arr.shape[1] - IMG_SIZE) // 2
        out, t0 = [], time.time()
        for i in range(0, len(arr), 64):
            x = torch.from_numpy(np.ascontiguousarray(arr[i:i + 64, o:o + IMG_SIZE, o:o + IMG_SIZE])).cuda()
            x = (x.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = encode(x)
            out.append(f.float().cpu().numpy())
        f = np.concatenate(out)
        tmp = FEATS / key / f"{split}.tmp.npy"
        np.save(tmp, f.astype(np.float32))
        tmp.replace(FEATS / key / f"{split}.npy")
        print(f"[{key}] {split} {f.shape} {time.time() - t0:.0f}s", flush=True)
    del model
    torch.cuda.empty_cache()
    return True


def labels(split, task):
    idx = pd.read_csv(DATA / "index" / f"{split}.csv")
    if task == "pad6":
        return idx.diagnostic.map({n: i for i, n in enumerate(PAD6)}).to_numpy()
    return idx.dx.fillna(-1).astype(int).to_numpy()


def boot_ci(y, pred, seed=0):
    g = np.random.default_rng(seed)
    s = [balanced_accuracy_score(y[b], pred[b]) for b in (g.integers(0, len(y), len(y)) for _ in range(NBOOT))]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def probe(key, task):
    path = OUT / key / f"{task}.json"
    if path.exists():
        return json.loads(path.read_text())
    tr, va, tests = ("pad_train", "pad_val", ["pad_test"]) if task == "pad6" else ("ham_train", "ham_val", ["ham_test", "isic_test", "pad"])
    load = lambda s: np.load(FEATS / key / f"{s}.npy")
    sc = StandardScaler().fit(load(tr))
    xtr, ytr = sc.transform(load(tr)), labels(tr, task)
    xva, yva = sc.transform(load(va)), labels(va, task)
    grid = []
    for c in C_GRID:
        clf = LogisticRegression(C=c, class_weight="balanced", max_iter=5000).fit(xtr, ytr)
        grid.append(float(balanced_accuracy_score(yva, clf.predict(xva))))
    best_c = float(C_GRID[int(np.argmax(grid))])
    clf = LogisticRegression(C=best_c, class_weight="balanced", max_iter=5000).fit(xtr, ytr)
    res = {"model": key, "task": task, "C": best_c, "val_bacc": max(grid), "c_grid": dict(zip(map(float, C_GRID), grid)),
           "dim": int(xtr.shape[1])}
    (OUT / key).mkdir(parents=True, exist_ok=True)
    logits = {}
    for s in tests:
        y, p = labels(s, task), clf.predict_proba(sc.transform(load(s)))
        keep = y >= 0
        pred = clf.classes_[p.argmax(1)]
        res[f"{s}_bacc"] = float(balanced_accuracy_score(y[keep], pred[keep]))
        res[f"{s}_ci95"] = boot_ci(y[keep], pred[keep])
        res[f"{s}_n"] = int(keep.sum())
        logits[s], logits[f"{s}_y"] = p, y
    np.savez_compressed(OUT / key / f"{task}_probs.npz", **logits)
    path.write_text(json.dumps(res, indent=1))
    print(f"[{key} {task}] C={best_c:g} val={res['val_bacc']:.4f} " +
          " ".join(f"{s}={res[f'{s}_bacc']:.4f}" for s in tests), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    acquire_lock()
    try:
        rows, skipped = [], []
        for key in a.models:
            if not extract(key):
                skipped.append(key)
                continue
            for task in ("pad6", "ham7"):
                rows.append(probe(key, task))
        if rows:
            df = pd.json_normalize(rows).drop(columns=[c for c in pd.json_normalize(rows).columns if c.startswith("c_grid")])
            RESULTS.mkdir(exist_ok=True)
            df.to_csv(RESULTS / "fm_probe.csv", index=False)
        (OUT / "status.json").write_text(json.dumps({"done": [r["model"] for r in rows if r["task"] == "pad6"],
                                                     "skipped": skipped, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
        print(f"SKIPPED {skipped}" if skipped else "ALL_DONE", flush=True)
        if not skipped:
            (OUT / "ALL_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    except Exception:
        traceback.print_exc()
        print("FAILED", flush=True)
        raise
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
