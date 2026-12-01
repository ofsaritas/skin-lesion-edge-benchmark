"""Builds index CSVs, the lesion-level HAM10000 split and uint8 image caches.

Every image is center-cropped to a square and resized to CACHE_SIZE so that all
downstream code (training, evaluation, robustness, XAI) reads one array per set.
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from common import CLASSES, DATA, RAW, SPLIT_SEED, CACHE_SIZE

ISIC = RAW / "isic2018"
PAD = RAW / "pad_ufes_20"
HAMDV = RAW / "ham_dataverse"

# PAD-UFES-20 -> HAM10000 label space. ACK and SCC (incl. Bowen's) map to AKIEC,
# which in HAM10000 covers actinic keratoses and intraepithelial carcinoma.
PAD_MAP = {"MEL": "MEL", "NEV": "NV", "BCC": "BCC", "ACK": "AKIEC", "SCC": "AKIEC", "SEK": "BKL"}


def _onehot_gt(csv):
    gt = pd.read_csv(csv)
    gt["dx"] = gt[CLASSES].values.argmax(1)
    return gt[["image", "dx"]]


def build_ham():
    gt = _onehot_gt(ISIC / "ISIC2018_Task3_Training_GroundTruth" / "ISIC2018_Task3_Training_GroundTruth.csv")
    grp = pd.read_csv(ISIC / "ISIC2018_Task3_Training_LesionGroupings.csv")
    df = gt.merge(grp, on="image", validate="1:1")
    meta = pd.read_csv(HAMDV / "HAM10000_metadata.csv").rename(columns={"image_id": "image"})
    df = df.merge(meta[["image", "dx_type", "age", "sex", "localization", "dataset"]], on="image", how="left", validate="1:1")
    df["path"] = [str(ISIC / "ISIC2018_Task3_Training_Input" / f"{i}.jpg") for i in df.image]

    # 20 grouped, stratified folds -> 3 test, 3 val, 14 train (70/15/15), no lesion shared.
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SPLIT_SEED)
    fold = np.empty(len(df), int)
    for k, (_, idx) in enumerate(sgkf.split(df, df.dx, groups=df.lesion_id)):
        fold[idx] = k
    df["split"] = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))
    for s in ("train", "val", "test"):
        assert not set(df[df.split == s].lesion_id) & set(df[df.split != s].lesion_id)
    return df


def build_isic(part):
    df = _onehot_gt(ISIC / f"ISIC2018_Task3_{part}_GroundTruth" / f"ISIC2018_Task3_{part}_GroundTruth.csv")
    df["path"] = [str(ISIC / f"ISIC2018_Task3_{part}_Input" / f"{i}.jpg") for i in df.image]
    return df


def build_pad():
    meta = pd.read_csv(PAD / "metadata.csv")
    imgs = {p.name: p for p in PAD.rglob("*.png")}
    meta = meta[meta.img_id.isin(imgs)].copy()
    meta["image"] = meta.img_id
    meta["dx"] = meta.diagnostic.map(PAD_MAP).map(CLASSES.index)
    meta["path"] = [str(imgs[i]) for i in meta.img_id]
    return meta[["image", "dx", "path", "diagnostic", "patient_id", "lesion_id", "fitspatrick", "biopsed"]]


def _square(im, resample):
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(im.resize((CACHE_SIZE, CACHE_SIZE), resample))


def load_square(path):
    return _square(Image.open(path).convert("RGB"), Image.BICUBIC).astype(np.uint8)


def load_mask(image_id):
    path = HAMDV / "seg" / "HAM10000_segmentations_lesion_tschandl" / f"{image_id}_segmentation.png"
    return _square(Image.open(path).convert("L"), Image.NEAREST) > 127


def cache(name, df, workers):
    out = DATA / "cache" / f"{name}.npy"
    df = df.reset_index(drop=True)
    df.to_csv(DATA / "index" / f"{name}.csv", index=False)
    if out.exists() and np.load(out, mmap_mode="r").shape[0] == len(df):
        print(f"{name}: cached ({len(df)})")
        return
    with Pool(workers) as pool:
        arr = np.stack(pool.map(load_square, df.path, chunksize=32))
    np.save(out, arr)
    print(f"{name}: {arr.shape}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--sets", nargs="*", default=["ham", "isic_val", "isic_test", "pad"])
    a = ap.parse_args()
    (DATA / "cache").mkdir(parents=True, exist_ok=True)
    (DATA / "index").mkdir(parents=True, exist_ok=True)

    if "ham" in a.sets:
        ham = build_ham()
        ham.to_csv(DATA / "index" / "ham_split.csv", index=False)
        for s in ("train", "val", "test"):
            cache(f"ham_{s}", ham[ham.split == s], a.workers)
        print(pd.crosstab(ham.dx.map(dict(enumerate(CLASSES))), ham.split, margins=True))
        with Pool(a.workers) as pool:
            masks = np.stack(pool.map(load_mask, ham[ham.split == "test"].image, chunksize=32))
        np.save(DATA / "cache" / "ham_test_mask.npy", masks)
        print("ham_test_mask:", masks.shape, f"mean lesion area {masks.mean():.3f}")
    if "isic_val" in a.sets:
        cache("isic_val", build_isic("Validation"), a.workers)
    if "isic_test" in a.sets:
        cache("isic_test", build_isic("Test"), a.workers)
    if "pad" in a.sets:
        cache("pad", build_pad(), a.workers)
    if "pad_split" in a.sets:
        split_pad()


def split_pad():
    """Patient-level 60/20/20 split of PAD-UFES-20 for the smartphone-adaptation experiment."""
    from sklearn.model_selection import StratifiedGroupKFold
    idx = pd.read_csv(DATA / "index" / "pad.csv")
    arr = np.load(DATA / "cache" / "pad.npy", mmap_mode="r")
    fold = np.empty(len(idx), int)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    for k, (_, te) in enumerate(sgkf.split(idx, idx.dx, groups=idx.patient_id)):
        fold[te] = k
    parts = {"pad_test": fold == 0, "pad_val": fold == 1, "pad_train": fold >= 2}
    for name, m in parts.items():
        sub = idx[m].reset_index(drop=True)
        sub["pad_row"] = np.where(m)[0]
        sub.to_csv(DATA / "index" / f"{name}.csv", index=False)
        np.save(DATA / "cache" / f"{name}.npy", np.asarray(arr[m]))
        print(name, len(sub), sub.patient_id.nunique(), sub.diagnostic.value_counts().to_dict())
    for a_, b_ in (("pad_train", "pad_val"), ("pad_train", "pad_test"), ("pad_val", "pad_test")):
        assert not set(idx[parts[a_]].patient_id) & set(idx[parts[b_]].patient_id)


if __name__ == "__main__":
    main()
