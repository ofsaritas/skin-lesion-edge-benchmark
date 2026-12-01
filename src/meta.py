"""Clinical metadata shared by HAM10000 and PAD-UFES-20: age, sex, anatomical site.

Index 0 of every categorical vocabulary means missing/unknown; ISIC 2018 val/test
have no metadata, so all their fields are missing.
"""
import numpy as np
import pandas as pd
import torch

from common import DATA, RAW

SITES = ["unknown", "back", "lower extremity", "trunk", "upper extremity", "abdomen", "face", "chest", "foot",
         "neck", "scalp", "hand", "ear", "genital", "acral"]
PAD_SITE = {"FACE": "face", "NOSE": "face", "LIP": "face", "FOREARM": "upper extremity", "ARM": "upper extremity",
            "CHEST": "chest", "BACK": "back", "HAND": "hand", "NECK": "neck", "THIGH": "lower extremity",
            "EAR": "ear", "ABDOMEN": "abdomen", "SCALP": "scalp", "FOOT": "foot"}
SEX = {"male": 1, "female": 2}
N_SEX, N_SITE = 3, len(SITES)


def _frame(name):
    idx = pd.read_csv(DATA / "index" / f"{name}.csv")
    if name.startswith("pad"):
        meta = pd.read_csv(RAW / "pad_ufes_20" / "metadata.csv").rename(columns={"img_id": "image"})
        idx = idx[["image"]].merge(meta[["image", "age", "gender", "region"]], on="image", how="left", validate="1:1")
        idx["sex"] = idx.gender.str.lower()
        idx["localization"] = idx.region.map(PAD_SITE)
    for col in ("age", "sex", "localization"):
        if col not in idx:
            idx[col] = np.nan
    return idx


def load_meta(name, device):
    """Returns dict of tensors: age (float, NaN-free), age_missing (bool), sex (long), site (long)."""
    f = _frame(name)
    age = pd.to_numeric(f.age, errors="coerce")
    return {
        "age": torch.tensor(age.fillna(0).values / 100.0, dtype=torch.float32, device=device),
        "age_missing": torch.tensor(age.isna().values, device=device),
        "sex": torch.tensor(f.sex.map(SEX).fillna(0).astype(int).values, device=device),
        "site": torch.tensor(f.localization.map({s: i for i, s in enumerate(SITES)}).fillna(0).astype(int).values, device=device),
    }


def subset(meta, idx):
    return {k: v[idx] for k, v in meta.items()}


def cat(*metas):
    return {k: torch.cat([m[k] for m in metas]) for k in metas[0]}
