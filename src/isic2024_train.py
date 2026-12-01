"""Separate ISIC 2024 experiment. Not the PAD six-class phone run.

SLICE-3D tiles from 3D total-body photography. The question is binary:
malignant (melanoma, BCC, or SCC confirmed by pathology) versus benign.
Indeterminate rows are dropped. ACK is not a class here.

Split is by patient, frozen with seed 0. A patient's lesions stay together.
Train draws every malignant tile and 20 benign tiles per malignant tile.
Val checkpointing uses the same 20:1 draw. The reported test score uses
every test tile, at the natural prevalence.

Headline metric is the ISIC partial AUC above 80% true positive rate.
Its maximum is 0.20. Accuracy is not reported as a result.

Run from src/:
  python -u isic2024_train.py --seeds 0 1 2 3 4
"""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import auc, balanced_accuracy_score, roc_auc_score, roc_curve

from common import IMG_SIZE, RUNS
from models import build
from pad6_train import export_int8
from train import Pipeline, param_groups

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "isic2024" / "data"
OUT = RUNS / "isic2024"
SHARDS = [
    RAW / "train-00000-of-00003.parquet",
    RAW / "train-00001-of-00003.parquet",
    RAW / "train-00002-of-00003.parquet",
]
BENIGN_PER_POS = 20
MIN_TPR = 0.80


def partial_auc(y_true, y_score, min_tpr=MIN_TPR):
    """Area under the ROC where sensitivity stays at or above min_tpr.

    Flipping the label turns that constraint into a max false-positive rate
    of 1 - min_tpr. The score lies in [0, 1 - min_tpr].
    """
    y_true = np.asarray(y_true).astype(np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.min() == y_true.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(1 - y_true, -y_score)
    max_fpr = 1.0 - min_tpr
    stop = int(np.searchsorted(fpr, max_fpr, side="right"))
    fpr_i = np.r_[fpr[:stop], max_fpr]
    tpr_i = np.r_[tpr[:stop], np.interp(max_fpr, fpr, tpr)]
    return float(auc(fpr_i, tpr_i))


def _check_metric():
    perfect = partial_auc([0, 0, 0, 1, 1], [0.0, 0.05, 0.1, 0.9, 1.0])
    flat = partial_auc([0, 0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5, 0.5])
    if not (perfect > 0.15 and flat < 0.08):
        raise SystemExit(f"FAILED metric self-check perfect={perfect} flat={flat}")


def coarse(target, iddx2):
    if int(target) != 1:
        return "BENIGN"
    s = iddx2 or ""
    if "melanocytic" in s or "Melanoma" in s:
        return "MEL"
    if "Follicular" in s or "adnexal" in s:
        return "BCC"
    if "epidermal" in s:
        return "SCC"
    return "MALIGNANT"


def build_index():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "index.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for shard, file in enumerate(SHARDS):
        if not file.exists():
            print(f"FAILED missing {file}", flush=True)
            raise SystemExit(1)
        table = pq.read_table(file, columns=["isic_id", "patient_id", "target", "iddx_1", "iddx_2"])
        n = table.num_rows
        isic = table.column("isic_id").to_pylist()
        patient = table.column("patient_id").to_pylist()
        target = table.column("target").to_pylist()
        iddx1 = table.column("iddx_1").to_pylist()
        iddx2 = table.column("iddx_2").to_pylist()
        for i in range(n):
            if iddx1[i] == "Indeterminate":
                continue
            rows.append({
                "shard": shard, "row": i, "isic_id": isic[i], "patient_id": patient[i],
                "target": int(target[i]), "dx": coarse(target[i], iddx2[i]),
            })
        print(f"[index] shard {shard} kept {n} scanned, running {len(rows)}", flush=True)
    by_patient = {}
    for r in rows:
        by_patient.setdefault(r["patient_id"], []).append(r)
    pos_p, neg_p = [], []
    for pid, group in by_patient.items():
        (pos_p if any(g["target"] == 1 for g in group) else neg_p).append(pid)
    rng = np.random.default_rng(0)

    def cut(ids):
        ids = np.array(ids)
        rng.shuffle(ids)
        n_te = max(1, int(round(0.15 * len(ids))))
        n_va = max(1, int(round(0.15 * len(ids))))
        return set(ids[n_te + n_va:]), set(ids[n_te:n_te + n_va]), set(ids[:n_te])

    tr_p, va_p, te_p = [set() for _ in range(3)]
    for part in (cut(pos_p), cut(neg_p)):
        for bucket, ids in zip((tr_p, va_p, te_p), part):
            bucket |= ids
    split_of = {}
    for name, ids in (("train", tr_p), ("val", va_p), ("test", te_p)):
        for pid in ids:
            split_of[pid] = name
    for r in rows:
        r["split"] = split_of[r["patient_id"]]
    counts = {}
    for r in rows:
        key = r["split"] + ":" + r["dx"]
        counts[key] = counts.get(key, 0) + 1
    payload = {"rows": rows, "counts": counts,
               "patients": {"train": len(tr_p), "val": len(va_p), "test": len(te_p)},
               "pos_patients": len(pos_p), "neg_patients": len(neg_p)}
    path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[index] patients {payload['patients']} pos_patients {len(pos_p)} counts {counts}", flush=True)
    return payload


class Tiles:
    """JPEG bytes for the indexed rows, loaded once per shard."""

    def __init__(self, index):
        self.rows = index["rows"]
        self.bytes = [None] * len(self.rows)
        need = {}
        for i, r in enumerate(self.rows):
            need.setdefault(r["shard"], []).append((r["row"], i))
        for shard, pairs in need.items():
            table = pq.read_table(SHARDS[shard], columns=["image"])
            raw = table.column("image").combine_chunks()
            blobs = raw.field("bytes")
            for row, dest in pairs:
                self.bytes[dest] = blobs[row].as_py()
            print(f"[tiles] shard {shard} loaded {len(pairs)}", flush=True)
            del table, raw, blobs

    def batch(self, idxs, size=256):
        imgs = []
        for i in idxs:
            im = Image.open(io.BytesIO(self.bytes[i])).convert("RGB")
            im = im.resize((size, size), Image.BILINEAR)
            imgs.append(np.asarray(im, dtype=np.uint8))
        return np.stack(imgs)


def resize_batch(uint8_nhwc, size=256):
    t = torch.from_numpy(uint8_nhwc).permute(0, 3, 1, 2).float()
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return t.clamp(0, 255)


def draw(rows, split, rng, benign_per_pos):
    pos = [i for i, r in enumerate(rows) if r["split"] == split and r["target"] == 1]
    neg = [i for i, r in enumerate(rows) if r["split"] == split and r["target"] == 0]
    if not pos or not neg:
        raise SystemExit(f"FAILED empty {split} pos {len(pos)} neg {len(neg)}")
    take = min(len(neg), benign_per_pos * len(pos))
    chosen = rng.choice(neg, size=take, replace=False)
    return np.array(pos, dtype=np.int64), np.array(chosen, dtype=np.int64)


def run_epoch(model, pipe, tiles, rows, pos, neg, batch_pos, bs, train, optimizer, device):
    model.train(train)
    order_p = pos.copy()
    order_n = neg.copy()
    rng = np.random.default_rng()
    rng.shuffle(order_p)
    rng.shuffle(order_n)
    # Walk positives. Each step adds benign tiles to fill the batch.
    losses, seen = [], 0
    n_batches = max(1, int(np.ceil(len(order_p) / batch_pos)))
    neg_chunks = np.array_split(order_n, n_batches)
    pos_chunks = np.array_split(order_p, n_batches)
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for pb, nb in zip(pos_chunks, neg_chunks):
            idxs = np.concatenate([pb, nb])
            y = torch.tensor([rows[i]["target"] for i in idxs], dtype=torch.long, device=device)
            x = resize_batch(tiles.batch(idxs)).to(device)
            x = pipe.normalize(pipe.augment(x))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).float()
                weight = torch.tensor([1.0, float(BENIGN_PER_POS)], device=device)
                loss = F.cross_entropy(logits, y, weight=weight, label_smoothing=0.0)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            losses.append(float(loss))
            seen += len(idxs)
    return float(np.mean(losses)), seen


@torch.no_grad()
def predict_idx(model, pipe, tiles, idxs, device, bs=64):
    model.eval()
    probs = np.empty(len(idxs), dtype=np.float32)
    for start in range(0, len(idxs), bs):
        part = idxs[start:start + bs]
        x = resize_batch(tiles.batch(part)).to(device)
        logits = model(pipe(x)).float()
        probs[start:start + len(part)] = torch.softmax(logits, 1)[:, 1].cpu().numpy()
    return probs


def metrics_at(y, score):
    y = np.asarray(y).astype(np.int32)
    score = np.asarray(score, dtype=np.float64)
    out = {"auc": float(roc_auc_score(y, score)), "pauc80": partial_auc(y, score)}
    # Threshold is chosen here by the caller when it has a validation set.
    return out


def best_threshold(y, score):
    grid = np.quantile(score, np.linspace(0.01, 0.99, 99))
    best_t, best_b = 0.5, -1.0
    for t in grid:
        b = balanced_accuracy_score(y, score >= t)
        if b > best_b:
            best_b, best_t = float(b), float(t)
    return best_t, best_b


def fit_model(name, model, pipe_tr, pipe_ev, tiles, rows, epochs, patience, lr, seed, device):
    rng = np.random.default_rng(seed)
    pos, neg = draw(rows, "train", rng, BENIGN_PER_POS)
    vpos, vneg = draw(rows, "val", np.random.default_rng(10_000 + seed), BENIGN_PER_POS)
    val_idx = np.concatenate([vpos, vneg])
    val_y = np.array([rows[i]["target"] for i in val_idx])
    opt = torch.optim.AdamW(param_groups(model, 0.05), lr=lr, weight_decay=0.05)
    best, best_ep, bad = -1.0, 0, 0
    best_state, hist = None, []
    t0 = time.time()
    for ep in range(epochs):
        if ep:
            pos, neg = draw(rows, "train", rng, BENIGN_PER_POS)
        loss, seen = run_epoch(model, pipe_tr, tiles, rows, pos, neg, 4, 64, True, opt, device)
        score = predict_idx(model, pipe_ev, tiles, val_idx, device)
        m = metrics_at(val_y, score)
        hist.append({"epoch": ep, "loss": loss, "seen": seen, **m})
        print(f"[{name}] ep{ep:02d} loss={loss:.4f} val_auc={m['auc']:.4f} val_pauc80={m['pauc80']:.4f}", flush=True)
        if m["pauc80"] > best:
            best, best_ep, bad = m["pauc80"], ep, 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return best_state, {"best_val_pauc80": best, "best_epoch": best_ep, "epochs_run": len(hist),
                        "train_time_s": time.time() - t0, "history": hist}


def full_split_score(model, pipe, tiles, rows, split, device):
    idxs = [i for i, r in enumerate(rows) if r["split"] == split]
    y = np.array([rows[i]["target"] for i in idxs])
    score = predict_idx(model, pipe, tiles, np.array(idxs), device)
    dx = [rows[i]["dx"] for i in idxs]
    return y, score, dx


def summarize(y, score, dx, threshold):
    m = metrics_at(y, score)
    pred = score >= threshold
    m["bacc"] = float(balanced_accuracy_score(y, pred))
    m["threshold"] = threshold
    m["n"] = int(len(y))
    m["n_pos"] = int(y.sum())
    recall = {}
    for name in ("MEL", "BCC", "SCC"):
        mask = np.array([d == name for d in dx])
        recall[name] = float(pred[mask].mean()) if mask.any() else float("nan")
        recall[name + "_n"] = int(mask.sum())
    benign = np.array([d == "BENIGN" for d in dx])
    recall["benign_specificity"] = float((~pred[benign]).mean()) if benign.any() else float("nan")
    m["recall"] = recall
    return m


def int8_probs(onnx_path, model, tiles, idxs, bs=32):
    import onnxruntime as ort

    mean = np.array(model.norm_mean, np.float32)
    std = np.array(model.norm_std, np.float32)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = np.empty(len(idxs), dtype=np.float32)
    idxs = np.asarray(idxs)
    for start in range(0, len(idxs), bs):
        part = idxs[start:start + bs]
        img = resize_batch(tiles.batch(part)).permute(0, 2, 3, 1).byte().numpy()
        xt = img.astype(np.float32) / 255.0
        xt = (xt - mean) / std
        xt = np.ascontiguousarray(xt.transpose(0, 3, 1, 2))
        # Match export_int8: center crop 256 to IMG_SIZE.
        o = (xt.shape[-1] - IMG_SIZE) // 2
        xt = xt[:, :, o:o + IMG_SIZE, o:o + IMG_SIZE]
        logits = sess.run(None, {"input": xt})[0]
        out[start:start + len(part)] = torch.softmax(torch.from_numpy(logits), 1)[:, 1].numpy()
    return out


def run_seed(seed, tiles, rows, epochs, patience):
    device = "cuda"
    torch.manual_seed(seed)
    dest = OUT / f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "meta.json").exists():
        print(f"seed {seed} already finished", flush=True)
        return
    teacher = build("convnext_t", num_classes=2, pretrained=True).to(device)
    pipe_tr = Pipeline(teacher.norm_mean, teacher.norm_std, True).to(device)
    pipe_ev = Pipeline(teacher.norm_mean, teacher.norm_std, False).to(device)
    state, t_meta = fit_model(f"teacher convnext_t s={seed}", teacher, pipe_tr, pipe_ev, tiles, rows,
                              epochs, patience, 3e-4, seed, device)
    torch.save(state, dest / "teacher.pt")
    y_va, s_va, dx_va = full_split_score(teacher, pipe_ev, tiles, rows, "val", device)
    thr, _ = best_threshold(y_va, s_va)
    y_te, teacher_score, dx_te = full_split_score(teacher, pipe_ev, tiles, rows, "test", device)
    teacher_test = summarize(y_te, teacher_score, dx_te, thr)
    print(f"[teacher s={seed}] test pauc80={teacher_test['pauc80']:.4f} auc={teacher_test['auc']:.4f} bacc={teacher_test['bacc']:.4f}", flush=True)

    student = build("mobilenetv4_s", num_classes=2, pretrained=True).to(device)
    # The student uses its own normalization. The teacher soft targets are
    # computed on the teacher's normalization of the same augmented crop.
    sp_tr = Pipeline(student.norm_mean, student.norm_std, True).to(device)
    sp_ev = Pipeline(student.norm_mean, student.norm_std, False).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    rng = np.random.default_rng(seed + 100)
    opt = torch.optim.AdamW(param_groups(student, 0.05), lr=3e-4, weight_decay=0.05)
    best, best_ep, bad = -1.0, 0, 0
    best_state, hist = None, []
    vpos, vneg = draw(rows, "val", np.random.default_rng(20_000 + seed), BENIGN_PER_POS)
    val_idx = np.concatenate([vpos, vneg])
    val_y = np.array([rows[i]["target"] for i in val_idx])
    t0 = time.time()
    for ep in range(epochs):
        pos, neg = draw(rows, "train", rng, BENIGN_PER_POS)
        student.train()
        order_p, order_n = pos.copy(), neg.copy()
        np.random.default_rng(seed * 1000 + ep).shuffle(order_p)
        np.random.default_rng(seed * 1000 + ep + 1).shuffle(order_n)
        n_batches = max(1, int(np.ceil(len(order_p) / 4)))
        losses = []
        for pb, nb in zip(np.array_split(order_p, n_batches), np.array_split(order_n, n_batches)):
            idxs = np.concatenate([pb, nb])
            y = torch.tensor([rows[i]["target"] for i in idxs], dtype=torch.long, device=device)
            raw = resize_batch(tiles.batch(idxs)).to(device)
            aug = pipe_tr.augment(raw)
            with torch.no_grad():
                t_log = teacher(pipe_tr.normalize(aug)).float()
            s_log = student(sp_tr.normalize(aug)).float()
            hard = F.cross_entropy(s_log, y, weight=torch.tensor([1.0, float(BENIGN_PER_POS)], device=device))
            kd = F.kl_div(F.log_softmax(s_log / 2.0, 1), F.log_softmax(t_log / 2.0, 1),
                          reduction="batchmean", log_target=True) * 4.0
            loss = 0.5 * hard + 0.5 * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss))
        score = predict_idx(student, sp_ev, tiles, val_idx, device)
        m = metrics_at(val_y, score)
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), **m})
        print(f"[student mobilenetv4 s={seed}] ep{ep:02d} loss={np.mean(losses):.4f} val_auc={m['auc']:.4f} val_pauc80={m['pauc80']:.4f}", flush=True)
        if m["pauc80"] > best:
            best, best_ep, bad = m["pauc80"], ep, 0
            best_state = {k: v.detach().cpu() for k, v in student.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    student.load_state_dict(best_state)
    torch.save(best_state, dest / "student.pt")
    y_va, s_va, _ = full_split_score(student, sp_ev, tiles, rows, "val", device)
    s_thr, _ = best_threshold(y_va, s_va)
    y_te, student_score, dx_te = full_split_score(student, sp_ev, tiles, rows, "test", device)
    student_test = summarize(y_te, student_score, dx_te, s_thr)
    print(f"[student s={seed}] test pauc80={student_test['pauc80']:.4f} auc={student_test['auc']:.4f} bacc={student_test['bacc']:.4f}", flush=True)

    # INT8 on a 256-image calibration draw and the full test set.
    rng = np.random.default_rng(seed)
    cal_pos = [i for i, r in enumerate(rows) if r["split"] == "train" and r["target"] == 1]
    cal_neg = [i for i, r in enumerate(rows) if r["split"] == "train" and r["target"] == 0]
    cal = np.concatenate([
        rng.choice(cal_pos, size=min(32, len(cal_pos)), replace=False),
        rng.choice(cal_neg, size=min(224, len(cal_neg)), replace=False),
    ])
    calib = resize_batch(tiles.batch(cal)).permute(0, 2, 3, 1).byte().numpy()
    # The helper's own test score is argmax on two classes. Pass a short
    # slice so the file is written, then score the malignant probability
    # on the full test in batches.
    q = export_int8(student, calib, calib[:32], y_te[:32], dest)
    prob = int8_probs(dest / "student.int8.onnx", student, tiles, [i for i, r in enumerate(rows) if r["split"] == "test"])
    int8_test = summarize(y_te, prob, dx_te, s_thr)
    meta = {
        "seed": seed, "teacher": t_meta, "teacher_test": teacher_test,
        "student_fit": {"best_val_pauc80": best, "best_epoch": best_ep, "epochs_run": len(hist),
                        "train_time_s": time.time() - t0, "history": hist},
        "student_test": student_test, "int8_test": int8_test,
        "int8_MB": q["int8_MB"], "fp32_onnx_MB": q["fp32_onnx_MB"],
        "benign_per_pos": BENIGN_PER_POS, "min_tpr": MIN_TPR,
        "labels": ["BENIGN", "MALIGNANT"],
    }
    (dest / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    np.savez_compressed(dest / "scores_test.npz", y=y_te, teacher=teacher_score,
                        student=student_score, int8=prob, dx=np.array(dx_te))
    print(f"SEED_DONE {seed} teacher {teacher_test['pauc80']:.4f} student {student_test['pauc80']:.4f} int8 {int8_test['pauc80']:.4f}", flush=True)


def main():
    _check_metric()
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=4)
    a = ap.parse_args()
    try:
        index = build_index()
        tiles = Tiles(index)
        for seed in a.seeds:
            run_seed(seed, tiles, index["rows"], a.epochs, a.patience)
    except Exception:
        import traceback
        traceback.print_exc()
        print("FAILED", flush=True)
        raise
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
