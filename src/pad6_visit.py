"""Visit gate on the frozen PAD-6 image towers.

DermGate mixed metadata tokens into the image sequence and replaced the
classifier. That lost to the backbone. This file keeps the pieces that do
not do that, and leaves the finished ConvNeXt-T and MobileNetV4 weights
unchanged:

- Feature tokenizer for a visit vector, without a missingness token.
  Age is complete. Site is the 14 PAD regions, not the collapsed HAM list.
  itch, hurt, bleed and elevation are False / True / UNK.
  grew and changed are omitted: their UNK rate is about 0.01 on ACK and
  about 0.39 on SCC, so the UNK code is a cancer indicator.
- The DGX gate tanh(u) * sigmoid(v), applied to the pooled visit token.
  It does not run on image tokens and it is not inside the quantized graph.
- The last projection is zero, so step 0 equals the image network
  (same identity start as the JND adapter). A per-class scale starts at 1.
- Image entropy, the cascade's uncertainty score, multiplies the residual.
  Confident photo calls stay put. No referral threshold is fit.
- If the photo's argmax is melanoma, the residual is zero on that row.
  The questionnaire cannot overrule a photo melanoma call.
- The student visit head is distilled to the teacher's fused logits
  (alpha 0.5, T 2) on the same crop. The phone file stays the existing
  INT8 ONNX. The visit residual is added to those logits in FP32.

The leak arm uses the same head plus biopsed and gender-missing. It is the
inflation audit. Gender, Fitzpatrick, diameter, smoke and drink are not used.

Run from src/:  python -u pad6_visit.py --seeds 0 1 2 3 4
"""
import argparse
import faulthandler
import json
import math
import time

faulthandler.enable()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

from common import DATA, IMG_SIZE, RAW, RUNS
from models import build
from pad6_train import PAD6, load_pad
from train import Pipeline, param_groups

MEL_I = PAD6.index("MEL")
REGIONS = ("ABDOMEN", "ARM", "BACK", "CHEST", "EAR", "FACE", "FOOT", "FOREARM",
           "HAND", "LIP", "NECK", "NOSE", "SCALP", "THIGH")
SYMPTOMS = ("itch", "hurt", "bleed", "elevation")
DROPPED = ("grew", "changed")
OUT = RUNS / "pad6_visit"
IMAGE_ROOT = RUNS / "pad6"
D = 32


class VisitGate(nn.Module):
    def __init__(self, n_extra):
        super().__init__()
        self.age = nn.Linear(1, D)
        self.region = nn.Embedding(len(REGIONS), D)
        self.sym = nn.ModuleList(nn.Embedding(3, D) for _ in SYMPTOMS)
        self.extra = nn.Linear(n_extra, D) if n_extra else None
        self.norm = nn.LayerNorm(D)
        self.pw = nn.Linear(D, 2 * D)
        self.drop = nn.Dropout(0.1)
        self.proj = nn.Linear(D, len(PAD6))
        self.alpha = nn.Parameter(torch.ones(len(PAD6)))
        nn.init.normal_(self.region.weight, std=0.02)
        for emb in self.sym:
            nn.init.normal_(emb.weight, std=0.02)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def residual(self, image_logits, age, region, sym, extra):
        tokens = [self.age(age), self.region(region)]
        for k, emb in enumerate(self.sym):
            tokens.append(emb(sym[:, k]))
        if self.extra is not None:
            tokens.append(self.extra(extra))
        h = self.norm(torch.stack(tokens, 1).mean(1))
        u, v = self.pw(h).chunk(2, dim=-1)
        g = self.drop(torch.tanh(u) * torch.sigmoid(v))
        p = image_logits.detach().softmax(dim=1)
        entropy = -(p * p.clamp_min(1e-8).log()).sum(1, keepdim=True) / math.log(len(PAD6))
        r = self.alpha * self.proj(g) * entropy
        veto = image_logits.argmax(dim=1).eq(MEL_I)
        return torch.where(veto.unsqueeze(1), torch.zeros_like(r), r)

    def forward(self, image_logits, age, region, sym, extra):
        return image_logits + self.residual(image_logits, age, region, sym, extra)


class Visit:
    def __init__(self, age, region, sym, extra, keys):
        self.age, self.region, self.sym, self.extra, self.keys = age, region, sym, extra, keys

    def take(self, idx):
        extra = None if self.extra is None else self.extra[idx]
        return self.age[idx], self.region[idx], self.sym[idx], extra


def _sym_code(series):
    v = series.astype(str)
    unknown = ~v.isin(["False", "True", "UNK"])
    if unknown.any():
        raise SystemExit(f"FAILED symptom values {sorted(v[unknown].unique())}")
    return np.where(v.eq("True"), 1, np.where(v.eq("False"), 0, 2)).astype(np.int64)


def load_visit(split, arm, device):
    idx = pd.read_csv(DATA / "index" / f"{split}.csv")
    meta = pd.read_csv(RAW / "pad_ufes_20" / "metadata.csv").rename(columns={"img_id": "image"})
    keep = ["image", "age", "region", "gender", "biopsed", *SYMPTOMS, *DROPPED]
    m = idx[["image", "patient_id", "lesion_id"]].merge(meta[keep], on="image", how="left", validate="1:1")
    if len(m) != len(idx) or not np.array_equal(m.image.to_numpy(), idx.image.to_numpy()):
        raise SystemExit(f"FAILED visit alignment {split}")
    if m.age.isna().any() or m.region.isna().any():
        raise SystemExit(f"FAILED missing age or region in {split}")
    if set(m.region.unique()) - set(REGIONS):
        raise SystemExit(f"FAILED unknown region {sorted(set(m.region.unique()) - set(REGIONS))}")
    age = torch.tensor(m.age.to_numpy(np.float32) / 100.0, dtype=torch.float32, device=device).unsqueeze(1)
    region = torch.tensor(m.region.map({r: i for i, r in enumerate(REGIONS)}).to_numpy(), dtype=torch.long, device=device)
    sym = torch.tensor(np.stack([_sym_code(m[c]) for c in SYMPTOMS], 1), dtype=torch.long, device=device)
    extra = None
    if arm == "leak":
        bits = np.stack([
            m.biopsed.astype(np.float32).to_numpy(),
            m.gender.isna().to_numpy(np.float32),
        ], 1)
        extra = torch.tensor(bits, dtype=torch.float32, device=device)
    keys = (m.patient_id.astype(str) + "|" + m.lesion_id.astype(str)).to_numpy()
    return Visit(age, region, sym, extra, keys)


def unk_audit():
    meta = pd.read_csv(RAW / "pad_ufes_20" / "metadata.csv")
    lines = []
    for c in (*SYMPTOMS, *DROPPED):
        rate = meta.groupby("diagnostic")[c].apply(lambda s: float((s.astype(str) == "UNK").mean()))
        bits = " ".join(f"{k}={v:.3f}" for k, v in rate.items())
        lines.append(f"unk {c} {bits}")
    return lines


def dead_grad_check():
    g = VisitGate(0)
    age = torch.rand(8, 1)
    region = torch.randint(0, len(REGIONS), (8,))
    sym = torch.randint(0, 3, (8, len(SYMPTOMS)))
    img = torch.randn(8, len(PAD6))
    y = torch.randint(0, len(PAD6), (8,))
    z0 = g(img, age, region, sym, None)
    if (z0 - img).abs().max().item() > 1e-6:
        raise SystemExit("FAILED init residual is not zero")
    opt = torch.optim.AdamW(g.parameters(), lr=1e-2)
    loss = F.cross_entropy(g(img, age, region, sym, None), y)
    loss.backward()
    if g.proj.weight.grad is None or g.proj.weight.grad.abs().sum().item() == 0:
        raise SystemExit("FAILED dead gradient on the visit projection")
    opt.step()
    held = torch.full((8, len(PAD6)), -10.0)
    held[:, MEL_I] = 10.0
    z_mel = g(held, age, region, sym, None)
    if (z_mel - held).abs().max().item() > 1e-6:
        raise SystemExit("FAILED melanoma veto")
    print("check_ok init_residual 0 grad_alive veto_holds", flush=True)


def image_logits(model, pipe, x):
    """Center-crop path. `x` is the uint8 cache."""
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(pipe(x)).float()


def logits_from_unit(model, pipe, x01):
    """`x01` is an already augmented 224 image in [0, 1]. Do not divide by 255 again."""
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        return model(pipe.normalize(x01)).float()


@torch.no_grad()
def fused_numpy(model, pipe, gate, x, visit, bs=64):
    gate.eval()
    out = []
    for i in range(0, len(x), bs):
        logits = image_logits(model, pipe, x[i:i + bs])
        age, region, sym, extra = visit.take(slice(i, i + bs))
        out.append(gate(logits, age, region, sym, extra).float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def image_numpy(model, pipe, x, bs=64):
    out = []
    for i in range(0, len(x), bs):
        out.append(image_logits(model, pipe, x[i:i + bs]).cpu())
    return torch.cat(out).numpy()


def recalls(y, pred):
    return {PAD6[c]: float((pred[y == c] == c).mean()) if np.any(y == c) else None for c in range(len(PAD6))}


def lesion_scores(logits, y, keys):
    df = pd.DataFrame({"k": keys, "y": y})
    for i in range(len(PAD6)):
        df[f"z{i}"] = logits[:, i]
    if int(df.groupby("k").y.nunique().max()) != 1:
        raise SystemExit("FAILED a lesion has two labels")
    g = df.groupby("k", sort=False)
    z = g[[f"z{i}" for i in range(len(PAD6))]].mean().to_numpy()
    yy = g.y.first().to_numpy()
    pred = z.argmax(1)
    return float(balanced_accuracy_score(yy, pred)), recalls(yy, pred), int(len(yy))


def scores(logits, y, keys):
    pred = logits.argmax(1)
    lesion_bacc, lesion_recall, n_lesion = lesion_scores(logits, y, keys)
    return {
        "bacc": float(balanced_accuracy_score(y, pred)),
        "recall": recalls(y, pred),
        "lesion_bacc": lesion_bacc,
        "lesion_recall": lesion_recall,
        "n_lesion": n_lesion,
    }


def pack(sc):
    rec = " ".join(f"{k}={v:.3f}" for k, v in sc["recall"].items())
    return f"bacc={sc['bacc']:.4f} lesion={sc['lesion_bacc']:.4f} {rec}"


def fit_gate(name, gate, image, pipe, train_pipe, xtr, ytr, xva, yva, vtr, vva, epochs, patience, warmup, bs, lr, wd, teacher):
    counts = torch.bincount(ytr, minlength=len(PAD6)).float()
    class_w = counts.sum() / (len(PAD6) * counts.clamp_min(1))
    crit = nn.CrossEntropyLoss(weight=class_w, label_smoothing=0.1)
    opt = torch.optim.AdamW(param_groups(gate, wd), lr=lr, betas=(0.9, 0.999))
    steps = max(1, len(xtr) // bs)
    total, warm = epochs * steps, warmup * steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    image.eval()
    for p in image.parameters():
        p.requires_grad_(False)
    if teacher is not None:
        teacher[0].eval()
        teacher[2].eval()
    init = fused_numpy(image, pipe, gate, xva, vva)
    image_sc = scores(image_numpy(image, pipe, xva), yva.cpu().numpy(), vva.keys)
    init_sc = scores(init, yva.cpu().numpy(), vva.keys)
    if abs(init_sc["bacc"] - image_sc["bacc"]) > 1e-12:
        raise SystemExit(f"FAILED init gate changed val bacc {image_sc['bacc']} -> {init_sc['bacc']}")
    best = init_sc["bacc"]
    best_ep, best_state = -1, {k: v.detach().cpu().clone() for k, v in gate.state_dict().items()}
    hist = [{"epoch": -1, "val_bacc": best}]
    print(f"[{name}] init val {pack(init_sc)}", flush=True)
    t0 = time.time()
    for ep in range(epochs):
        gate.train()
        perm = torch.randperm(len(xtr), device=xtr.device)
        tl = 0.0
        for i in range(steps):
            b = perm[i * bs:(i + 1) * bs]
            x_aug = train_pipe.augment(xtr[b])
            logits_i = logits_from_unit(image, pipe, x_aug)
            age, region, sym, extra = vtr.take(b)
            z = gate(logits_i, age, region, sym, extra)
            loss = crit(z, ytr[b])
            if teacher is not None:
                t_image, t_pipe, t_gate = teacher
                with torch.no_grad():
                    t_logits = logits_from_unit(t_image, t_pipe, x_aug)
                    zt = t_gate(t_logits, age, region, sym, extra)
                kd = F.kl_div(F.log_softmax(z / 2.0, 1), F.log_softmax(zt / 2.0, 1),
                              log_target=True, reduction="batchmean") * 4.0
                loss = 0.5 * loss + 0.5 * kd
            if not math.isfinite(loss.item()):
                print(f"FAILED non-finite loss at epoch {ep}", flush=True)
                raise SystemExit(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(gate.parameters(), 5.0)
            opt.step()
            sched.step()
            tl += loss.item()
        sc = scores(fused_numpy(image, pipe, gate, xva, vva), yva.cpu().numpy(), vva.keys)
        hist.append({"epoch": ep, "train_loss": tl / steps, "val_bacc": sc["bacc"]})
        print(f"[{name}] ep{ep:02d} loss={tl / steps:.4f} val {pack(sc)}", flush=True)
        if sc["bacc"] > best:
            best, best_ep = sc["bacc"], ep
            best_state = {k: v.detach().cpu().clone() for k, v in gate.state_dict().items()}
        elif ep - best_ep >= patience:
            break
    gate.load_state_dict(best_state)
    return best_state, {"best_val_bacc": best, "best_epoch": best_ep, "epochs_run": len(hist) - 1,
                        "train_time_s": time.time() - t0, "image_val_bacc": image_sc["bacc"], "history": hist}


def int8_numpy(onnx_path, uint8_nhwc, mean, std):
    import onnxruntime as ort

    o = (uint8_nhwc.shape[1] - IMG_SIZE) // 2
    x = uint8_nhwc[:, o:o + IMG_SIZE, o:o + IMG_SIZE].astype(np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    parts = [sess.run(None, {"input": x[i:i + 32]})[0] for i in range(0, len(x), 32)]
    return np.concatenate(parts)


def add_residual_numpy(gate, image_logits_np, visit):
    gate.eval()
    device = next(gate.parameters()).device
    logits = torch.tensor(image_logits_np, dtype=torch.float32, device=device)
    age, region, sym, extra = visit.take(slice(0, len(visit.age)))
    with torch.no_grad():
        return gate(logits, age, region, sym, extra).cpu().numpy()


def dir_of(arm, seed, role):
    return OUT / arm / f"{role}_s{seed}"


def load_image(key, seed, device):
    if key == "convnext_t":
        path = IMAGE_ROOT / f"teacher_convnext_t_s{seed}" / "best.pt"
    else:
        path = IMAGE_ROOT / f"student_{key}_s{seed}" / "best_train.pt"
    if not path.exists():
        raise SystemExit(f"FAILED missing checkpoint {path}")
    model = build(key, num_classes=6, pretrained=False).to(device)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def agree(a, b):
    return float((a.argmax(1) == b.argmax(1)).mean())


def run_role(arm, seed, role, image, pipe, train_pipe, xtr, ytr, xva, yva, vtr, vva, epochs, patience, bs, teacher_pack):
    folder = dir_of(arm, seed, role)
    if (folder / "meta.json").exists():
        print(f"skip finished {folder}", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    n_extra = 0 if vtr.extra is None else int(vtr.extra.shape[1])
    gate = VisitGate(n_extra).to(image_logits_device(image))
    state, meta = fit_gate(
        f"{arm} {role} s={seed}", gate, image, pipe, train_pipe, xtr, ytr, xva, yva, vtr, vva,
        epochs, patience, 3, bs, 1e-3, 0.05, teacher_pack)
    torch.save(state, folder / "visit.pt")
    gate.load_state_dict(state)
    return gate, meta


def image_logits_device(model):
    return next(model.parameters()).device


def evaluate_teacher(arm, seed, model, pipe, gate, meta, xte, yte, vte):
    y = yte.cpu().numpy()
    img = image_numpy(model, pipe, xte)
    fus = fused_numpy(model, pipe, gate, xte, vte)
    image_sc, fused_sc = scores(img, y, vte.keys), scores(fus, y, vte.keys)
    print(f"[{arm} teacher s={seed}] image {pack(image_sc)}", flush=True)
    print(f"[{arm} teacher s={seed}] fused {pack(fused_sc)}", flush=True)
    saved = np.load(IMAGE_ROOT / f"teacher_convnext_t_s{seed}" / "logits_pad.npz")["pad_test"]
    rate = agree(img, saved)
    print(f"[{arm} teacher s={seed}] agree_saved={rate:.4f}", flush=True)
    if rate < 0.98:
        raise SystemExit(f"FAILED teacher logits disagree with the finished run ({rate:.4f})")
    meta.update({"role": "teacher", "arm": arm, "seed": seed, "image": image_sc, "fused": fused_sc, "agree_saved": rate})
    (dir_of(arm, seed, "teacher") / "meta.json").write_text(json.dumps(meta, indent=1))
    np.savez_compressed(dir_of(arm, seed, "teacher") / "logits_test.npz", image=img, fused=fus, y=y)
    return gate


def evaluate_student(arm, seed, model, pipe, gate, meta, xte, yte, vte):
    y = yte.cpu().numpy()
    img = image_numpy(model, pipe, xte)
    fus = fused_numpy(model, pipe, gate, xte, vte)
    image_sc, fused_sc = scores(img, y, vte.keys), scores(fus, y, vte.keys)
    print(f"[{arm} student s={seed}] image {pack(image_sc)}", flush=True)
    print(f"[{arm} student s={seed}] fused {pack(fused_sc)}", flush=True)
    saved = np.load(IMAGE_ROOT / f"student_mobilenetv4_s_s{seed}" / "logits_pad.npz")["pad_test"]
    rate = agree(img, saved)
    print(f"[{arm} student s={seed}] agree_saved={rate:.4f}", flush=True)
    if rate < 0.98:
        raise SystemExit(f"FAILED student logits disagree with the finished run ({rate:.4f})")
    onnx_path = IMAGE_ROOT / f"student_mobilenetv4_s_s{seed}" / "student.int8.onnx"
    if not onnx_path.exists():
        raise SystemExit(f"FAILED missing {onnx_path}")
    q = int8_numpy(onnx_path, np.load(DATA / "cache" / "pad_test.npy"), model.norm_mean, model.norm_std)
    q_fus = add_residual_numpy(gate, q, vte)
    q_sc, qf_sc = scores(q, y, vte.keys), scores(q_fus, y, vte.keys)
    print(f"[{arm} student s={seed}] int8 {pack(q_sc)}", flush=True)
    print(f"[{arm} student s={seed}] int8_fused {pack(qf_sc)}", flush=True)
    meta.update({"role": "student", "arm": arm, "seed": seed, "image": image_sc, "fused": fused_sc,
                 "int8": q_sc, "int8_fused": qf_sc, "agree_saved": rate, "int8_path": str(onnx_path)})
    (dir_of(arm, seed, "student") / "meta.json").write_text(json.dumps(meta, indent=1))
    np.savez_compressed(dir_of(arm, seed, "student") / "logits_test.npz", image=img, fused=fus, int8=q, int8_fused=q_fus, y=y)


def run_seed(arm, seed, epochs, patience, bs):
    dev = "cuda"
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    teacher_done = (dir_of(arm, seed, "teacher") / "meta.json").exists()
    student_done = (dir_of(arm, seed, "student") / "meta.json").exists()
    if teacher_done and student_done:
        print(f"skip seed {seed} {arm}", flush=True)
        return
    xtr, ytr = load_pad("pad_train", dev)
    xva, yva = load_pad("pad_val", dev)
    xte, yte = load_pad("pad_test", dev)
    vtr, vva, vte = (load_visit(s, arm, dev) for s in ("pad_train", "pad_val", "pad_test"))
    if len(vtr.age) != len(xtr) or len(vva.age) != len(xva) or len(vte.age) != len(xte):
        raise SystemExit("FAILED visit and image counts differ")
    print(f"seed {seed} arm {arm} train {len(xtr)} val {len(xva)} test {len(xte)}", flush=True)

    teacher = load_image("convnext_t", seed, dev)
    pipe_t = Pipeline(teacher.norm_mean, teacher.norm_std, False).to(dev)
    train_t = Pipeline(teacher.norm_mean, teacher.norm_std, True).to(dev)
    if teacher_done:
        gate_t = VisitGate(0 if arm == "clean" else 2).to(dev)
        gate_t.load_state_dict(torch.load(dir_of(arm, seed, "teacher") / "visit.pt", map_location="cpu", weights_only=True))
        print(f"teacher visit loaded {arm} s={seed}", flush=True)
    else:
        gate_t, meta_t = run_role(arm, seed, "teacher", teacher, pipe_t, train_t, xtr, ytr, xva, yva, vtr, vva,
                                  epochs, patience, bs, None)
        evaluate_teacher(arm, seed, teacher, pipe_t, gate_t, meta_t, xte, yte, vte)
    gate_t.eval()
    for p in gate_t.parameters():
        p.requires_grad_(False)

    if student_done:
        print(f"student visit already finished {arm} s={seed}", flush=True)
        return
    student = load_image("mobilenetv4_s", seed, dev)
    pipe_s = Pipeline(student.norm_mean, student.norm_std, False).to(dev)
    train_s = Pipeline(student.norm_mean, student.norm_std, True).to(dev)
    # Distillation uses the student's crop and each tower's own normalization.
    # The frozen teacher gate was trained with the teacher normalization, so its
    # pipe has to be the one that matches those weights.
    gate_s, meta_s = run_role(
        arm, seed, "student", student, pipe_s, train_s, xtr, ytr, xva, yva, vtr, vva,
        epochs, patience, bs, (teacher, pipe_t, gate_t))
    evaluate_student(arm, seed, student, pipe_s, gate_s, meta_s, xte, yte, vte)
    del teacher, student, gate_t, gate_s
    torch.cuda.empty_cache()
    print(f"SEED_DONE {arm} {seed}", flush=True)


def _mean_sd(vals):
    a = np.asarray(vals, np.float64)
    sd = float(a.std(ddof=1)) if len(a) > 1 else float("nan")
    return float(a.mean()), sd


def reproduction_check(key, seed):
    dev = "cuda"
    xte, yte = load_pad("pad_test", dev)
    model = load_image(key, seed, dev)
    pipe = Pipeline(model.norm_mean, model.norm_std, False).to(dev)
    got = image_numpy(model, pipe, xte)
    if key == "convnext_t":
        saved = np.load(IMAGE_ROOT / f"teacher_convnext_t_s{seed}" / "logits_pad.npz")["pad_test"]
    else:
        saved = np.load(IMAGE_ROOT / f"student_{key}_s{seed}" / "logits_pad.npz")["pad_test"]
    rate = agree(got, saved)
    bacc = float(balanced_accuracy_score(yte.cpu().numpy(), got.argmax(1)))
    print(f"reproduce {key} s={seed} agree={rate:.4f} bacc={bacc:.4f} norm={tuple(round(v, 4) for v in model.norm_mean)}", flush=True)
    if rate < 0.98:
        raise SystemExit(f"FAILED {key} logits disagree with the finished run ({rate:.4f})")
    return rate


def summarize(arm, seeds):
    rows = []
    for seed in seeds:
        for role in ("teacher", "student"):
            path = dir_of(arm, seed, role) / "meta.json"
            if path.exists():
                rows.append(json.loads(path.read_text()))
    if not rows:
        return
    print(f"SUMMARY {arm} n={len(rows)}", flush=True)
    for role in ("teacher", "student"):
        part = [r for r in rows if r["role"] == role]
        if not part:
            continue
        for key in ("image", "fused", "int8", "int8_fused"):
            if key not in part[0]:
                continue
            mean, sd = _mean_sd([r[key]["bacc"] for r in part])
            lmean, lsd = _mean_sd([r[key]["lesion_bacc"] for r in part])
            rec = {c: _mean_sd([r[key]["recall"][c] for r in part])[0] for c in PAD6}
            rec_s = " ".join(f"{k}={v:.3f}" for k, v in rec.items())
            print(f"SUMMARY {arm} {role} {key} bacc={mean:.4f}±{sd:.4f} lesion={lmean:.4f}±{lsd:.4f} {rec_s}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--arms", nargs="+", default=["clean", "leak"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    if set(a.arms) - {"clean", "leak"}:
        raise SystemExit(f"FAILED unknown arm {a.arms}")
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        dead_grad_check()
        for line in unk_audit():
            print(line, flush=True)
        if a.check_only:
            for arm in ("clean", "leak"):
                for split in ("pad_train", "pad_val", "pad_test"):
                    v = load_visit(split, arm, "cpu")
                    extra = None if v.extra is None else tuple(v.extra.shape)
                    print(f"visit_ok {arm} {split} n={len(v.age)} extra={extra} lesions={len(set(v.keys))}", flush=True)
            reproduction_check("convnext_t", a.seeds[0])
            reproduction_check("mobilenetv4_s", a.seeds[0])
            print("CHECK_ONLY", flush=True)
            return
        for arm in a.arms:
            for seed in a.seeds:
                run_seed(arm, seed, a.epochs, a.patience, a.bs)
            summarize(arm, a.seeds)
    except BaseException:
        import traceback
        traceback.print_exc()
        print("FAILED", flush=True)
        raise
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
