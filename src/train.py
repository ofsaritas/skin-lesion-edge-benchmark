"""Fine-tunes one registry model on the HAM10000 lesion-level split.

Images live on the GPU as uint8 and are augmented there with kornia, so every
model sees an identical, fast input pipeline. After training, the best-val
checkpoint predicts every cached evaluation set and the logits are saved; all
metrics, statistics, calibration and the cascade are computed from those files.
"""
import argparse
import json
import math
import time
from pathlib import Path

import kornia.augmentation as K
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

from common import CACHE_SIZE, CLASSES, DATA, IMG_SIZE, RUNS, SPLIT_SEED
from models import REGISTRY, build

EVAL_SETS = ["ham_val", "ham_test", "isic_val", "isic_test", "pad", "pad_val", "pad_test", "derm7pt_clinic", "derm7pt_derm", "ddi"]


def load_set(name, device):
    arr = np.load(DATA / "cache" / f"{name}.npy")
    idx = pd.read_csv(DATA / "index" / f"{name}.csv")
    x = torch.from_numpy(arr).to(device).permute(0, 3, 1, 2).contiguous()  # uint8 NCHW
    y = torch.as_tensor(idx.dx.fillna(-1).values, dtype=torch.long, device=device)
    return x, y


class Pipeline(nn.Module):
    def __init__(self, mean, std, train):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        if train:
            self.aug = nn.Sequential(
                K.RandomResizedCrop((IMG_SIZE, IMG_SIZE), scale=(0.6, 1.0)),
                K.RandomHorizontalFlip(),
                K.RandomVerticalFlip(),
                K.RandomRotation(180.0, p=0.5),
                K.ColorJitter(0.1, 0.1, 0.1, 0.02, p=0.8),
            )
        else:
            self.aug = K.CenterCrop((IMG_SIZE, IMG_SIZE))

    @torch.no_grad()
    def augment(self, x_uint8):
        return self.aug(x_uint8.float() / 255.0)

    def normalize(self, x):  # no no_grad: gradients must reach an input adapter placed before it
        return (x - self.mean) / self.std

    @torch.no_grad()
    def forward(self, x_uint8):
        return self.normalize(self.augment(x_uint8))


@torch.no_grad()
def predict(model, pipe, x, bs=256):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(pipe(x[i:i + bs])).float())
    return torch.cat(out).cpu().numpy()


def param_groups(model, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or n.endswith(".bias") or "pos" in n or "token" in n else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(REGISTRY))
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phase", default="final")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--imbalance", choices=["weighted_ce", "sampler", "none"], default="weighted_ce")
    ap.add_argument("--save_ckpt", type=int, default=1)
    ap.add_argument("--teacher", choices=list(REGISTRY), help="cloud model distilled into this one (seed-matched)")
    ap.add_argument("--kd_alpha", type=float, default=0.5)
    ap.add_argument("--kd_T", type=float, default=2.0)
    ap.add_argument("--init", help="checkpoint to start from (smartphone adaptation)")
    ap.add_argument("--pad_frac", type=float, default=0.0, help=">0: fine-tune on this fraction of PAD-train + equal HAM replay")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    suffix = ("" if a.imbalance == "weighted_ce" else f"_{a.imbalance}") + (f"_{a.tag}" if a.tag else "")
    out = RUNS / a.phase / f"{a.model}_lr{a.lr:g}_s{a.seed}{suffix}"
    if (out / "logits.npz").exists():
        print("done already:", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"

    model = build(a.model, pretrained=a.init is None).to(dev)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu"))
    train_pipe = Pipeline(model.norm_mean, model.norm_std, True).to(dev)
    eval_pipe = Pipeline(model.norm_mean, model.norm_std, False).to(dev)
    xtr, ytr = load_set("ham_train", dev)
    xva, yva = load_set("pad_val" if a.pad_frac else "ham_val", dev)

    counts = torch.bincount(ytr, minlength=len(CLASSES)).float()
    n_pad = 0
    if a.pad_frac:  # nested, class-stratified PAD-train subset fixed across seeds; HAM-train replayed 1:1
        xp, yp = load_set("pad_train", dev)
        g = np.random.default_rng(SPLIT_SEED)
        keep = np.concatenate([np.where(yp.cpu().numpy() == c)[0][g.permutation((yp == c).sum().item())][
                               :int(np.ceil(a.pad_frac * (yp == c).sum().item()))] for c in range(len(CLASSES))])
        xp, yp = xp[torch.as_tensor(keep, device=dev)], yp[torch.as_tensor(keep, device=dev)]
        n_pad = len(xp)
        counts = torch.bincount(yp, minlength=len(CLASSES)).float() + counts * n_pad / len(xtr)
        xtr, ytr = torch.cat([xp, xtr]), torch.cat([yp, ytr])
    class_w = (counts.sum() / (len(CLASSES) * counts.clamp_min(1))) if a.imbalance == "weighted_ce" else torch.ones_like(counts)
    crit = nn.CrossEntropyLoss(weight=class_w.to(dev), label_smoothing=a.smoothing)
    sample_p = (1.0 / counts)[ytr] if a.imbalance == "sampler" else None

    teacher = None
    if a.teacher:
        lr_t = json.loads((RUNS / "main" / "chosen_lr.json").read_text())[a.teacher]
        teacher = build(a.teacher, pretrained=False)
        teacher.load_state_dict(torch.load(RUNS / "main" / f"{a.teacher}_lr{lr_t:g}_s{a.seed}" / "best.pt", map_location="cpu"))
        teacher = teacher.to(dev).eval()
        t_norm = Pipeline(teacher.norm_mean, teacher.norm_std, False).to(dev)

    def epoch_indices():
        if n_pad:
            ham = n_pad + torch.randperm(len(xtr) - n_pad, device=dev)[:n_pad]
            idx = torch.cat([torch.arange(n_pad, device=dev), ham])
            return idx[torch.randperm(len(idx), device=dev)]
        if sample_p is not None:
            return torch.multinomial(sample_p, len(xtr), replacement=True)
        return torch.randperm(len(xtr), device=dev)

    opt = torch.optim.AdamW(param_groups(model, a.wd), lr=a.lr, betas=(0.9, 0.999))
    steps_per_epoch = max(1, (2 * n_pad if n_pad else len(xtr)) // a.bs)
    total, warm = a.epochs * steps_per_epoch, a.warmup * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm))))

    best, best_ep, best_state, hist = -1.0, -1, None, []
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        perm = epoch_indices()
        tl = 0.0
        for i in range(steps_per_epoch):
            b = perm[i * a.bs:(i + 1) * a.bs]
            x_aug = train_pipe.augment(xtr[b])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits_s = model(train_pipe.normalize(x_aug)).float()
                loss = crit(logits_s, ytr[b])
                if teacher is not None:
                    with torch.no_grad():
                        logits_t = teacher(t_norm.normalize(x_aug)).float()
                    kd = F.kl_div(F.log_softmax(logits_s / a.kd_T, 1), F.log_softmax(logits_t / a.kd_T, 1),
                                  log_target=True, reduction="batchmean") * a.kd_T ** 2
                    loss = a.kd_alpha * loss + (1 - a.kd_alpha) * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tl += loss.item()
        pv = predict(model, eval_pipe, xva)
        bacc = balanced_accuracy_score(yva.cpu().numpy(), pv.argmax(1))
        hist.append({"epoch": ep, "train_loss": tl / steps_per_epoch, "val_bacc": bacc, "time": time.time() - t0})
        print(f"[{a.model} lr={a.lr:g} s={a.seed}] ep{ep:02d} loss={tl / steps_per_epoch:.4f} val_bacc={bacc:.4f}", flush=True)
        if not math.isfinite(tl):
            break
        if bacc > best:
            best, best_ep = bacc, ep
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        elif ep - best_ep >= a.patience:
            break
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    del xtr, ytr
    logits = {}
    for s in EVAL_SETS:
        if (DATA / "cache" / f"{s}.npy").exists():
            x, _ = load_set(s, dev)
            logits[s] = predict(model, eval_pipe, x)
            del x
    np.savez_compressed(out / "logits.npz", **logits)
    if a.save_ckpt:
        torch.save(best_state, out / "best.pt")
    meta = vars(a) | {"best_val_bacc": best, "best_epoch": best_ep, "epochs_run": len(hist),
                      "train_time_s": train_time, "class_weights": class_w.tolist(), "history": hist}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"DONE {out.name} best_val_bacc={best:.4f} at ep{best_ep} ({train_time / 60:.1f} min)")


if __name__ == "__main__":
    main()
