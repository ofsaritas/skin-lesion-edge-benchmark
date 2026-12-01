"""Staged / joint training of DermGate-Lite (pre-registration Amendment 3).

Stages: image (optional fixed-batch warm-up S0 and KD), meta, fusion|concat (encoders
frozen), joint (everything at once), adapter (JND input adapter on PAD, all frozen),
ft_fusion (fusion layer only on PAD + 1:1 HAM replay). Every run saves logits on all
evaluation sets, the best-validation checkpoint and a meta.json.
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

from common import CLASSES, DATA, RUNS
from dermgate import DermGate, JNDAdapter
from meta import cat, load_meta, subset
from models import REGISTRY, build
from train import Pipeline, load_set, param_groups

EVAL_SETS = ["ham_val", "ham_test", "isic_val", "isic_test", "pad", "pad_val", "pad_test"]
CHOSEN = lambda: json.loads((RUNS / "main" / "chosen_lr.json").read_text())


def bacc(y, logits):
    return balanced_accuracy_score(y.cpu().numpy(), logits.argmax(1))


@torch.no_grad()
def predict(model, pipe, x, meta, mode, adapter=None, bs=256):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = pipe.augment(x[i:i + bs])
        if adapter is not None:
            xb = adapter(xb)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(pipe.normalize(xb), subset(meta, slice(i, i + bs)), mode).float())
    return torch.cat(out).cpu().numpy()


def make_model(a):
    lrs_backbone = json.loads((RUNS / "main" / "chosen_lr.json").read_text())
    m = DermGate(REGISTRY[a.backbone].timm_name, causal=a.causal, directions=a.directions, use_ssm=a.ssm)
    return m, lrs_backbone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=list(REGISTRY))
    ap.add_argument("--stage", required=True, choices=["image", "meta", "fusion", "concat", "joint", "adapter", "ft_fusion"])
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--warmup_fixed", type=int, default=0, help="S0: steps on one fixed batch, new modules only")
    ap.add_argument("--kd", type=int, default=0)
    ap.add_argument("--causal", type=int, default=0)
    ap.add_argument("--directions", type=int, default=4)
    ap.add_argument("--ssm", type=int, default=0)
    ap.add_argument("--init", nargs="*", default=[], help="checkpoints loaded in order (strict=False)")
    ap.add_argument("--alpha_jnd", type=float, default=1.0)
    ap.add_argument("--phase", default="dermgate")
    ap.add_argument("--lr_new", type=float, help="Amendment 4: LR of newly initialised modules (default: same as backbone)")
    a = ap.parse_args()

    out = RUNS / a.phase / f"{a.variant}_{a.stage}_s{a.seed}"
    if (out / "logits.npz").exists():
        print("done already:", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"

    model, chosen = make_model(a)
    for spec in a.init:  # "path" or "path@prefix1,prefix2" to load only those sub-modules
        path, _, prefixes = spec.partition("@")
        sd = torch.load(path, map_location="cpu")
        if prefixes:
            sd = {k: v for k, v in sd.items() if k.split(".")[0] in prefixes.split(",")}
        res = model.load_state_dict(sd, strict=False)
        print("loaded", spec, "tensors", len(sd), "unexpected", len(res.unexpected_keys))
    model = model.to(dev)
    pipe_tr = Pipeline(model.norm_mean, model.norm_std, True).to(dev)
    pipe_ev = Pipeline(model.norm_mean, model.norm_std, False).to(dev)

    on_pad = a.stage in ("adapter", "ft_fusion")
    mode = {"image": "image", "meta": "meta", "fusion": "fusion", "concat": "concat", "joint": "fusion",
            "adapter": "fusion", "ft_fusion": "fusion"}[a.stage]
    lr = a.lr or (chosen[a.backbone] if a.stage in ("image", "joint") else 1e-3)
    epochs = a.epochs or {"image": 50, "joint": 50, "meta": 30}.get(a.stage, 20)

    xtr, ytr = load_set("ham_train", dev)
    mtr = load_meta("ham_train", dev)
    val_set = "pad_val" if on_pad else "ham_val"
    xva, yva = load_set(val_set, dev)
    mva = load_meta(val_set, dev)
    counts = torch.bincount(ytr, minlength=len(CLASSES)).float()
    n_pad = 0
    if on_pad:
        xp, yp = load_set("pad_train", dev)
        mp = load_meta("pad_train", dev)
        n_pad = len(xp)
        if a.stage == "adapter":   # adapter sees smartphone images only
            xtr, ytr, mtr = xp, yp, mp
            counts = torch.bincount(yp, minlength=len(CLASSES)).float()
        else:                      # fusion layer: PAD + 1:1 HAM replay
            counts = torch.bincount(yp, minlength=len(CLASSES)).float() + counts * n_pad / len(xtr)
            xtr, ytr, mtr = torch.cat([xp, xtr]), torch.cat([yp, ytr]), cat(mp, mtr)
    class_w = counts.sum() / (len(CLASSES) * counts.clamp_min(1))
    crit = nn.CrossEntropyLoss(weight=class_w.to(dev), label_smoothing=0.1)

    adapter = JNDAdapter(alpha=a.alpha_jnd).to(dev) if a.stage == "adapter" else None
    if adapter is not None:
        model.trainable("fusion")
        for p in model.parameters():
            p.requires_grad = False
        params = list(adapter.parameters())
    else:
        params = model.trainable({"ft_fusion": "fusion"}.get(a.stage, a.stage))

    teacher = None
    if a.kd and a.stage in ("image", "joint"):
        teacher = build("swinv2_l", pretrained=False)
        teacher.load_state_dict(torch.load(RUNS / "main" / f"swinv2_l_lr{chosen['swinv2_l']:g}_s{a.seed}" / "best.pt", map_location="cpu"))
        teacher = teacher.to(dev).eval()
        t_pipe = Pipeline(teacher.norm_mean, teacher.norm_std, False).to(dev)

    def loss_fn(xb_aug, mb, yb):
        if adapter is not None:
            xb_aug = adapter(xb_aug)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(pipe_tr.normalize(xb_aug), mb, mode).float()
            loss = crit(logits, yb)
            if teacher is not None:
                with torch.no_grad():
                    lt = teacher(t_pipe.normalize(xb_aug)).float()
                kd = F.kl_div(F.log_softmax(logits / 2.0, 1), F.log_softmax(lt / 2.0, 1), log_target=True, reduction="batchmean") * 4.0
                loss = 0.5 * loss + 0.5 * kd
        return loss

    # S0: memorise one fixed batch with the backbone frozen, new modules only
    warm_log = []
    if a.warmup_fixed and a.stage in ("image", "joint"):
        fixed = torch.randperm(len(xtr), device=dev)[: a.bs]
        wparams = model.trainable("warmup")
        wopt = torch.optim.AdamW(wparams, lr=1e-3, weight_decay=0.0)
        model.train()
        xf = pipe_ev.augment(xtr[fixed])   # fixed, un-augmented view so the batch can be memorised
        for step in range(a.warmup_fixed):
            l = loss_fn(xf, subset(mtr, fixed), ytr[fixed])
            wopt.zero_grad(set_to_none=True)
            l.backward()
            wopt.step()
            if step % 20 == 0 or step == a.warmup_fixed - 1:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    acc = (model(pipe_ev.normalize(xf), subset(mtr, fixed), mode).argmax(1) == ytr[fixed]).float().mean().item()
                warm_log.append({"step": step, "loss": l.item(), "fixed_batch_acc": acc})
        params = model.trainable({"ft_fusion": "fusion"}.get(a.stage, a.stage))

    if adapter is not None or a.stage == "meta":
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    elif a.lr_new and a.stage in ("image", "joint"):  # backbone at its own LR, new modules at lr_new
        groups = {}
        for n, p in model.named_parameters():
            if p.requires_grad:
                is_bb = n.startswith("backbone.")
                no_decay = p.ndim <= 1 or n.endswith(".bias")
                groups.setdefault((is_bb, no_decay), []).append(p)
        opt = torch.optim.AdamW([{"params": ps, "lr": lr if bb_ else a.lr_new, "weight_decay": 0.0 if nd else 0.05}
                                 for (bb_, nd), ps in groups.items()], lr=lr)
    else:  # param_groups skips frozen parameters
        opt = torch.optim.AdamW([g for g in param_groups(model, 0.05) if g["params"]], lr=lr)
    n_epoch_items = 2 * n_pad if a.stage == "ft_fusion" else len(xtr)
    bs = 256 if a.stage == "meta" else a.bs
    steps = max(1, n_epoch_items // bs)
    total, warm = epochs * steps, max(1, steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    def epoch_idx():
        if a.stage == "ft_fusion":
            ham = n_pad + torch.randperm(len(xtr) - n_pad, device=dev)[:n_pad]
            idx = torch.cat([torch.arange(n_pad, device=dev), ham])
            return idx[torch.randperm(len(idx), device=dev)]
        return torch.randperm(len(xtr), device=dev)

    best, best_ep, best_state, hist = -1.0, -1, None, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        if a.stage in ("fusion", "concat", "adapter", "ft_fusion"):
            for frozen in (model.backbone, model.proj, model.img_blocks, model.tok, model.meta_mlp):
                frozen.eval()  # frozen encoders: fixed BN statistics, no dropout
            if adapter is not None:
                model.eval()
        perm = epoch_idx()
        tl = 0.0
        for i in range(steps):
            b = perm[i * bs:(i + 1) * bs]
            if a.stage == "meta":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = crit(model(None, subset(mtr, b), "meta").float(), ytr[b])
            else:
                loss = loss_fn(pipe_tr.augment(xtr[b]), subset(mtr, b), ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 5.0)
            opt.step()
            sched.step()
            tl += loss.item()
        if a.stage == "meta":
            with torch.no_grad():
                pv = model(None, mva, "meta").float().cpu().numpy()
        else:
            pv = predict(model, pipe_ev, xva, mva, mode, adapter)
        score = bacc(yva, pv)
        hist.append({"epoch": ep, "train_loss": tl / steps, "val_bacc": score})
        print(f"[{a.variant}/{a.stage} s={a.seed}] ep{ep:02d} loss={tl / steps:.4f} val_bacc={score:.4f}", flush=True)
        if score > best:
            best, best_ep = score, ep
            src = adapter if adapter is not None else model
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in src.state_dict().items()}
        elif ep - best_ep >= a.patience:
            break

    (adapter if adapter is not None else model).load_state_dict(best_state)
    del xtr, ytr
    logits = {}
    for s in EVAL_SETS:
        if not (DATA / "cache" / f"{s}.npy").exists():
            continue
        x, _ = load_set(s, dev)
        ms = load_meta(s, dev)
        if a.stage == "meta":
            with torch.no_grad():
                logits[s] = model(None, ms, "meta").float().cpu().numpy()
        else:
            logits[s] = predict(model, pipe_ev, x, ms, mode, adapter)
            if adapter is not None:  # dermoscopic inputs bypass the adapter in deployment
                logits[s + "__noadapter"] = predict(model, pipe_ev, x, ms, mode, None)
        del x
    np.savez_compressed(out / "logits.npz", **logits)
    torch.save(best_state, out / "best.pt")
    meta = vars(a) | {"lr_used": lr, "epochs_used": epochs, "best_val_bacc": best, "best_epoch": best_ep,
                      "epochs_run": len(hist), "train_time_s": time.time() - t0, "warmup": warm_log, "history": hist}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"DONE {out.name} best_val_bacc={best:.4f} at ep{best_ep}")


if __name__ == "__main__":
    main()
