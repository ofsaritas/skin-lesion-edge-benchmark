"""Quantitative and qualitative explainability with one method for every family.

Grad-CAM++ on the last feature stage of each seed-0 model, target = true class.
For Vim (only the class token reaches the head) and MambaOut (last-stage
residual stream gives all-zero maps) the input norm of the final block is used.
Localization against the HAM10000 lesion masks (Tschandl et al.): energy inside
the mask and pointing game; faithfulness: deletion / insertion AUC on a fixed,
class-stratified subset. Score-CAM is added for the qualitative figure cases.
"""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from kornia.filters import gaussian_blur2d
from pytorch_grad_cam import GradCAMPlusPlus, ScoreCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from analyze import chosen_lrs, labels
from common import CLASSES, DATA, IMG_SIZE, RESULTS, RUNS
from models import REGISTRY, build
from train import Pipeline

TARGET = {
    "mobilenetv3_l": "blocks.6", "efficientnet_b0": "bn2", "mobilevit_s": "final_conv", "vim_ti": "layers.23.norm",
    "convnext_t": "stages.3", "swinv2_t": "layers.3", "vmamba_t": "layers.3", "mambaout_t": "stages.3.blocks.2.norm",
    "convnext_b": "stages.3", "swinv2_b": "layers.3", "vmamba_b": "layers.3", "swinv2_l": "layers.3",
}
NHWC = {"swinv2_t", "swinv2_b", "swinv2_l", "mambaout_t"}
N_FAITH, STEPS = 300, 20


def reshape_for(key, model):
    if key in NHWC:
        return lambda t: t.permute(0, 3, 1, 2)
    if key == "vim_ti":
        p = model.token_position
        return lambda t: torch.cat([t[:, :p], t[:, p + 1:]], 1).reshape(len(t), 14, 14, -1).permute(0, 3, 1, 2)
    return None


def figure_cases(y, seed=0):
    """Fixed, label-only selection (not outcome-based): 2 MEL, 1 each of BCC, AKIEC, BKL, NV."""
    rng = np.random.default_rng(seed)
    pick = []
    for c, n in (("MEL", 2), ("BCC", 1), ("AKIEC", 1), ("BKL", 1), ("NV", 1)):
        pick += sorted(rng.choice(np.where(y == CLASSES.index(c))[0], n, replace=False).tolist())
    return pick


@torch.no_grad()
def faithfulness(model, x, cam, target, blur):
    """Deletion / insertion AUC of the target-class probability."""
    order = torch.argsort(cam.flatten(1), dim=1, descending=True)
    n = order.shape[1]
    dele, ins = [], []
    for k in np.linspace(0, 1, STEPS + 1):
        m = torch.zeros_like(cam.flatten(1))
        m.scatter_(1, order[:, :int(k * n)], 1.0)
        m = m.view(-1, 1, IMG_SIZE, IMG_SIZE)
        for out, xx in ((dele, x * (1 - m) + blur * m), (ins, blur * (1 - m) + x * m)):
            out.append(F.softmax(model(xx), 1).gather(1, target[:, None])[:, 0].cpu().numpy())
    return np.trapezoid(np.stack(dele, 1), dx=1 / STEPS, axis=1), np.trapezoid(np.stack(ins, 1), dx=1 / STEPS, axis=1)


def main():
    dev = "cuda"
    y = labels("ham_test")
    imgs = torch.from_numpy(np.load(DATA / "cache" / "ham_test.npy")).permute(0, 3, 1, 2).contiguous()
    o = (imgs.shape[-1] - IMG_SIZE) // 2
    masks = torch.from_numpy(np.load(DATA / "cache" / "ham_test_mask.npy")[:, o:o + IMG_SIZE, o:o + IMG_SIZE]).float()
    rng = np.random.default_rng(0)
    faith_idx = np.sort(np.concatenate([rng.choice(np.where(y == c)[0], min(N_FAITH // len(CLASSES), (y == c).sum()), replace=False)
                                        for c in range(len(CLASSES))]))
    cases = figure_cases(y)
    lrs = chosen_lrs()
    rows, fig = [], {"cases": cases, "images": imgs[cases].permute(0, 2, 3, 1)[:, o:o + IMG_SIZE, o:o + IMG_SIZE].numpy(),
                     "masks": masks[cases].numpy()}
    for key in TARGET:
        if key not in lrs:
            continue
        d = RUNS / "main" / f"{key}_lr{lrs[key]:g}_s0"
        model = build(key, pretrained=False)
        model.load_state_dict(torch.load(d / "best.pt", map_location="cpu"))
        model = model.to(dev).eval()
        pipe = Pipeline(model.norm_mean, model.norm_std, False).to(dev)
        layer = model.get_submodule(TARGET[key])
        cam_fn = GradCAMPlusPlus(model, [layer], reshape_transform=reshape_for(key, model))
        cams, preds = [], []
        for i in range(0, len(y), 32):
            x = pipe(imgs[i:i + 32].to(dev))
            tg = [ClassifierOutputTarget(int(c)) for c in y[i:i + 32]]
            cams.append(torch.from_numpy(cam_fn(x, targets=tg)))
            with torch.no_grad():
                preds.append(model(x).argmax(1).cpu())
        cams, preds = torch.cat(cams), torch.cat(preds).numpy()
        energy = ((cams * masks).flatten(1).sum(1) / cams.flatten(1).sum(1).clamp_min(1e-8)).numpy()
        peak = cams.flatten(1).argmax(1)
        pointing = masks.flatten(1).gather(1, peak[:, None])[:, 0].numpy()
        dele = np.full(len(y), np.nan)
        ins = np.full(len(y), np.nan)
        for i in range(0, len(faith_idx), 25):
            idx = faith_idx[i:i + 25]
            x = pipe(imgs[idx].to(dev))
            blur = gaussian_blur2d(x, (31, 31), (10.0, 10.0))
            dl, il = faithfulness(model, x, cams[idx].to(dev), torch.as_tensor(y[idx], device=dev), blur)
            dele[idx], ins[idx] = dl, il
        for i in range(len(y)):
            rows.append({"model": key, "image_idx": i, "dx": CLASSES[y[i]], "correct": bool(preds[i] == y[i]),
                         "energy_in_mask": energy[i], "pointing_hit": pointing[i], "mask_area": masks[i].mean().item(),
                         "deletion_auc": dele[i], "insertion_auc": ins[i]})
        x = pipe(imgs[cases].to(dev))
        tg = [ClassifierOutputTarget(int(c)) for c in y[cases]]
        score = ScoreCAM(model, [layer], reshape_transform=reshape_for(key, model))
        score.batch_size = 64
        fig[f"gradcampp_{key}"] = cams[cases].numpy()
        fig[f"scorecam_{key}"] = score(x, targets=tg)
        fig[f"pred_{key}"] = preds[cases]
        print(f"xai {key}: energy={energy.mean():.3f} pointing={pointing.mean():.3f} "
              f"del={np.nanmean(dele):.3f} ins={np.nanmean(ins):.3f}", flush=True)
        del model, cam_fn, score
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "xai_per_image.csv", index=False)
    s = df.groupby("model")[["energy_in_mask", "pointing_hit", "mask_area", "deletion_auc", "insertion_auc"]].mean()
    s.insert(0, "label", [REGISTRY[k].label for k in s.index])
    s.to_csv(RESULTS / "xai_summary.csv")
    np.savez_compressed(RESULTS / "xai_figure_cases.npz", **{k: np.asarray(v) for k, v in fig.items()})
    print(s.to_string(float_format="%.3f"))


if __name__ == "__main__":
    main()
