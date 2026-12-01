"""Distill plain phone CNNs from the finished ConvNeXt-T PAD6 teachers.

No new branches and no fold. The phone file is the trained network, then INT8.
MobileNetV4-Conv-S is the requested student. MobileNetV3-L is the same-split
check of the claim that V3 is the stronger student. Teachers are not retrained.
FasterNet runs in runs/pad6/student_fasternet_rep_s* are left untouched.

Run from src/:  python -u pad6_phone.py --models mobilenetv4_s mobilenetv3_l --seeds 0 1 2 3 4
"""
import argparse
import json

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

from common import DATA
from models import build
from pad6_train import OUT, PAD6, export_int8, fit, load_pad, predict
from train import Pipeline

# Learning rates already chosen on HAM and stored in results/chosen_lr.json.
LRS = {"mobilenetv4_s": 3e-4, "mobilenetv3_l": 3e-3}


def run_student(key, seed, epochs, patience, bs):
    dev = "cuda"
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    xtr, ytr = load_pad("pad_train", dev)
    xva, yva = load_pad("pad_val", dev)
    xte, yte = load_pad("pad_test", dev)
    y_np = yte.cpu().numpy()

    teacher_dir = OUT / f"teacher_convnext_t_s{seed}"
    teacher_pt = teacher_dir / "best.pt"
    if not teacher_pt.exists():
        print(f"FAILED missing teacher {teacher_pt}", flush=True)
        raise SystemExit(1)
    teacher = build("convnext_t", num_classes=6, pretrained=False).to(dev)
    teacher.load_state_dict(torch.load(teacher_pt, map_location="cpu", weights_only=True))
    teacher.eval()
    eval_t = Pipeline(teacher.norm_mean, teacher.norm_std, False).to(dev)
    t_test = predict(teacher, eval_t, xte)
    t_bacc = float(balanced_accuracy_score(y_np, t_test.argmax(1)))
    print(f"[{key} s={seed}] teacher_pad_test_bacc={t_bacc:.4f} n_train={len(xtr)}", flush=True)

    student_dir = OUT / f"student_{key}_s{seed}"
    student_dir.mkdir(parents=True, exist_ok=True)
    if (student_dir / "meta.json").exists():
        print(f"student already finished {student_dir.name}", flush=True)
        return
    lr = LRS[key]
    student = build(key, num_classes=6, pretrained=not (student_dir / "best_train.pt").exists()).to(dev)
    pipe_s = Pipeline(student.norm_mean, student.norm_std, True).to(dev)
    eval_s = Pipeline(student.norm_mean, student.norm_std, False).to(dev)
    if (student_dir / "best_train.pt").exists():
        state = torch.load(student_dir / "best_train.pt", map_location="cpu", weights_only=True)
        student.load_state_dict(state)
        s_meta = {"resumed": True}
        print(f"student checkpoint loaded {student_dir.name}", flush=True)
    else:
        state, s_meta = fit(f"student {key}", student, pipe_s, eval_s, xtr, ytr, xva, yva,
                            epochs, patience, 3, bs, lr, 0.05, 0.1, teacher, 0.5, 2.0, seed)
        torch.save(state, student_dir / "best_train.pt")
        student.load_state_dict(state)
    s_test = predict(student, eval_s, xte)
    s_bacc = float(balanced_accuracy_score(y_np, s_test.argmax(1)))
    print(f"[student {key} s={seed}] pad_test_bacc={s_bacc:.4f}", flush=True)
    g = np.random.default_rng(seed)
    calib_all = np.load(DATA / "cache" / "pad_train.npy")
    calib = calib_all[g.choice(len(calib_all), size=min(256, len(calib_all)), replace=False)]
    q = export_int8(student, calib, np.load(DATA / "cache" / "pad_test.npy"), y_np, student_dir)
    s_meta.update({"model": key, "labels": PAD6, "lr": lr, "teacher": "convnext_t",
                   "kd_alpha": 0.5, "kd_T": 2.0, "pad_test_bacc": s_bacc,
                   "teacher_pad_test_bacc": t_bacc, **q})
    (student_dir / "meta.json").write_text(json.dumps(s_meta, indent=1))
    np.savez_compressed(student_dir / "logits_pad.npz", pad_test=s_test, pad_test_y=y_np)
    print(f"SEED_DONE {key} {seed} teacher {t_bacc:.4f} student {s_bacc:.4f} int8 {q['int8_pad_test_bacc']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["mobilenetv4_s", "mobilenetv3_l"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()
    unknown = [m for m in a.models if m not in LRS]
    if unknown:
        print(f"FAILED unknown model {unknown}", flush=True)
        raise SystemExit(1)
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        for key in a.models:
            for seed in a.seeds:
                run_student(key, seed, a.epochs, a.patience, a.bs)
            print(f"MODEL_DONE {key}", flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        print("FAILED", flush=True)
        raise
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
