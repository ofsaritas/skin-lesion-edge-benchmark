"""PAD six-class teacher then a re-parameterized FasterNet student.

Teacher: ConvNeXt-T, ImageNet weights, fine-tuned on the frozen patient split.
Labels are the dataset's own six diagnoses. ACK and SCC stay apart.
The HAM seven-class head is not used.

Student: FasterNet-T0 with zero-init branches beside each partial 3x3.
It learns the hard label and the teacher's soft scores. After training the
branches fold into the 3x3 and the phone file is a stock FasterNet, then INT8.

Run from src/:  python -u pad6_train.py --seeds 0
"""
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score

from common import DATA, IMG_SIZE, RUNS
from fasternet_rep import build_student, fold_into_stock
from models import build
from train import Pipeline, param_groups

PAD6 = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
OUT = RUNS / "pad6"


def load_pad(split, device):
    idx = pd.read_csv(DATA / "index" / f"{split}.csv")
    unknown = set(idx.diagnostic) - set(PAD6)
    if unknown:
        raise SystemExit(f"{split} has labels outside PAD6: {unknown}")
    arr = np.load(DATA / "cache" / f"{split}.npy")
    x = torch.from_numpy(arr).to(device).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor(idx.diagnostic.map({n: i for i, n in enumerate(PAD6)}).to_numpy().copy(), dtype=torch.long, device=device)
    return x, y


@torch.no_grad()
def predict(model, pipe, x, bs=64):
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(pipe(x[i:i + bs])).float())
    return torch.cat(out).detach().cpu().numpy()


def fit(name, model, train_pipe, eval_pipe, xtr, ytr, xva, yva, epochs, patience, warmup, bs, lr, wd, smoothing, teacher, kd_alpha, kd_T, seed):
    counts = torch.bincount(ytr, minlength=len(PAD6)).float()
    class_w = counts.sum() / (len(PAD6) * counts.clamp_min(1))
    crit = nn.CrossEntropyLoss(weight=class_w, label_smoothing=smoothing)
    opt = torch.optim.AdamW(param_groups(model, wd), lr=lr, betas=(0.9, 0.999))
    steps = max(1, len(xtr) // bs)
    total, warm = epochs * steps, warmup * steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    best, best_ep, best_state, hist = -1.0, -1, None, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=xtr.device)
        tl = 0.0
        for i in range(steps):
            b = perm[i * bs:(i + 1) * bs]
            x_aug = train_pipe.augment(xtr[b])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits_s = model(train_pipe.normalize(x_aug)).float()
                loss = crit(logits_s, ytr[b])
                if teacher is not None:
                    with torch.no_grad():
                        logits_t = teacher(train_pipe.normalize(x_aug)).float()
                    kd = F.kl_div(F.log_softmax(logits_s / kd_T, 1), F.log_softmax(logits_t / kd_T, 1),
                                  log_target=True, reduction="batchmean") * kd_T ** 2
                    loss = kd_alpha * loss + (1 - kd_alpha) * kd
            if not math.isfinite(loss.item()):
                print(f"FAILED non-finite loss at epoch {ep}", flush=True)
                raise SystemExit(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tl += loss.item()
        bacc = balanced_accuracy_score(yva.cpu().numpy(), predict(model, eval_pipe, xva).argmax(1))
        hist.append({"epoch": ep, "train_loss": tl / steps, "val_bacc": float(bacc)})
        print(f"[{name} s={seed}] ep{ep:02d} loss={tl / steps:.4f} val_bacc={bacc:.4f}", flush=True)
        if bacc > best:
            best, best_ep = float(bacc), ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif ep - best_ep >= patience:
            break
    model.load_state_dict(best_state)
    return best_state, {"best_val_bacc": best, "best_epoch": best_ep, "epochs_run": len(hist),
                        "train_time_s": time.time() - t0, "class_weights": class_w.tolist(), "history": hist}


def export_int8(stock, calib_uint8, test_uint8, test_y, out_dir):
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    import onnxruntime as ort

    mean = np.array(stock.norm_mean, np.float32)
    std = np.array(stock.norm_std, np.float32)

    def prep(arr):
        o = (arr.shape[1] - IMG_SIZE) // 2
        x = arr[:, o:o + IMG_SIZE, o:o + IMG_SIZE].astype(np.float32) / 255.0
        x = (x - mean) / std
        return np.ascontiguousarray(x.transpose(0, 3, 1, 2))

    fp32 = out_dir / "student.onnx"
    torch.onnx.export(stock.cpu().eval(), torch.randn(1, 3, IMG_SIZE, IMG_SIZE), str(fp32), opset_version=17,
                      input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, do_constant_folding=True)
    pre = out_dir / "student.pre.onnx"
    int8 = out_dir / "student.int8.onnx"
    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
    calib = prep(calib_uint8)

    class Reader(CalibrationDataReader):
        def __init__(self, x):
            self.it = iter([{"input": x[i:i + 1]} for i in range(len(x))])

        def get_next(self):
            return next(self.it, None)

    quantize_static(str(pre), str(int8), Reader(calib), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.Percentile, extra_options={"CalibPercentile": 99.99})
    pre.unlink()
    sess = ort.InferenceSession(str(int8), providers=["CPUExecutionProvider"])
    xt = prep(test_uint8)
    logits = np.concatenate([sess.run(None, {"input": xt[i:i + 32]})[0] for i in range(0, len(xt), 32)])
    bacc = float(balanced_accuracy_score(test_y, logits.argmax(1)))
    return {"int8_path": str(int8), "int8_MB": int8.stat().st_size / 2 ** 20, "int8_pad_test_bacc": bacc,
            "fp32_onnx_MB": fp32.stat().st_size / 2 ** 20}


def run_seed(seed, epochs, patience, bs):
    dev = "cuda"
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    xtr, ytr = load_pad("pad_train", dev)
    xva, yva = load_pad("pad_val", dev)
    xte, yte = load_pad("pad_test", dev)
    print(f"seed {seed} train {len(xtr)} val {len(xva)} test {len(xte)} classes {PAD6}", flush=True)

    teacher_dir = OUT / f"teacher_convnext_t_s{seed}"
    teacher_dir.mkdir(parents=True, exist_ok=True)
    teacher = build("convnext_t", num_classes=6, pretrained=not (teacher_dir / "best.pt").exists()).to(dev)
    pipe_t = Pipeline(teacher.norm_mean, teacher.norm_std, True).to(dev)
    eval_t = Pipeline(teacher.norm_mean, teacher.norm_std, False).to(dev)
    if (teacher_dir / "best.pt").exists():
        teacher.load_state_dict(torch.load(teacher_dir / "best.pt", map_location="cpu"))
        print(f"teacher checkpoint loaded {teacher_dir.name}", flush=True)
        t_meta = json.loads((teacher_dir / "meta.json").read_text())
    else:
        state, t_meta = fit(f"teacher convnext_t", teacher, pipe_t, eval_t, xtr, ytr, xva, yva,
                            epochs, patience, 3, bs, 3e-4, 0.05, 0.1, None, 0.5, 2.0, seed)
        torch.save(state, teacher_dir / "best.pt")
        t_meta["model"] = "convnext_t"
        t_meta["labels"] = PAD6
        t_meta["lr"] = 3e-4
        (teacher_dir / "meta.json").write_text(json.dumps(t_meta, indent=1))
    teacher.eval()
    t_test = predict(teacher, eval_t, xte)
    t_bacc = float(balanced_accuracy_score(yte.cpu().numpy(), t_test.argmax(1)))
    print(f"[teacher convnext_t s={seed}] pad_test_bacc={t_bacc:.4f}", flush=True)
    np.savez_compressed(teacher_dir / "logits_pad.npz", pad_test=t_test, pad_test_y=yte.cpu().numpy())

    student_dir = OUT / f"student_fasternet_rep_s{seed}"
    student_dir.mkdir(parents=True, exist_ok=True)
    if (student_dir / "meta.json").exists():
        print(f"student already finished {student_dir.name}", flush=True)
        return
    student = build_student(pretrained=not (student_dir / "best_train.pt").exists()).to(dev)
    pipe_s = Pipeline(student.norm_mean, student.norm_std, True).to(dev)
    eval_s = Pipeline(student.norm_mean, student.norm_std, False).to(dev)
    if (student_dir / "best_train.pt").exists():
        state = torch.load(student_dir / "best_train.pt", map_location="cpu")
        student.load_state_dict(state)
        s_meta = {"resumed": True}
        print(f"student checkpoint loaded {student_dir.name}", flush=True)
    else:
        state, s_meta = fit("student fasternet_rep", student, pipe_s, eval_s, xtr, ytr, xva, yva,
                            epochs, patience, 3, bs, 1e-3, 0.05, 0.1, teacher, 0.5, 2.0, seed)
        torch.save(state, student_dir / "best_train.pt")
        student.load_state_dict(state)
    # Equality of the fold is checked on CPU. GPU conv kernels are not bit-identical.
    cpu = build_student(pretrained=False).cpu().eval()
    cpu.load_state_dict(state)
    probe = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        before = cpu(probe).clone()
        stock = fold_into_stock(cpu)
        after = cpu(probe)
    err = (before - after).abs().max().item()
    if err > 1e-4:
        print(f"FAILED fold mismatch {err}", flush=True)
        raise SystemExit(1)
    torch.save(stock.state_dict(), student_dir / "folded.pt")
    s_test = predict(stock.to(dev), eval_s, xte)
    s_bacc = float(balanced_accuracy_score(yte.cpu().numpy(), s_test.argmax(1)))
    print(f"[student folded s={seed}] pad_test_bacc={s_bacc:.4f} fold_err={err:.3e}", flush=True)
    g = np.random.default_rng(seed)
    calib = np.load(DATA / "cache" / "pad_train.npy")[g.choice(len(xtr), size=min(256, len(xtr)), replace=False)]
    q = export_int8(stock, calib, np.load(DATA / "cache" / "pad_test.npy"), yte.cpu().numpy(), student_dir)
    s_meta.update({"model": "fasternet_t0_rep", "labels": PAD6, "lr": 1e-3, "teacher": "convnext_t",
                   "kd_alpha": 0.5, "kd_T": 2.0, "pad_test_bacc_folded": s_bacc,
                   "teacher_pad_test_bacc": t_bacc, "fold_max_abs": err, **q})
    (student_dir / "meta.json").write_text(json.dumps(s_meta, indent=1))
    np.savez_compressed(student_dir / "logits_pad.npz", pad_test=s_test, pad_test_y=yte.cpu().numpy())
    print(f"SEED_DONE {seed} teacher {t_bacc:.4f} student {s_bacc:.4f} int8 {q['int8_pad_test_bacc']:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        for seed in a.seeds:
            run_seed(seed, a.epochs, a.patience, a.bs)
    except Exception:
        import traceback
        traceback.print_exc()
        print("FAILED", flush=True)
        raise
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
