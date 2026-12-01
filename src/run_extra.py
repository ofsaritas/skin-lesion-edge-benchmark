"""SafeCascade experiments fixed in pre-registration Amendment 2.

  kd     : MobileNetV3-L and EfficientNet-B0 distilled from the seed-matched SwinV2-L, 5 seeds
  pad_ft : smartphone adaptation from HAM-trained seeds 0-2 on {10,25,50,100}% PAD-train (+1:1 HAM replay)
"""
import json
import subprocess
import sys
import threading
import time

from common import ROOT, RUNS

PY = sys.executable
LOG = ROOT / "runs" / "queue_extra.log"
CHOSEN = json.loads((RUNS / "main" / "chosen_lr.json").read_text())
_lock = threading.Lock()


def log(msg):
    with _lock, open(LOG, "a") as f:
        f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")


def jobs():
    out = []
    for seed in range(5):
        for m in ("mobilenetv3_l", "efficientnet_b0"):
            out.append(("kd", f"{m}_lr{CHOSEN[m]:g}_s{seed}_kd",
                        ["--model", m, "--lr", str(CHOSEN[m]), "--seed", str(seed), "--teacher", "swinv2_l", "--tag", "kd"]))
    for seed in range(3):
        for m in ("mobilenetv3_l", "convnext_t", "vmamba_t", "swinv2_t"):
            init = RUNS / "main" / f"{m}_lr{CHOSEN[m]:g}_s{seed}" / "best.pt"
            lr = CHOSEN[m] / 3
            for frac in (0.1, 0.25, 0.5, 1.0):
                tag = f"pad{int(frac * 100)}"
                out.append(("pad_ft", f"{m}_lr{lr:g}_s{seed}_{tag}",
                            ["--model", m, "--lr", str(lr), "--seed", str(seed), "--init", str(init), "--pad_frac", str(frac),
                             "--epochs", "20", "--warmup", "1", "--save_ckpt", "0", "--tag", tag]))
    return out


def worker(queue):
    while True:
        with _lock:
            if not queue:
                return
            phase, name, args = queue.pop(0)
        if (RUNS / phase / name / "logits.npz").exists():
            continue
        t = time.time()
        log(f"START {phase}/{name}")
        (RUNS / phase).mkdir(parents=True, exist_ok=True)
        with open(RUNS / phase / f"{name}.log", "w") as f:
            r = subprocess.run([PY, "train.py", "--phase", phase, *args], cwd=ROOT / "src", stdout=f, stderr=subprocess.STDOUT)
        log(f"END {phase}/{name} rc={r.returncode} {(time.time() - t) / 60:.1f}min")


def main():
    for attempt in range(2):  # second pass retries transient failures
        q = jobs()
        threads = [threading.Thread(target=worker, args=(q,)) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    log("ALL DONE")


if __name__ == "__main__":
    main()
