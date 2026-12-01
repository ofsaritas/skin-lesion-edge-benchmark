"""DermGate-Lite ablations of pre-registration Amendment 3, run strictly one after another.

The backbone is the new edge baseline with the best seed-0 validation balanced accuracy.
"""
import json
import subprocess
import sys
import time

from common import ROOT, RUNS

PY = sys.executable
PHASE = "dermgate"
NEW_EDGE = ["repvit_m0_9", "mobileone_s1", "mobilenetv4_s", "starnet_s2", "fasternet_t0"]
LOG = RUNS / "queue_dg.log"
EXTRA = []          # extra train_dg.py args for every job (Amendment 4: --lr_new)
LR_NEW_GRID = [3e-4, 1e-3, 3e-3]


def pick_backbone():
    best, key = -1, None
    chosen = json.loads((RUNS / "main" / "chosen_lr.json").read_text())
    for m in NEW_EDGE:
        meta = RUNS / "main" / f"{m}_lr{chosen[m]:g}_s0" / "meta.json"
        v = json.loads(meta.read_text())["best_val_bacc"]
        if v > best:
            best, key = v, m
    (RUNS / PHASE).mkdir(parents=True, exist_ok=True)
    (RUNS / PHASE / "backbone.json").write_text(json.dumps({"backbone": key, "val_bacc": best}))
    return key


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")


def run(args, name):
    if (RUNS / PHASE / name / "logits.npz").exists():
        return True
    t = time.time()
    log(f"START {PHASE}/{name}")
    (RUNS / PHASE).mkdir(parents=True, exist_ok=True)
    with open(RUNS / PHASE / f"{name}.log", "w") as f:
        r = subprocess.run([PY, "train_dg.py", "--phase", PHASE, *args, *EXTRA], cwd=ROOT / "src", stdout=f, stderr=subprocess.STDOUT)
    log(f"END {name} rc={r.returncode} {(time.time() - t) / 60:.1f}min")
    return r.returncode == 0


def ck(variant, stage, seed, prefixes=""):
    p = str(RUNS / PHASE / f"{variant}_{stage}_s{seed}" / "best.pt")
    return p + (f"@{prefixes}" if prefixes else "")


def jobs(bb):
    out = []
    meta_mods = "tok,meta_mlp,meta_head"
    for s in range(5):
        base = ["--backbone", bb, "--seed", str(s)]
        out += [
            (base + ["--stage", "image", "--variant", "v1"], f"v1_image_s{s}"),                                   # +DGX
            (base + ["--stage", "image", "--variant", "v2", "--causal", "1", "--directions", "1"], f"v2_image_s{s}"),  # causal 1-dir
            (base + ["--stage", "image", "--variant", "v3", "--ssm", "1"], f"v3_image_s{s}"),                     # +SSM branch
            (base + ["--stage", "image", "--variant", "v4", "--kd", "1"], f"v4_image_s{s}"),                      # +KD
            (base + ["--stage", "image", "--variant", "v5", "--kd", "1", "--warmup_fixed", "100"], f"v5_image_s{s}"),
            (base + ["--stage", "meta", "--variant", "v5"], f"v5_meta_s{s}"),
            (base + ["--stage", "fusion", "--variant", "v5", "--init", ck("v5", "image", s), ck("v5", "meta", s, meta_mods)], f"v5_fusion_s{s}"),
            (base + ["--stage", "fusion", "--variant", "v7", "--init", ck("v4", "image", s), ck("v5", "meta", s, meta_mods)], f"v7_fusion_s{s}"),
            (base + ["--stage", "concat", "--variant", "v8", "--init", ck("v5", "image", s), ck("v5", "meta", s, meta_mods)], f"v8_concat_s{s}"),
            (base + ["--stage", "joint", "--variant", "v6", "--kd", "1", "--warmup_fixed", "100"], f"v6_joint_s{s}"),
        ]
    for s in range(3):  # smartphone stage
        base = ["--backbone", bb, "--seed", str(s)]
        out += [
            (base + ["--stage", "adapter", "--variant", "v5a1", "--alpha_jnd", "1", "--init", ck("v5", "fusion", s)], f"v5a1_adapter_s{s}"),
            (base + ["--stage", "adapter", "--variant", "v5a8", "--alpha_jnd", "8", "--init", ck("v5", "fusion", s)], f"v5a8_adapter_s{s}"),
            (base + ["--stage", "ft_fusion", "--variant", "v5ft", "--init", ck("v5", "fusion", s)], f"v5ft_ft_fusion_s{s}"),
        ]
    return out


def select_lr_new(bb):
    """Amendment 4: lr_new chosen on validation only, with V1 (image + DGX) seed 0."""
    scores = {}
    for lr_new in LR_NEW_GRID:
        name = f"sel{lr_new:g}_image_s0"
        run(["--backbone", bb, "--seed", "0", "--stage", "image", "--variant", f"sel{lr_new:g}", "--lr_new", str(lr_new)], name)
        meta = RUNS / PHASE / name / "meta.json"
        if meta.exists():
            scores[lr_new] = json.loads(meta.read_text())["best_val_bacc"]
    best = max(scores, key=scores.get)
    (RUNS / PHASE / "lr_new.json").write_text(json.dumps({"chosen": best, "val_bacc": scores}, indent=1))
    log(f"LR_NEW {scores} -> {best}")
    return best


def main():
    global PHASE, EXTRA
    if "--phase" in sys.argv:
        PHASE = sys.argv[sys.argv.index("--phase") + 1]
    bb = pick_backbone()
    log(f"BACKBONE {bb}")
    if "--select_lr_new" in sys.argv:
        EXTRA = ["--lr_new", str(select_lr_new(bb))]
    for attempt in range(2):  # second pass retries transient failures
        failed = [name for args, name in jobs(bb) if not run(args, name)]
        if not failed:
            break
        log(f"FAILED attempt{attempt}: {failed}")
    log("ALL DONE")


if __name__ == "__main__":
    main()
