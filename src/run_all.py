"""Experiment queue.

1. Equal-budget LR grid {3e-5, 1e-4, 3e-4, 1e-3} with seed 0.
2. Boundary rule (same for every model): while the best validation LR lies on the
   edge of the explored grid, extend one half-decade step in that direction
   (at most two extensions).
3. Seeds 1-4 at the chosen LR, then the imbalance-handling ablation.

Two runs share the GPU (at most one large model); a worker never blocks on a
large job while a small one is runnable. Latency is benchmarked separately on an
idle GPU. Resumable: finished runs (logits.npz present) are skipped by train.py.
"""
import json
import subprocess
import sys
import threading
import time

from common import ROOT, RUNS
from models import REGISTRY

GRID = [3e-5, 1e-4, 3e-4, 1e-3]
LADDER = [3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
MAX_EXTENSIONS = 2
SEEDS = [0, 1, 2, 3, 4]
PHASE = "main"
HEAVY = {"swinv2_l", "swinv2_b", "vmamba_b", "convnext_b"}
EXCLUSIVE = {"swinv2_l"}   # needs most of the 46 GB; runs alone
WORKERS = int(__import__("os").environ.get("QUEUE_WORKERS", 2))  # 1 = strictly sequential
PY = sys.executable
LOG = ROOT / "runs" / "queue.log"
_lock = threading.Lock()
_heavy_busy = [False]
_exclusive_busy = [False]
_running = [0]


def log(msg):
    with _lock, open(LOG, "a") as f:
        f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg}\n")


def run(job):
    model, lr, seed, extra = job
    name = _name(job)
    t = time.time()
    log(f"START {name}")
    cmd = [PY, "train.py", "--model", model, "--lr", str(lr), "--seed", str(seed), "--phase", PHASE, *extra]
    with open(RUNS / PHASE / f"{name}.log", "w") as f:
        r = subprocess.run(cmd, cwd=ROOT / "src", stdout=f, stderr=subprocess.STDOUT)
    log(f"END {name} rc={r.returncode} {(time.time() - t) / 60:.1f}min")


def _runnable(job):
    if _running[0] and (job[0] in EXCLUSIVE or _exclusive_busy[0]):
        return False
    return job[0] not in HEAVY or not _heavy_busy[0]


def run_all(jobs, retry=True):
    pending = list(jobs)

    def worker():
        while True:
            with _lock:
                if not pending:
                    return
                job = next((j for j in pending if _runnable(j)), None)
                if job:
                    pending.remove(job)
                    _running[0] += 1
                    _heavy_busy[0] |= job[0] in HEAVY
                    _exclusive_busy[0] |= job[0] in EXCLUSIVE
            if job is None:
                time.sleep(5)
                continue
            try:
                run(job)
            finally:
                with _lock:
                    _running[0] -= 1
                    if job[0] in HEAVY:
                        _heavy_busy[0] = False
                    if job[0] in EXCLUSIVE:
                        _exclusive_busy[0] = False

    threads = [threading.Thread(target=worker) for _ in range(WORKERS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if retry:  # e.g. a transient CUDA OOM; train.py skips runs that completed
        failed = [j for j in jobs if not (RUNS / PHASE / _name(j) / "logits.npz").exists()]
        if failed:
            log(f"RETRY {[_name(j) for j in failed]}")
            run_all(failed, retry=False)


def _name(job):
    model, lr, seed, extra = job
    return f"{model}_lr{lr:g}_s{seed}{''.join('_' + e for e in extra[1::2])}"


def val_scores(model):
    out = {}
    for lr in LADDER:
        meta = RUNS / PHASE / f"{model}_lr{lr:g}_s0" / "meta.json"
        if meta.exists():
            out[lr] = json.loads(meta.read_text())["best_val_bacc"]
    return out


def boundary_extensions(models):
    """Next LR to try for each model whose optimum sits on the explored edge."""
    jobs = []
    for m in models:
        s = val_scores(m)
        tried = sorted(s)
        best = max(s, key=s.get)
        n_ext = len([lr for lr in tried if lr not in GRID])
        if n_ext >= MAX_EXTENSIONS:
            continue
        i = LADDER.index(best)
        if best == tried[0] and i > 0:
            jobs.append((m, LADDER[i - 1], 0, ()))
        elif best == tried[-1] and i < len(LADDER) - 1:
            jobs.append((m, LADDER[i + 1], 0, ()))
    return jobs


def main():
    models = sys.argv[1:] or list(REGISTRY)
    (RUNS / PHASE).mkdir(parents=True, exist_ok=True)
    run_all([(m, lr, 0, ()) for m in models for lr in GRID])
    for _ in range(MAX_EXTENSIONS):
        ext = boundary_extensions(models)
        if not ext:
            break
        log(f"EXTEND {[(j[0], j[1]) for j in ext]}")
        run_all(ext)
    chosen = {m: max(val_scores(m), key=val_scores(m).get) for m in models}
    path = RUNS / PHASE / "chosen_lr.json"
    merged = (json.loads(path.read_text()) if path.exists() else {}) | chosen  # keep earlier models' choices
    path.write_text(json.dumps(merged, indent=1))
    log(f"CHOSEN {chosen}")
    run_all([(m, chosen[m], s, ()) for s in SEEDS[1:] for m in models])
    ablation = [m for m in ("convnext_t", "swinv2_t", "vmamba_t") if m in models]
    run_all([(m, chosen[m], 0, ("--imbalance", "sampler")) for m in ablation])
    log("ALL DONE")


if __name__ == "__main__":
    main()
