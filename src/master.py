"""Master pipeline: every remaining experiment and analysis, strictly one step at a time.

Resumable: completed steps are recorded in runs/master_state.json. A failing step is
logged and the pipeline continues; the final summary lists failures.
Launch detached (not bound to any session time limit):
  Start-Process python -ArgumentList master.py -WorkingDirectory src -WindowStyle Hidden
"""
import json
import os
import shutil
import subprocess
import sys
import time

from common import RESULTS, ROOT, RUNS

PY = sys.executable
STATE = RUNS / "master_state.json"
LOGDIR = RUNS / "master_logs"
NEW_EDGE = ["repvit_m0_9", "mobileone_s1", "mobilenetv4_s", "starnet_s2", "fasternet_t0"]
ENV = os.environ | {"QUEUE_WORKERS": "1", "TMP": str(RUNS / "tmp"), "TEMP": str(RUNS / "tmp"), "PYTHONUNBUFFERED": "1"}


def stale_exports():
    """Exports whose status was recorded wrongly earlier (timeout counted as export failure, disk full, Vim batch bug)."""
    for k in ("vim_ti", "swinv2_t", "vmamba_t", "vmamba_b", "swinv2_l"):
        for f in (RUNS / "onnx").glob(f"{k}_s0*"):
            f.unlink()


def wait_idle(max_hours=24, need=3):
    """Latency is only meaningful on an idle machine: wait until the GPU and CPU are quiet
    (other users' jobs may be running). Records whether the wait timed out."""
    import psutil
    ok, t0 = 0, time.time()
    while time.time() - t0 < max_hours * 3600:
        q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.split(",")
        util, mem = float(q[0]), float(q[1])
        cpu = psutil.cpu_percent(interval=5)
        ok = ok + 1 if (util < 5 and mem < 2000 and cpu < 15) else 0
        if ok >= need:
            (RUNS / "idle_check.json").write_text(json.dumps({"idle": True, "waited_min": round((time.time() - t0) / 60, 1)}))
            return
        time.sleep(55)
    (RUNS / "idle_check.json").write_text(json.dumps({"idle": False, "waited_min": max_hours * 60}))


def link_dermgate_edge(phase="dermgate", key="dermgate_v5"):
    """Expose DermGate V5 logits to the generic analysis/cascade code as a model key."""
    for s in range(5):
        src = RUNS / phase / f"v5_fusion_s{s}" / "logits.npz"
        dst = RUNS / "edge_extra" / f"{key}_s{s}"
        if src.exists():
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst / "logits.npz")


STEPS = [
    ("baselines", [PY, "run_all.py", *NEW_EDGE]),
    ("dermgate", [PY, "dg_queue.py"]),
    ("link_dermgate", link_dermgate_edge),
    ("analyze_1", [PY, "analyze.py"]),
    ("stale_exports", stale_exports),
    ("export", [PY, "export.py", "--stage", "export"]),
    ("int8eval", [PY, "export.py", "--stage", "int8eval"]),
    ("wait_idle", wait_idle),
    ("benchmark_all", [PY, "benchmark.py"]),             # all models re-measured on the idle machine
    ("ort_latency_all", [PY, "export.py", "--stage", "latency"]),
    ("bench_dermgate", [PY, "bench_dg.py"]),
    ("analyze_2", [PY, "analyze.py"]),
    ("analyze_dermgate", [PY, "analyze_dg.py"]),
    ("cascade", [PY, "cascade.py"]),
    ("cost", [PY, "cost_model.py"]),
    ("robustness", [PY, "robustness.py"]),
    ("xai", [PY, "xai.py"]),
    ("pad_adapt_main", [PY, "pad_adapt.py"]),
    ("figures", [PY, "figures.py"]),
    # ---- Amendment 4: corrected DermGate run (new modules get their own LR, chosen on validation) ----
    ("dermgate2", [PY, "dg_queue.py", "--phase", "dermgate2", "--select_lr_new"]),
    ("link_dermgate2", lambda: link_dermgate_edge("dermgate2", "dermgate2_v5")),
    ("analyze_dermgate2", [PY, "analyze_dg.py", "--phase", "dermgate2"]),
    ("wait_idle_2", wait_idle),
    ("bench_dermgate2", [PY, "bench_dg.py", "--run", str(RUNS / "dermgate2" / "v5_fusion_s0"), "--out", "dermgate2_efficiency.csv"]),
    ("analyze_3", [PY, "analyze.py"]),
    ("cascade_2", [PY, "cascade.py"]),
    ("cost_2", [PY, "cost_model.py"]),
    ("figures_2", [PY, "figures.py"]),
]


def another_master_running():
    """Single-instance guard: the scheduled task fires every 15 min, so exit if a master is already active."""
    import psutil
    me = os.getpid()
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if p.info["pid"] != me and "python" in cmd.lower() and cmd.rstrip().endswith("master.py"):
            return p.info["pid"]
    return None


def main():
    other = another_master_running()
    if other:
        print(f"{time.strftime('%m-%d %H:%M:%S')} master already running (pid {other}); exiting", flush=True)
        return
    (RUNS / "master.pid").write_text(str(os.getpid()))
    print(f"{time.strftime('%m-%d %H:%M:%S')} master started (pid {os.getpid()})", flush=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    (RUNS / "tmp").mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    for name, step in STEPS:
        if state.get(name, {}).get("status") == "ok":
            continue
        waited = 0  # disk F: is shared with other projects: wait (up to 24 h) instead of crashing when it is full
        while shutil.disk_usage(RUNS).free < 3 * 2**30 and waited < 24 * 60:
            state[name] = {"status": f"waiting for disk space (<3 GB free), {waited} min"}
            STATE.write_text(json.dumps(state, indent=1))
            time.sleep(600)
            waited += 10
        t = time.time()
        state[name] = {"status": "running", "start": time.strftime("%m-%d %H:%M:%S")}
        STATE.write_text(json.dumps(state, indent=1))
        try:
            if callable(step):
                step()
                rc = 0
            else:
                with open(LOGDIR / f"{name}.log", "w") as f:
                    rc = subprocess.run(step, cwd=ROOT / "src", stdout=f, stderr=subprocess.STDOUT, env=ENV).returncode
        except Exception as e:  # keep going; record why
            rc = f"{type(e).__name__}: {e}"
        state[name] = {"status": "ok" if rc == 0 else f"failed rc={rc}", "start": state[name]["start"],
                       "minutes": round((time.time() - t) / 60, 1)}
        STATE.write_text(json.dumps(state, indent=1))
    state["_done"] = time.strftime("%m-%d %H:%M:%S")
    STATE.write_text(json.dumps(state, indent=1))


if __name__ == "__main__":
    main()
