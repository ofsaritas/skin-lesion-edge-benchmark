"""Build manuscript tables and figures from recorded result files.

Every number written here is computed from the project outputs. The script
does not train models and does not overwrite checkpoints.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATA = ROOT / "data"
RUNS = ROOT / "runs"
OUT = ROOT / "analysis"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    # Figures are 7.2 in wide and scaled to the 5.15 in text width (factor 0.715),
    # so these sizes print at roughly 7 to 8 pt.
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "figure.dpi": 150,
})

# Okabe-Ito
C_CNN = "#0072B2"
C_TF = "#E69F00"
C_SSM = "#D55E00"
C_CTL = "#009E73"
C_EDGE = "#56B4E9"
C_NEG = "#CC79A7"
FAM_COLOR = {
    "CNN": C_CNN,
    "Transformer": C_TF,
    "SSM": C_SSM,
    "SSM-free control": C_CTL,
    "CNN (reparam)": C_CNN,
    "DermGate (ours)": C_NEG,
}


def pm(mean, sd, nd=3):
    return f"{mean:.{nd}f} $\\pm$ {sd:.{nd}f}"


def n3(x):
    return f"{x:.3f}"


def pp(x):
    """Difference in balanced-accuracy units as percentage points, one decimal."""
    return f"{100 * x:.1f}"


def sample_sd(a):
    a = np.asarray(a, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else float("nan")


lines = []


def say(s=""):
    lines.append(s)
    print(s)


# ---------------------------------------------------------------------------
# Cohort
# ---------------------------------------------------------------------------
def load_idx(name):
    return pd.read_csv(DATA / "index" / f"{name}.csv")


ham = {s: load_idx(f"ham_{s}") for s in ("train", "val", "test")}
pad = {s: load_idx(s) if s == "pad" else load_idx(f"pad_{s}") for s in ("train", "val", "test", "pad")}
isic = {s: load_idx(f"isic_{s}") for s in ("val", "test")}

say("## COHORT")
for name, df in [("ham_train", ham["train"]), ("ham_val", ham["val"]), ("ham_test", ham["test"])]:
    say(f"{name} images {len(df)} lesions {df.lesion_id.nunique()} classes {df.dx.value_counts().to_dict()}")
ham_all = pd.concat(ham.values(), ignore_index=True)
say(f"ham union images {len(ham_all)} lesions {ham_all.lesion_id.nunique()}")
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    inter = set(ham[a].lesion_id) & set(ham[b].lesion_id)
    say(f"ham lesion overlap {a}-{b} {len(inter)}")
say("ham dx_type " + str(ham_all.dx_type.value_counts().to_dict()))
say("ham confirm " + str(ham_all.diagnosis_confirm_type.value_counts(dropna=False).to_dict()))

for name, df in pad.items():
    say(f"{name} images {len(df)} patients {df.patient_id.nunique()} lesion_keys {(df.patient_id.astype(str)+'|'+df.lesion_id.astype(str)).nunique()} dx {df.dx.value_counts().to_dict()} diagnostic {df.diagnostic.value_counts().to_dict()}")
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    inter = set(pad[a].patient_id) & set(pad[b].patient_id)
    say(f"pad patient overlap {a}-{b} {len(inter)}")

say(f"isic_val {len(isic['val'])} {isic['val'].dx.value_counts().to_dict()}")
say(f"isic_test {len(isic['test'])} {isic['test'].dx.value_counts().to_dict()}")

meta = pd.read_csv(DATA / "raw" / "pad_ufes_20" / "metadata.csv")
say(f"pad metadata rows {len(meta)} columns {list(meta.columns)}")
# Missingness of clinical fields by diagnostic, on the metadata file.
for col in ["gender", "fitspatrick", "diameter_1", "diameter_2", "smoke", "drink", "biopsed", "grew", "changed", "itch", "hurt", "bleed", "elevation", "age", "region"]:
    if col not in meta.columns:
        say(f"MISSING COLUMN {col}")
        continue
    unk = meta[col].isna() | meta[col].astype(str).isin(["UNK", "nan", "None", ""])
    say(f"pad meta {col} unk_rate {unk.mean():.4f}")
    if "diagnostic" in meta.columns:
        by = unk.groupby(meta.diagnostic).mean()
        say(f"  by diagnostic { {k: round(float(v), 4) for k, v in by.items()} }")

# ---------------------------------------------------------------------------
# Primary metrics
# ---------------------------------------------------------------------------
summary = pd.read_csv(RES / "summary_metrics.csv")
eff = pd.read_csv(RES / "efficiency.csv")
ort = pd.read_csv(RES / "ort_latency.csv")
hyp = pd.read_csv(RES / "hypothesis_tests.csv")
pairs = pd.read_csv(RES / "pairwise_within_tier.csv")
lrs = json.loads((RES / "chosen_lr.json").read_text())
lr_search = pd.read_csv(RES / "lr_search.csv")

say("\n## LR SEARCH COUNTS")
say(lr_search.groupby("model").size().to_string())
say("chosen " + json.dumps(lrs))

say("\n## HAM TEST PRIMARY")
ht = summary[summary.set == "ham_test"].sort_values("bacc_mean", ascending=False)
for _, r in ht.iterrows():
    say(
        f"{r.model}|{r.label}|{r.family}|{r.tier}|n{int(r.n_seeds)}|"
        f"bacc {r.bacc_mean:.6f} sd {r.bacc_sd:.6f}|f1 {r.macro_f1_mean:.6f}|acc {r.acc_mean:.6f}|"
        f"auc {r.macro_auc_mean:.6f}|mal {r.malignant_auc_mean:.6f}|melAUC {r.mel_auc_mean:.6f}|"
        f"mel80 {r['mel_sens@0.8_mean']:.6f} sd {r['mel_sens@0.8_sd']:.6f}|"
        f"mel90 {r['mel_sens@0.9_mean']:.6f}|"
        f"ece {r.ece_mean:.6f}|uncal {r.ece_uncal_mean:.6f}|prior {r.ece_prior_ts_mean:.6f}|"
        f"brier {r.brier_mean:.6f}|brier_prior {r.brier_prior_ts_mean:.6f}"
    )

say("\n## ISIC TEST AND PAD")
for s in ("isic_test", "pad", "ham_val"):
    say(f"--- {s}")
    sub = summary[summary.set == s].sort_values("bacc_mean", ascending=False)
    for _, r in sub.iterrows():
        say(f"{r.model} bacc {r.bacc_mean:.6f} sd {r.bacc_sd:.6f} f1 {r.macro_f1_mean:.6f} auc {r.macro_auc_mean:.6f} mel80 {r['mel_sens@0.8_mean']:.6f} ece_uncal {r.ece_uncal_mean:.6f} ece_prior {r.ece_prior_ts_mean:.6f} n {int(r.n_seeds)}")

say("\n## VAL BACC FOR COMPARATOR")
hv = summary[summary.set == "ham_val"].set_index("model").bacc_mean
prereg = ["mobilenetv3_l", "efficientnet_b0", "mobilevit_s", "vim_ti", "convnext_t", "swinv2_t", "vmamba_t", "mambaout_t", "convnext_b", "swinv2_b", "vmamba_b", "swinv2_l"]
say("best prereg on val " + max(prereg, key=lambda m: hv[m]) + f" {hv[max(prereg, key=lambda m: hv[m])]:.6f}")
for tier, models in {
    "S": ["mobilenetv3_l", "efficientnet_b0", "mobilevit_s", "vim_ti"],
    "M": ["convnext_t", "swinv2_t", "vmamba_t", "mambaout_t"],
    "L": ["convnext_b", "swinv2_b", "vmamba_b"],
}.items():
    say(f"tier {tier} val " + ", ".join(f"{m} {hv[m]:.4f}" for m in models))

say("\n## HYPOTHESES")
say(hyp.to_string(index=False))

say("\n## EFFICIENCY")
for _, r in eff.iterrows():
    say(f"{r.model} params {r.params_M:.3f} fp32MB {r.size_fp32_MB:.2f} gflops {r.gflops:.3f} gpu32 {r.gpu_ms_fp32:.2f} gpu16 {r.gpu_ms_fp16:.2f} cpu1 {r.cpu_ms_1thread:.2f} cpuAll {r.cpu_ms_allthreads:.2f} thr {r.gpu_img_per_s_bs64:.1f} J {r.gpu_J_per_img:.4f} W {r.gpu_avg_W:.1f} threads {r.cpu_threads} gpu {r.gpu} cpu {r.cpu} pre {r.pretrain}")

say("\n## ORT")
say(ort.to_string(index=False))

say("\n## EXPORT")
exp = pd.read_csv(RES / "export_matrix.csv")
say(exp.to_string(index=False))

# ---------------------------------------------------------------------------
# PAD-6 from logits and student meta
# ---------------------------------------------------------------------------
say("\n## PAD6 FROM LOGITS AND META")


def bacc_of(npz_path):
    z = np.load(npz_path)
    y = z["pad_test_y"]
    p = z["pad_test"].argmax(1)
    return float(balanced_accuracy_score(y, p)), {int(c): int((y == c).sum()) for c in np.unique(y)}


pad6_rows = []
for d in sorted((RUNS / "pad6").iterdir()):
    if not d.is_dir() or not (d / "logits_pad.npz").exists():
        continue
    b, counts = bacc_of(d / "logits_pad.npz")
    meta_path = d / "meta.json"
    meta_j = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    pad6_rows.append({
        "run": d.name,
        "logit_bacc": b,
        "counts": counts,
        "meta_bacc": meta_j.get("pad_test_bacc", meta_j.get("pad_test_bacc_folded")),
        "teacher_bacc": meta_j.get("teacher_pad_test_bacc"),
        "int8_bacc": meta_j.get("int8_pad_test_bacc"),
        "int8_MB": meta_j.get("int8_MB"),
        "fp32_MB": meta_j.get("fp32_onnx_MB"),
        "fold_err": meta_j.get("fold_max_abs"),
        "lr": meta_j.get("lr"),
        "best_epoch": meta_j.get("best_epoch"),
        "best_val": meta_j.get("best_val_bacc"),
    })
    say(f"{d.name} logit {b:.6f} meta_bacc {pad6_rows[-1]['meta_bacc']} int8 {pad6_rows[-1]['int8_bacc']} MB {pad6_rows[-1]['int8_MB']} fold {pad6_rows[-1]['fold_err']} counts {counts}")

# Group means
groups = {
    "teacher": [r for r in pad6_rows if r["run"].startswith("teacher_")],
    "fasternet": [r for r in pad6_rows if "fasternet" in r["run"]],
    "mobilenetv4": [r for r in pad6_rows if "mobilenetv4" in r["run"]],
    "mobilenetv3": [r for r in pad6_rows if "mobilenetv3" in r["run"]],
}
for name, rows in groups.items():
    m, s = sample_sd([r["logit_bacc"] for r in rows])
    say(f"GROUP {name} fp32 logit mean {m:.6f} sd {s:.6f} n {len(rows)} seeds {[round(r['logit_bacc'], 6) for r in rows]}")
    int8s = [r["int8_bacc"] for r in rows if r["int8_bacc"] is not None]
    if int8s:
        m, s = sample_sd(int8s)
        say(f"GROUP {name} int8 mean {m:.6f} sd {s:.6f} seeds {[round(v, 6) for v in int8s]} MB {[r['int8_MB'] for r in rows]}")

# ---------------------------------------------------------------------------
# Visit gate
# ---------------------------------------------------------------------------
say("\n## VISIT")
visit_records = []
for arm in ("clean", "leak"):
    for role in ("teacher", "student"):
        for seed in range(5):
            p = RUNS / "pad6_visit" / arm / f"{role}_s{seed}" / "meta.json"
            if not p.exists():
                say(f"MISSING {p}")
                continue
            m = json.loads(p.read_text())
            rec = {
                "arm": arm, "role": role, "seed": seed,
                "best_epoch": m.get("best_epoch"),
                "image": m["image"]["bacc"],
                "fused": m["fused"]["bacc"],
                "int8": None if "int8" not in m else m["int8"]["bacc"],
                "int8_fused": None if "int8_fused" not in m else m["int8_fused"]["bacc"],
                "lesion_image": m["image"].get("lesion_bacc"),
                "lesion_fused": m["fused"].get("lesion_bacc"),
                "agree": m.get("agree_saved"),
                "image_recall": m["image"]["recall"],
                "fused_recall": m["fused"]["recall"],
            }
            visit_records.append(rec)
            say(f"{arm} {role} s{seed} epoch {rec['best_epoch']} image {rec['image']:.6f} fused {rec['fused']:.6f} int8 {rec['int8']} int8_fused {rec['int8_fused']} lesion_i {rec['lesion_image']} lesion_f {rec['lesion_fused']} agree {rec['agree']}")

for arm in ("clean", "leak"):
    for role in ("teacher", "student"):
        sub = [r for r in visit_records if r["arm"] == arm and r["role"] == role]
        for key in ("image", "fused", "int8", "int8_fused", "lesion_image", "lesion_fused"):
            vals = [r[key] for r in sub if r[key] is not None]
            if not vals:
                continue
            m, s = sample_sd(vals)
            n_ident = sum(1 for r in sub if r["best_epoch"] == -1)
            say(f"VISIT {arm} {role} {key} mean {m:.6f} sd {s:.6f} n {len(vals)} best_epoch_-1 {n_ident} values {[round(v, 6) for v in vals]}")

# ---------------------------------------------------------------------------
# ISIC 2024
# ---------------------------------------------------------------------------
say("\n## ISIC2024")
isic_rows = []
for seed in range(5):
    m = json.loads((RUNS / "isic2024" / f"s{seed}" / "meta.json").read_text())
    row = {
        "seed": seed,
        "t_auc": m["teacher_test"]["auc"], "t_pauc": m["teacher_test"]["pauc80"], "t_bacc": m["teacher_test"]["bacc"],
        "s_auc": m["student_test"]["auc"], "s_pauc": m["student_test"]["pauc80"], "s_bacc": m["student_test"]["bacc"],
        "q_auc": m["int8_test"]["auc"], "q_pauc": m["int8_test"]["pauc80"], "q_bacc": m["int8_test"]["bacc"],
        "n": m["teacher_test"]["n"], "n_pos": m["teacher_test"]["n_pos"],
        "int8_MB": m.get("int8_MB"),
        "t_mel": m["teacher_test"]["recall"],
        "s_mel": m["student_test"]["recall"],
        "q_mel": m["int8_test"]["recall"],
    }
    isic_rows.append(row)
    say(f"s{seed} n {row['n']} pos {row['n_pos']} T pauc {row['t_pauc']:.6f} auc {row['t_auc']:.6f} S pauc {row['s_pauc']:.6f} auc {row['s_auc']:.6f} Q pauc {row['q_pauc']:.6f} auc {row['q_auc']:.6f} MB {row['int8_MB']}")
    say(f"  recall T {row['t_mel']}")
for key in ("t_pauc", "t_auc", "s_pauc", "s_auc", "q_pauc", "q_auc", "t_bacc", "s_bacc", "q_bacc"):
    m, s = sample_sd([r[key] for r in isic_rows])
    say(f"ISIC {key} mean {m:.6f} sd {s:.6f} values {[round(r[key], 6) for r in isic_rows]}")

idx = json.loads((RUNS / "isic2024" / "index.json").read_text())
say(f"ISIC patients {idx['patients']} pos_patients {idx['pos_patients']} neg_patients {idx['neg_patients']}")
say("ISIC counts " + json.dumps(idx["counts"]))

# ---------------------------------------------------------------------------
# FM probe, dermgate, robustness, xai, cascade, cost
# ---------------------------------------------------------------------------
say("\n## FM")
fm = pd.read_csv(RES / "fm_probe.csv")
say(fm.to_string(index=False))

say("\n## DERMGATE2 HAM")
dg = pd.read_csv(RES / "dermgate_ablation_dermgate2.csv")
say(dg[dg.set == "ham_test"].to_string(index=False))
say("\n## DERMGATE1 HAM")
dg1 = pd.read_csv(RES / "dermgate_ablation.csv")
say(dg1[dg1.set == "ham_test"][["variant", "n_seeds", "bacc_mean", "bacc_sd"]].to_string(index=False))
say("\n## DG TESTS")
say(pd.read_csv(RES / "dermgate_tests_dermgate2.csv").to_string(index=False))
say("\n## DG PAD")
say(pd.read_csv(RES / "dermgate_pad_dermgate2.csv").to_string(index=False))
say("\n## DG EFF")
say(pd.read_csv(RES / "dermgate2_efficiency.csv").to_string(index=False))

say("\n## ROBUST")
say(pd.read_csv(RES / "robustness_summary.csv").sort_values("mean_drop").to_string(index=False))

say("\n## XAI")
say(pd.read_csv(RES / "xai_summary.csv").to_string(index=False))

say("\n## CASCADE OPS ham_test")
ops = pd.read_csv(RES / "cascade_operating_points.csv")
sub = ops[(ops.set == "ham_test") & (ops.status == "ok")]
say(sub[["edge", "cloud", "unc", "safety", "val_referral", "referral", "cascade_bacc", "cloud_bacc", "edge_bacc", "bacc_diff", "cascade_mel_sens", "cloud_mel_sens", "random_bacc_same_rate", "oracle_bacc", "oracle_referral", "H3_supported"]].to_string(index=False))
say(f"min referral ham_test {sub.referral.min():.4f} n_ops {len(sub)} H3 true {(sub.H3_supported == True).sum()}")

say("\n## COST per model head")
say(pd.read_csv(RES / "cost_per_model.csv").to_string(index=False))
say("\n## TORNADO")
say(pd.read_csv(RES / "cost_tornado.csv").to_string(index=False))

say("\n## IMBALANCE single file")
say(pd.read_csv(RES / "ablation_imbalance.csv").to_string(index=False))

# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
fam = summary[summary.set == "ham_test"][["model", "label", "family", "tier", "bacc_mean", "bacc_sd"]].merge(
    eff[["model", "cpu_ms_1thread", "params_M", "gflops"]], on="model", how="left")
# Drop dermgate from the pareto of trained backbones? Keep them if latency exists.
fam = fam.dropna(subset=["cpu_ms_1thread"])

fig, ax = plt.subplots(figsize=(7.2, 5.0))
fam = fam.copy()
fam["legend"] = fam.family.replace({"CNN (reparam)": "CNN"})
for family, g in fam.groupby("legend"):
    ax.errorbar(g.cpu_ms_1thread, g.bacc_mean, yerr=g.bacc_sd, fmt="o", ms=5, lw=0.6, capsize=2,
                color=FAM_COLOR.get(family, "0.3"), label=family, zorder=3)
data_xy = {
    "FasterNet-T0": (9.2, 0.855),
    "StarNet-S2": (16.5, 0.815),
    "MobileOne-S1": (27, 0.852),
    "EfficientNet-B0": (40, 0.748),
    "RepViT-M0.9": (42, 0.700),
    "MobileNetV4-Conv-S": (9.0, 0.582),
    "MambaOut-T": (200, 0.722),
}
# (dx, dy, ha) in points; labels sit beside their own point so no leader lines cross.
offsets = {
    "MobileNetV3-L": (6, -3, "left"),
    "MobileViT-S": (6, -8, "left"),
    "ConvNeXt-T": (2, 11, "left"),
    "SwinV2-T": (7, -10, "left"),
    "ConvNeXt-B": (-8, 10, "left"),
    "SwinV2-B": (8, 8, "left"),
    "VMamba-T": (-6, -9, "right"),
    "Vim-Ti": (7, -12, "left"),
    "SwinV2-L": (0, 14, "center"),
    "VMamba-B": (7, 2, "left"),
}
for _, r in fam.iterrows():
    if r.label in data_xy:
        ax.annotate(r.label, (r.cpu_ms_1thread, r.bacc_mean), textcoords="data",
                    xytext=data_xy[r.label], fontsize=9, color="0.15",
                    arrowprops={"arrowstyle": "-", "lw": 0.4, "color": "0.45"})
    else:
        dx, dy, ha = offsets.get(r.label, (4, 4, "left"))
        ax.annotate(r.label, (r.cpu_ms_1thread, r.bacc_mean), textcoords="offset points",
                    xytext=(dx, dy), ha=ha, fontsize=9, color="0.15")
ax.set_xscale("log")
ax.set_xlabel("Single-thread CPU latency, PyTorch eager, batch 1 (ms)")
ax.set_ylabel("Internal-test balanced accuracy")
ax.set_ylim(0.50, 0.92)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "fig1_pareto.pdf")
fig.savefig(OUT / "fig1_pareto.png", dpi=300)
plt.close()

# Domain shift: preregistered + five edge CNNs, not int8 or dermgate
keep = [m for m in prereg + ["repvit_m0_9", "mobileone_s1", "mobilenetv4_s", "starnet_s2", "fasternet_t0"]]
order = summary[(summary.set == "ham_test") & (summary.model.isin(keep))].sort_values("bacc_mean").model.tolist()
fig, ax = plt.subplots(figsize=(7.2, 5.2))
ypos = np.arange(len(order))
for dx, s, color, marker in (
    (0.18, "ham_test", C_CNN, "o"),
    (0.0, "isic_test", C_TF, "s"),
    (-0.18, "pad", C_SSM, "D"),
):
    sub = summary[(summary.set == s) & (summary.model.isin(order))].set_index("model").loc[order]
    ax.errorbar(sub.bacc_mean, ypos + dx, xerr=sub.bacc_sd, fmt=marker, ms=3.5, lw=0.6, capsize=1.5,
                color=color, label={"ham_test": "HAM10000 internal", "isic_test": "ISIC 2018 test", "pad": "PAD-UFES-20, HAM labels"}[s])
labels = summary[(summary.set == "ham_test")].set_index("model").loc[order].label
ax.set_yticks(ypos)
ax.set_yticklabels(labels)
ax.set_xlabel("Balanced accuracy")
ax.set_xlim(0.15, 0.95)
ax.axvline(0.2, color="0.6", lw=0.5, ls="--")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
fig.tight_layout()
fig.savefig(OUT / "fig2_shift.pdf", bbox_inches="tight")
fig.savefig(OUT / "fig2_shift.png", dpi=300, bbox_inches="tight")
plt.close()

# INT8 delta on ham_test
base_models = sorted({m.replace("_int8", "") for m in summary.model if m.endswith("_int8")})
rows = []
for m in base_models:
    a = summary[(summary.model == m) & (summary.set == "ham_test")]
    b = summary[(summary.model == m + "_int8") & (summary.set == "ham_test")]
    if len(a) and len(b):
        rows.append((a.iloc[0].label, a.iloc[0].bacc_mean, b.iloc[0].bacc_mean, a.iloc[0].bacc_sd, b.iloc[0].bacc_sd))
rows.sort(key=lambda t: t[2] - t[1])
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ypos = np.arange(len(rows))
delta = [q - f for _, f, q, _, _ in rows]
colors = [C_CTL if d >= -0.01 else C_SSM for d in delta]
ax.barh(ypos, delta, color=colors, height=0.7)
ax.axvline(0, color="0.3", lw=0.6)
ax.set_yticks(ypos)
ax.set_yticklabels([n for n, *_ in rows])
ax.set_xlabel("INT8 minus FP32 balanced accuracy, HAM10000 internal test")
fig.tight_layout()
fig.savefig(OUT / "fig3_int8.pdf")
fig.savefig(OUT / "fig3_int8.png", dpi=300)
plt.close()

# Cascade curve
curves = pd.read_csv(RES / "cascade_curves.csv")
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for safety, ls, lab in ((False, "-", "Uncertainty gate"), (True, "--", "Uncertainty gate plus malignant-referral rule")):
    g = curves[(curves.edge == "mobilenetv3_l") & (curves.unc == "max_softmax") & (curves.safety == safety)].sort_values("ham_test_referral")
    ax.plot(g.ham_test_referral, g.ham_test_bacc, ls=ls, color=C_CNN, lw=1.3, label=lab)
op = ops[(ops.set == "ham_test") & (ops.edge == "mobilenetv3_l") & (ops.unc == "max_softmax") & (ops.safety == False) & (ops.status == "ok")].iloc[0]
ax.scatter([op.referral], [op.cascade_bacc], color=C_SSM, zorder=4, label="Validation-selected operating point")
ax.axhline(op.cloud_bacc, color="0.4", lw=0.7, label=f"Cloud SwinV2-L ({op.cloud_bacc:.3f})")
ax.axvline(0.30, color="0.55", lw=0.6, ls=":")
ax.set_xlabel("Fraction referred to the cloud model")
ax.set_ylabel("Cascade balanced accuracy\n(HAM10000 internal test)")
ax.set_xlim(0, 1)
ax.set_ylim(0.65, 0.85)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "fig4_cascade.pdf")
fig.savefig(OUT / "fig4_cascade.png", dpi=300)
plt.close()

# Robustness
rob = pd.read_csv(RES / "robustness_summary.csv").sort_values("mean_drop")
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.barh(rob.label, rob.mean_drop, color=C_TF, height=0.7)
ax.set_xlabel("Mean drop in balanced accuracy")
fig.tight_layout()
fig.savefig(OUT / "fig5_robust.pdf")
fig.savefig(OUT / "fig5_robust.png", dpi=300)
plt.close()

# PAD-6 and visit
# Use visit clean/leak means already computed
fig, ax = plt.subplots(figsize=(7.2, 4.0))
# Categories
cats = [
    ("Teacher\nimage", [r["image"] for r in visit_records if r["arm"] == "clean" and r["role"] == "teacher"]),
    ("Teacher\nclean form", [r["fused"] for r in visit_records if r["arm"] == "clean" and r["role"] == "teacher"]),
    ("Teacher\nleak form", [r["fused"] for r in visit_records if r["arm"] == "leak" and r["role"] == "teacher"]),
    ("MNv4\nimage", [r["image"] for r in visit_records if r["arm"] == "clean" and r["role"] == "student"]),
    ("MNv4\nclean form", [r["fused"] for r in visit_records if r["arm"] == "clean" and r["role"] == "student"]),
    ("MNv4\nINT8\nimage", [r["int8"] for r in visit_records if r["arm"] == "clean" and r["role"] == "student"]),
    ("MNv4\nINT8\n+ form", [r["int8_fused"] for r in visit_records if r["arm"] == "clean" and r["role"] == "student"]),
]
means = [np.mean(v) for _, v in cats]
sds = [np.std(v, ddof=1) for _, v in cats]
xpos = np.arange(len(cats))
ax.bar(xpos, means, yerr=sds, color=[C_CNN, C_CTL, C_NEG, C_CNN, C_CTL, C_EDGE, C_CTL], width=0.72, capsize=2, error_kw={"lw": 0.6})
ax.set_xticks(xpos)
ax.set_xticklabels([n for n, _ in cats])
ax.set_ylabel("PAD-UFES-20 six-class balanced accuracy")
ax.set_ylim(0.55, 0.78)
fig.tight_layout()
fig.savefig(OUT / "fig6_pad6.pdf")
fig.savefig(OUT / "fig6_pad6.png", dpi=300)
plt.close()

# DermGate supplement figure
dg_h = dg[dg.set == "ham_test"].copy()
# Figure labels use the same variant names as Table 1 of Online Resource 1.
FIGS_NAMES = {
    "V0 backbone": "V0 backbone (RepViT-M0.9)",
    "V1 +DGX": "V1 image block",
    "V2 +DGX causal (1-dir)": "V2 causal one-direction",
    "V3 +DGX +SSM": "V3 image block plus state-space branch",
    "V4 +DGX +KD": "V4 image block plus distillation",
    "V5 DermGate-Lite (staged)": "V5 staged",
    "V5-image (stage 1 only)": "V5 image stage only",
    "V5-meta (stage 2 only)": "V5 metadata stage only",
    "V6 joint end-to-end": "V6 joint end-to-end",
    "V7 staged w/o warm-up": "V7 staged without warm-up",
    "V8 late concatenation": "V8 late concatenation",
}
missing = set(dg_h.variant) - set(FIGS_NAMES)
assert not missing, missing
dg_h["variant"] = dg_h.variant.map(FIGS_NAMES)
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.barh(dg_h.variant, dg_h.bacc_mean, xerr=dg_h.bacc_sd, color=C_NEG, height=0.7, capsize=2)
ax.axvline(dg_h.loc[dg_h.variant == "V0 backbone (RepViT-M0.9)", "bacc_mean"].iloc[0], color=C_CNN, lw=0.8)
ax.set_xlabel("HAM10000 internal-test balanced accuracy")
fig.tight_layout()
fig.savefig(OUT / "figS_dermgate.pdf")
fig.savefig(OUT / "figS_dermgate.png", dpi=300)
plt.close()

# XAI qualitative if present
zpath = RES / "xai_figure_cases.npz"
if zpath.exists():
    z = np.load(zpath, allow_pickle=True)
    say("XAI NPZ keys " + str(list(z.files))[:500])

audit = OUT / "number_audit.txt"
audit.write_text("\n".join(lines), encoding="utf-8")
print("WROTE", audit)
