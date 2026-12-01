"""Publication figures (print, light surface). Family = colour + marker shape."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from common import CLASSES, RESULTS
from models import REGISTRY

FIG = RESULTS / "figures"
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
FAMILY = {"CNN": ("#2a78d6", "o"), "CNN (reparam)": ("#2a78d6", "P"), "Transformer": ("#eb6834", "s"),
          "SSM": ("#1baf7a", "^"), "SSM-free control": (INK2, "D"), "DermGate (ours)": (INK, "*")}
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
SET_LABEL = {"ham_test": "HAM10000 internal test", "isic_test": "ISIC 2018 test", "isic_val": "ISIC 2018 val",
             "pad": "PAD-UFES-20 (smartphone)", "derm7pt_derm": "Derm7pt dermoscopic", "derm7pt_clinic": "Derm7pt clinical",
             "ddi": "DDI"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 8,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 600, "legend.frameon": False,
    "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": INK, "lines.linewidth": 2,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "tiff"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}))
    plt.close(fig)


def family_legend(ax, families, loc="lower right"):
    for f in families:
        c, mk = FAMILY[f]
        ax.scatter([], [], color=c, marker=mk, s=36, label=f, edgecolors="white", linewidths=1)
    ax.legend(loc=loc, fontsize=7, handletextpad=0.3)


def pareto(summary, eff):
    s = summary[summary.set == "ham_test"].set_index("model")
    e = eff.set_index("model")
    keys = [k for k in REGISTRY if k in s.index and k in e.index]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, col, title in ((axes[0], "gpu_ms_fp16", "GPU (L40S, FP16, batch 1)"), (axes[1], "cpu_ms_1thread", "CPU (1 thread, PyTorch FP32)")):
        for k in keys:
            c, mk = FAMILY[REGISTRY[k].family]
            size = 18 + 2.2 * np.sqrt(e.loc[k, "params_M"]) * 6
            ax.errorbar(e.loc[k, col], s.loc[k, "bacc_mean"], yerr=s.loc[k, "bacc_sd"], fmt="none", ecolor=AXIS, elinewidth=1, zorder=1)
            ax.scatter(e.loc[k, col], s.loc[k, "bacc_mean"], s=size, color=c, marker=mk, edgecolors="white", linewidths=2, zorder=3)
            ax.annotate(REGISTRY[k].label, (e.loc[k, col], s.loc[k, "bacc_mean"]), xytext=(5, 3), textcoords="offset points", fontsize=6.5, color=INK2)
        ax.set_xscale("log")
        ax.set_xlabel("Latency per image (ms, log scale)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Balanced accuracy, internal test\n(mean ± SD over 5 seeds)")
    family_legend(axes[1], [f for f in FAMILY if any(REGISTRY[k].family == f for k in keys)])
    fig.tight_layout()
    save(fig, "fig2_pareto")


def external_heatmap(summary):
    sets = [s for s in ("ham_test", "isic_test", "pad", "derm7pt_derm", "derm7pt_clinic") if s in set(summary.set)]
    keys = [k for k in REGISTRY if k in set(summary.model)]
    p = summary.pivot(index="model", columns="set", values="bacc_mean").loc[keys, sets]
    fig, ax = plt.subplots(figsize=(1.2 + 1.05 * len(sets), 0.28 * len(keys) + 0.9))
    ax.imshow(p.values, cmap=BLUES, aspect="auto", vmin=np.nanmin(p.values) - 0.05, vmax=np.nanmax(p.values))
    ax.grid(False)
    ax.set_xticks(range(len(sets)), [SET_LABEL[s].replace(" (", "\n(") for s in sets], fontsize=7, color=INK2)
    ax.set_yticks(range(len(keys)), [f"{REGISTRY[k].label} [{REGISTRY[k].tier}]" for k in keys], fontsize=7, color=INK2)
    for i in range(len(keys)):
        for j in range(len(sets)):
            v = p.values[i, j]
            if np.isfinite(v):
                shade = (v - np.nanmin(p.values) + 0.05) / (np.nanmax(p.values) - np.nanmin(p.values) + 0.05)
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7, color="white" if shade > 0.55 else INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Balanced accuracy across datasets (mean of 5 seeds)", loc="left")
    save(fig, "fig3_external")


def cascade(curves, ops):
    if curves.empty:
        return
    best = ops[(ops.status == "ok") & (ops.set == "ham_test")].sort_values("referral")
    if best.empty:
        return
    edge, unc = best.iloc[0].edge, best.iloc[0].unc
    c = curves[(curves.edge == edge) & (curves.unc == unc)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, metric, ylab in ((axes[0], "bacc", "Balanced accuracy"), (axes[1], "mel_sens", "Melanoma sensitivity")):
        for safety, color, lab in ((False, "#2a78d6", "Uncertainty gate"), (True, "#eb6834", "Uncertainty gate + malignancy safety rule")):
            cc = c[c.safety == safety].sort_values("ham_test_referral")
            ax.plot(cc.ham_test_referral, cc[f"ham_test_{metric}"], color=color, label=lab)
        row = best.iloc[0]
        ax.axhline(row[f"cloud_{'bacc' if metric == 'bacc' else 'mel_sens'}"], color=INK2, lw=1, ls="--")
        ax.axhline(row[f"edge_{'bacc' if metric == 'bacc' else 'mel_sens'}"], color=MUTED, lw=1, ls=":")
        ax.text(1.0, row[f"cloud_{'bacc' if metric == 'bacc' else 'mel_sens'}"], " cloud only", fontsize=6.5, color=INK2, va="bottom", ha="right")
        ax.text(1.0, row[f"edge_{'bacc' if metric == 'bacc' else 'mel_sens'}"], " edge only", fontsize=6.5, color=MUTED, va="top", ha="right")
        ax.axvline(0.30, color=AXIS, lw=1)
        ax.set_xlabel("Fraction of cases referred to cloud (internal test)")
        ax.set_ylabel(ylab)
    axes[0].legend(loc="lower right", fontsize=6.5)
    axes[0].set_title(f"Edge: {edge.replace('_int8', ' INT8')} · gate: {unc}", loc="left")
    fig.tight_layout()
    save(fig, "fig4_cascade")


def dca(df, cloud):
    """Cloud model, FP32 edge and INT8 edge (<= 3 series) against the two default strategies."""
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for m, lab in (("treat_all", "Biopsy all"), ("treat_none", "Biopsy none")):
        d = df[df.model == m]
        ax.plot(d.pt, d.net_benefit, color=MUTED if m == "treat_all" else AXIS, lw=1, ls="--" if m == "treat_all" else "-", label=lab)
    for m, color in zip((cloud, "mobilenetv3_l", "mobilenetv3_l_int8"), ("#2a78d6", "#eb6834", "#1baf7a")):
        d = df[df.model == m]
        if len(d):
            lab = REGISTRY[m.replace("_int8", "")].label + (" INT8" if m.endswith("_int8") else "")
            ax.plot(d.pt, d.net_benefit, color=color, label=lab)
    ax.set_ylim(-0.05, None)
    ax.set_xlabel("Threshold probability (malignant)")
    ax.set_ylabel("Net benefit")
    ax.legend(fontsize=6.5)
    ax.set_title("Decision curve, internal test", loc="left")
    save(fig, "fig6_dca")


def robustness(rob):
    keys = [k for k in REGISTRY if k in rob.index]
    cols = ["gaussian_blur", "motion_blur", "jpeg", "brightness", "contrast", "noise", "mean_drop"]
    v = rob.loc[keys, cols].values * 100
    fig, ax = plt.subplots(figsize=(5.2, 0.28 * len(keys) + 0.9))
    ax.imshow(v, cmap=BLUES, aspect="auto", vmin=0, vmax=np.nanmax(v))
    ax.grid(False)
    ax.set_xticks(range(len(cols)), [c.replace("_", "\n") for c in cols], fontsize=7, color=INK2)
    ax.set_yticks(range(len(keys)), [REGISTRY[k].label for k in keys], fontsize=7, color=INK2)
    for i in range(len(keys)):
        for j in range(len(cols)):
            ax.text(j, i, f"{v[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color="white" if v[i, j] > 0.55 * np.nanmax(v) else INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Drop in balanced accuracy (points), mean of 3 severities × 5 seeds", loc="left")
    save(fig, "fig7_robustness")


def xai_grid(npz, keys):
    z = np.load(npz)
    cases, imgs, masks = z["cases"], z["images"], z["masks"]
    keys = [k for k in keys if f"gradcampp_{k}" in z.files]
    fig, axes = plt.subplots(len(cases), len(keys) + 1, figsize=(1.05 * (len(keys) + 1), 1.05 * len(cases)))
    from analyze import labels
    y = labels("ham_test")
    for i, ci in enumerate(cases):
        axes[i, 0].imshow(imgs[i])
        axes[i, 0].contour(masks[i], levels=[0.5], colors="white", linewidths=0.8)
        axes[i, 0].set_ylabel(CLASSES[y[ci]], fontsize=7, color=INK)
        for j, k in enumerate(keys, 1):
            axes[i, j].imshow(imgs[i])
            axes[i, j].imshow(z[f"gradcampp_{k}"][i], cmap="jet", alpha=0.45, vmin=0, vmax=1)
            axes[i, j].contour(masks[i], levels=[0.5], colors="white", linewidths=0.6)
            pred = CLASSES[int(z[f"pred_{k}"][i])]
            axes[i, j].text(4, 216, pred, fontsize=5.5, color="white", va="bottom",
                            bbox=dict(boxstyle="round,pad=0.15", fc="#0b0b0b", ec="none", alpha=0.6))
            if i == 0:
                axes[i, j].set_title(REGISTRY[k].label, fontsize=6.5)
        if i == 0:
            axes[i, 0].set_title("Image + mask", fontsize=6.5)
    for a in axes.flat:
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    fig.subplots_adjust(wspace=0.03, hspace=0.03)
    save(fig, "fig5_xai")


def tornado(t):
    t = t.assign(span=(t.saving_high - t.saving_low).abs()).sort_values("span")
    fig, ax = plt.subplots(figsize=(3.6, 2.2))
    base = t.saving_base.iloc[0]
    for i, r in enumerate(t.itertuples()):
        ax.barh(i, r.saving_low - base, left=base, color="#86b6ef", height=0.6)
        ax.barh(i, r.saving_high - base, left=base, color="#1c5cab", height=0.6)
    ax.axvline(base, color=INK2, lw=1)
    ax.set_yticks(range(len(t)), [f"{r.parameter} ({r.low_value:g}–{r.high_value:g})" for r in t.itertuples()], fontsize=7)
    ax.set_xlabel("Annual saving of cascade vs. cloud-only (USD)")
    ax.grid(axis="y", visible=False)
    ax.set_title("One-way sensitivity", loc="left")
    save(fig, "fig8_tornado")


def main():
    summary = pd.read_csv(RESULTS / "summary_metrics.csv")
    eff = pd.read_csv(RESULTS / "efficiency.csv")
    if (RESULTS / "dermgate_efficiency.csv").exists():  # proposed model, measured by bench_dg.py
        eff = pd.concat([eff, pd.read_csv(RESULTS / "dermgate_efficiency.csv")], ignore_index=True)
    pareto(summary[~summary.model.str.endswith("_int8")], eff)
    external_heatmap(summary[~summary.model.str.endswith("_int8")])
    if (RESULTS / "cascade_curves.csv").exists():
        ops = pd.read_csv(RESULTS / "cascade_operating_points.csv")
        cascade(pd.read_csv(RESULTS / "cascade_curves.csv"), ops)
        dca(pd.read_csv(RESULTS / "decision_curve.csv"), ops.cloud.iloc[0])
    if (RESULTS / "robustness_summary.csv").exists():
        robustness(pd.read_csv(RESULTS / "robustness_summary.csv", index_col=0))
    if (RESULTS / "xai_figure_cases.npz").exists():
        xai_grid(RESULTS / "xai_figure_cases.npz", ["mobilenetv3_l", "convnext_t", "swinv2_t", "vmamba_t", "vim_ti", "swinv2_b", "vmamba_b"])
    if (RESULTS / "cost_tornado.csv").exists():
        tornado(pd.read_csv(RESULTS / "cost_tornado.csv"))


if __name__ == "__main__":
    main()
