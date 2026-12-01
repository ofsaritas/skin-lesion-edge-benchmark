# Traceability

Chain: `src/prepare_data.py` -> training scripts (`runs/`) -> analysis scripts (`results/`) ->
`analysis/make_assets.py` (figures). Manuscript table rows were typed by hand from these files.

| Result | File | Script |
|---|---|---|
| Learning rates | `results/chosen_lr.json`, `lr_search.csv` | `run_all.py`, `analyze.py` |
| Parameters, GFLOPs, latency | `results/efficiency.csv` | `benchmark.py` |
| Internal, ISIC 2018, PAD scores, calibration | `results/summary_metrics.csv` | `analyze.py`, `metrics.py` |
| Per-model bootstrap intervals | `analysis/per_model_ci.txt` | `recheck_extras.py` |
| Hypotheses H1, H2 | `results/hypothesis_tests.csv` | `analyze.py` |
| 8-bit accuracy, ONNX latency, export status | `summary_metrics.csv`, `ort_latency.csv`, `export_matrix.csv` | `export.py`, `analyze.py` |
| Cascade (H3) | `cascade_operating_points.csv`, `cascade_curves.csv` | `cascade.py` |
| Cost | `cost_per_model.csv`, `cost_tornado.csv` | `cost_model.py` |
| Six-class PAD test | `runs/pad6/` | `pad6_train.py`, `pad6_phone.py`, `fasternet_rep.py` |
| Visit form | `runs/pad6_visit/` | `pad6_visit.py` |
| ISIC 2024 re-split | `runs/isic2024/` | `isic2024_train.py` |
| Foundation-model probes | `fm_probe.csv` | `fm_probe.py` |
| Metadata block, H4-H6 | `dermgate_*_dermgate2.csv`, `dermgate_ablation.csv` (first run) | `dermgate.py`, `train_dg.py`, `dg_queue.py`, `analyze_dg.py` |
| Block latency | `dermgate_efficiency.csv`, `dermgate2_efficiency.csv` | `bench_dg.py` |
| Corruptions | `robustness_summary.csv` | `robustness.py` |
| Explanation scores | `xai_summary.csv`, `xai_per_image.csv` | `xai.py` |
| Imbalance ablation | `ablation_imbalance.csv` | `run_all.py` (runs), `recheck_extras.py` |
