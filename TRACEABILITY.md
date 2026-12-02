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
| Duplicate-pair audit, shared-diagnosis PAD comparison | `analysis_2026-12-02/*.csv`, `RAPOR.md` | `analysis_2026-12-02/analiz1_ham_ortusme.py`, `analiz2_pad_eslestirme.py` |
| H1/H2 lesion-cluster bootstrap | `analysis_2026-12-02/ham_h1_h2_lesion_bootstrap.csv` | `analysis_2026-12-02/ham_h1_h2_lesion_bootstrap.py` |
| Smartphone latency (Huawei Mate 20 lite) | `phone_benchmark/vli-benchmark.csv` (raw, SHA-256 10996608...3a24), `phone_latency_summary.csv` | `phone_benchmark/analyze_phone_benchmark.py`, app source `phone_benchmark/src/BenchmarkActivity.java` |

The analysis scripts in `analysis_2026-12-02/` expect the original project layout (`src/`, `runs/`, `data/index/`). The phone benchmark ONNX files are the seed-0 PAD students from `runs/pad6/`, which are not stored here; the APK and build toolchain are also omitted.
