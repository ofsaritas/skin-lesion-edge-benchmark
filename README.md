# Size-matched skin-lesion classifiers: code and recorded results

Code and recorded outputs for a comparison of convolutional, transformer and visual state-space classifiers
on dermoscopic images, with 8-bit quantization and a shift to smartphone photographs.

## Contents

| Folder | Content |
|---|---|
| `src/` | data preparation, training, export, analysis |
| `results/` | result tables and the analysis plan with its amendments (`PREREGISTRATION.md`) |
| `runs/` | per-run test logits and run metadata (no weights) |
| `splits/` | image identifiers of each HAM10000 and PAD-UFES-20 split |
| `analysis/` | figure script, per-model bootstrap intervals, number audit |
| `scripts/`, `deploy/` | Windows run scripts; a prototype service that was never run end to end |

`TRACEABILITY.md` maps each table and figure to its result file and script.

## Not included

Images, metadata tables, model weights and third-party code. Obtain the data from their owners under their own
licences: HAM10000 and the ISIC 2018 Task 3 release, PAD-UFES-20, and the ISIC 2024 (SLICE-3D) training data.
VMamba needs the authors' repository under `third_party/VMamba` and their checkpoints under `weights/vmamba`.

## Running

Put the raw data under `data/raw/`, then run from `src/`:

```
python prepare_data.py --sets ham isic_val isic_test pad
python prepare_data.py --sets pad_split
python run_all.py
python analyze.py
```

The remaining experiments each have their own script (see `TRACEABILITY.md`).

## Limits of reproducibility

- The code was not under version control while the results were produced.
- The scripts that first wrote `analysis/per_model_ci.txt` and `results/ablation_imbalance.csv` were not kept.
  `src/recheck_extras.py` was written afterwards and reproduces both from the stored logits.
- The Vim re-implementation on stock `mamba_ssm` kernels has no stored numerical identity test.
- Training used Windows, Python 3.11 and a single NVIDIA L40S. `scripts/` contains machine-specific paths.

## Licence

The code is released under the MIT licence (`LICENSE`). It does not cover the datasets, third-party code or
pretrained weights, which keep their own licences and terms.
