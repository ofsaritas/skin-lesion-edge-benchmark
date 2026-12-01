# Analysis pre-registration

Written 2026-10-12, after the data split was frozen and before any test-set result was inspected.
Only the HAM10000 validation split is used for model/LR/temperature/threshold selection.

## Data
- Internal: HAM10000 (ISIC 2018 Task 3 training set), lesion-level StratifiedGroupKFold (20 folds, seed 2026): 3 folds test, 3 val, 14 train (70/15/15; 5,229 / 1,122 / 1,119 lesions).
- Official benchmark: ISIC 2018 Task 3 validation (193) and test (1,512).
- External smartphone: PAD-UFES-20 (2,298 images). Label map MEL→MEL, NEV→NV, BCC→BCC, ACK/SCC→AKIEC, SEK→BKL.
- External (if obtained): Derm7pt clinical + dermoscopic pairs; DDI (Fitzpatrick-stratified, binary malignant only).

## Primary endpoint
Balanced accuracy (mean per-class recall) on the internal HAM10000 test split, averaged over 5 seeds.

## Secondary endpoints
Macro-F1, macro one-vs-rest AUC, melanoma sensitivity at the threshold giving 80% / 90% specificity on the validation split, malignant-vs-benign AUC (score = P(MEL)+P(BCC)+P(AKIEC)), ECE (15 bins) and Brier score after temperature scaling fitted on validation.

## Hypotheses and margins (fixed now)
- **H1 (family equivalence at matched size).** Within each size tier, the SSM model's balanced accuracy is equivalent to the best non-SSM model of that tier within ±2.0 percentage points (TOST via paired bootstrap 95% CI of the difference, seed-averaged, 2,000 resamples).
- **H2 (edge sufficiency).** INT8 MobileNetV3-L is non-inferior to the best model overall in melanoma sensitivity at 80% validation-specificity with a margin of 5.0 points (lower 95% CI bound of the difference > −5.0), while its per-inference cost is ≥10× lower.
- **H3 (cascade).** An uncertainty-gated edge→cloud cascade (operating point chosen on validation) reaches within 1.0 point of the cloud model's balanced accuracy while referring ≤30% of cases, and is non-inferior in melanoma sensitivity (margin 2.0 points).

## Amendment 1 (2026-10-13, before any test-set result was inspected)
After the seed-0 LR grid {3e-5, 1e-4, 3e-4, 1e-3}, seven of twelve models had their best *validation* score on a grid edge (MobileNetV3-L and EfficientNet-B0 at 1e-3; SwinV2-L, Vim-Ti, SwinV2-T, VMamba-T, MambaOut-T at 3e-5). To avoid handicapping models whose optimum lies outside the grid, one rule is applied to every model: while the best validation LR is on the edge of the explored values, one half-decade step is added in that direction (ladder 3e-6 … 1e-2, at most two extensions). Seeds 1-4 use the LR chosen after extension. This changes the hyper-parameter budget from exactly 4 to 4-6 LRs per model; the number of LRs tried is reported per model.

## Amendment 2 (2026-10-13, written after the primary results in Sections H1/H2 were known, before any of the experiments below was run)
Because the primary comparison showed (i) a large edge-model deficit, (ii) temperature scaling failing under inverse-frequency loss weighting and (iii) collapse on smartphone images, we add a method, *SafeCascade*, and two secondary experiments. These are **secondary/exploratory**; all their settings are fixed here before running them.

1. **Cloud-to-edge distillation (KD).** Students MobileNetV3-L and EfficientNet-B0, teacher = cloud model chosen on validation (SwinV2-L, seed-matched checkpoint, frozen). Loss = 0.5 · weighted-CE + 0.5 · T² · KL(student_T ‖ teacher_T), T = 2, same recipe and each student's chosen LR, 5 seeds. No tuning of KD settings.
2. **Prior-corrected calibration.** Add log training prior to logits (undoing inverse-frequency weighting), then temperature scaling on validation.
3. **Conformal malignancy gate.** Edge keeps a case only if P_edge(malignant) < λ (and the uncertainty gate passes). λ is chosen on the validation split by conformal risk control (Angelopoulos et al.) for the loss "malignant case kept at the edge", calibrated on validation malignant cases, at α ∈ {0.02, 0.05, 0.10}: λ̂ = sup{λ : (n R̂(λ) + 1)/(n + 1) ≤ α}. Endpoint: realised edge-miss rate among malignant test cases (target ≤ α), referral rate, system balanced accuracy and melanoma sensitivity.
4. **Acquisition-shift gate.** Energy score of the edge model; threshold at 95% of validation (dermoscopic) cases kept; flagged cases are referred/re-acquisition requested. Endpoint: AUROC and flag rate HAM10000 test vs PAD-UFES-20.
5. **Smartphone adaptation (PAD fine-tuning).** PAD-UFES-20 split by patient (60/20/20, seed 2026). Starting from each HAM-trained seed checkpoint (seeds 0-2) of MobileNetV3-L, ConvNeXt-T, VMamba-T, SwinV2-T, fine-tune on {10, 25, 50, 100}% of PAD-train with 1:1 HAM-train replay, LR = chosen LR / 3, 20 epochs, early stopping on PAD-val balanced accuracy. Endpoints: PAD-test balanced accuracy (data-efficiency curve) and HAM10000 test balanced accuracy (forgetting).

## Amendment 3 (2026-10-14, before any DermGate-Lite experiment was run; supersedes the SafeCascade KD/PAD items of Amendment 2, which were never run)
Motivated by the primary results and a literature review (RAPOR_YONTEM_ANALIZI.md), we add **DermGate-Lite** and modern edge baselines. All settings below are fixed now.

**New edge baselines** (same recipe, LR grid + boundary rule, 5 seeds): RepViT-M0.9, MobileOne-S1, MobileNetV4-conv-small, StarNet-S2, FasterNet-T0 (ImageNet-1K weights). The DermGate backbone is the baseline with the best seed-0 *validation* balanced accuracy.

**DermGate-Lite**: backbone final feature map (7×7) → 1×1 projection to d = 128 → DGX blocks (L = 2): 4-direction cross-scan; partial (¼ channels) depthwise conv1d with parallel dilation branches {1,2,4,8} (k = 3) fused into one kernel for inference; pointwise; tanh(U₁)⊙σ(U₂); output Z + α⊙m⊙out with α zero-initialised (per channel) and m = σ(g(metadata)) (m = 1 without metadata); LayerNorm. Metadata (age, sex, anatomical site; missing values have learned embeddings) → FT-style feature tokenizer → tokens.

**Staged training** (primary DermGate protocol): S0 fixed-batch warm-up (new modules only, backbone frozen, 100 steps on one fixed batch of 64); S1 image branch (backbone + DGX, weighted CE + KD from seed-matched SwinV2-L, T = 2, α_KD = 0.5); S2 metadata branch alone; S3 fusion layer + classifier only, S1/S2 encoders frozen; S5 smartphone stage (below).

**Ablations (5 seeds each, HAM10000 internal test primary endpoint = balanced accuracy):** V1 +DGX (non-causal); V2 +DGX causal one-direction (the user's original block); V3 +DGX+SSM branch; V4 +DGX+KD; V5 full staged (S0–S3); V6 same architecture trained jointly end-to-end; V7 = V5 without S0 warm-up; V8 late-concatenation metadata fusion (staged).

**Smartphone stage (PAD-UFES-20 patient split 60/20/20):** everything frozen; train only the perceptually bounded input adapter x' = x + α·JND(x)·tanh(h_θ(x)) (h_θ: 3-layer conv, 16 channels; JND = luminance-adaptation/texture-masking model) with α ∈ {1 (strict), 8 (relaxed)}; compared with (i) no adaptation and (ii) unfreezing the fusion layer only. 3 seeds. Endpoints: PAD-test balanced accuracy, HAM-test balanced accuracy (adapter bypassed for dermoscopic input, as acquisition type is known from DICOM/FHIR metadata).

**Hypotheses (secondary):** H4: V5 is non-inferior to SwinV2-L (cloud) on HAM-test balanced accuracy with margin 3 points while single-thread CPU latency ≤ 30 ms. H5: V5 > V6 (staged better than joint), paired bootstrap. H6: strict JND adapter improves PAD-test balanced accuracy over no adaptation without changing HAM-test performance.

## Amendment 4 (2026-10-15, after interim seed-0/1 DermGate results were seen)
Interim results (2 of 5 seeds) showed DermGate V1–V8 *below* their own backbone (RepViT-M0.9, HAM-test bacc 0.727 vs ≈0.67). Training logs show the cause: the newly initialised modules (projection, DGX, heads) were optimised with the backbone's selected LR (3e-5) and remained under-trained (first-epoch validation bacc 0.14 vs 0.58 for the backbone alone). The original Amendment-3 run is completed unchanged and reported as the first attempt. A corrected run ("dermgate2") repeats all Amendment-3 experiments identically except that new modules get their own learning rate `lr_new`, chosen on the **validation** split only from {3e-4, 1e-3, 3e-3} using V1 seed 0; the backbone keeps its selected LR. Because this correction was decided after interim test results were visible, all dermgate2 results are labelled post hoc/exploratory in the paper.

## Statistics
Paired bootstrap over test images (2,000 resamples) on seed-averaged metrics; DeLong test for melanoma AUC on seed-averaged probabilities; Holm correction across pairwise family comparisons. Negative results are reported as such.
