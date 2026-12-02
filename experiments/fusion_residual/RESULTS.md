# Dual-view fusion weights and residual connections

2026-11-30

## Findings

Final D leads the TEST comparison in clinical agreement and positive preservation. The two VAL-nominated variants produce small RadGraph ER gains, with lower positive preservation, greater top-1 concentration, and lower clinical agreement.

**8:2** achieved TEST clinical agreement of **0.4092**, a difference of **-0.0440** from Final D. Paired 95% CI [-0.0789, -0.0103]. The 97.5% interval for comparing two candidates is [-0.0832, -0.0067]. RadGraph ER changed by +0.0023. Positive preservation changed by -4.44 percentage points, and the most frequent top-1 share changed by +8.68 percentage points.

**5:5 + residual** achieved TEST clinical agreement of **0.4029**, a difference of **-0.0503** from Final D. Paired 95% CI [-0.0924, -0.0104]. The 97.5% interval for comparing two candidates is [-0.0989, -0.0059]. RadGraph ER changed by +0.0010. Positive preservation changed by -4.84 percentage points, and the most frequent top-1 share changed by +3.94 percentage points.

Compared with matched 5:5 retraining, mean four-seed VAL clinical agreement changed by **+0.0210** for the selected ratio and **+0.0024** for the residual variant. Of the two candidates, 8:2 has higher TEST positive preservation, with a difference of **-4.44 percentage points** from Final D.

**D · Final Model D** has the highest clinical agreement in the full TEST table. Among the eight unequal fusion weights, **6:4** has the highest TEST point estimate at **0.4130**. The difference from matched 5:5 retraining is +0.0142, with 95% CI [-0.0172, +0.0457]. This ranking describes TEST performance after the candidate was selected on VAL.

![IU X-Ray TEST comparison](Fusion_Residual_TEST.png)

## Design and training budget

Use Final D as the primary control. A is frozen frontal, B adds a trained clinical projection to frontal features, C is frozen dual-view averaging, and D adds the original clinical projection. Matched 5:5 retraining offers a control for retraining variability.

Ratios state frontal and lateral weights in that order. The eight unequal settings are 1:9, 2:8, 3:7, 4:6, 6:4, 7:3, 8:2, and 9:1. Each setting trains its own identity-initialized projection. The same frozen BiomedCLIP encoder processes the two radiographs separately. The weighted mean is L2-normalized, projected through bias-free 512 × 512 W, then normalized again. Cosine scores rank the precomputed candidate report vectors.

The residual variant uses 5:5 fusion. Let z be the normalized output of W. Compute L2(z + 0.5 × U(GELU(Vz))). W starts at the identity and U starts at zero, so the initial ranking matches the equally initialized 5:5 linear model. W and the residual branch train together. Hidden widths are 64 and 128. The selected bias-free branch of width 128 adds 131,072 parameters to the 262,144-parameter linear projection. Both BiomedCLIP encoders remain frozen.

Use the original clinical soft-target cross-entropy, combining report semantics and explicit agreement across 13 labels. Each ratio searches four AdamW learning-rate and decay settings. The residual searches the same four settings at each width. Three-fold TRAIN selection first evaluates steps 350, 700, 950, 1350, 1800. Eight models reached their first-stage highest mean at 1,800 updates. The second stage extends the two leading settings per model and adds steps 2600, 3600, 4800. Combine both stages to choose by mean fold clinical agreement, then train on all 2,362 TRAIN studies using four fixed seeds.

The search completed 132 initial fold runs, 60 extended fold runs, 840 fold checkpoints, and 40 full-data training runs. The selected full-data budgets range from 350 to 4800 updates. The best three-fold mean for 5:5 matched retraining, 1:9 occurred at the maximum training budget. Longer training could change these results.

| Model | Learning rate | Weight decay | Residual width | Selected step | TRAIN fold clinical agreement |
| --- | --- | --- | --- | --- | --- |
| 1:9 | 0.000299239 | 2.06953e-05 | — | 4800 | 0.4139 |
| 2:8 | 0.000299239 | 2.06953e-05 | — | 1800 | 0.4256 |
| 3:7 | 0.000299239 | 2.06953e-05 | — | 1800 | 0.4409 |
| 4:6 | 0.000299239 | 2.06953e-05 | — | 1800 | 0.4447 |
| 5:5 matched retraining | 0.000299239 | 2.06953e-05 | — | 4800 | 0.4531 |
| 6:4 | 0.000299239 | 2.06953e-05 | — | 1800 | 0.4590 |
| 7:3 | 0.000299239 | 2.06953e-05 | — | 1800 | 0.4602 |
| 8:2 | 0.000299239 | 2.06953e-05 | — | 350 | 0.4620 |
| 9:1 | 0.000299239 | 2.06953e-05 | — | 350 | 0.4612 |
| 5:5 + residual | 0.00012033 | 6.46202e-05 | 128 | 2600 | 0.4537 |

## Validation results

VAL uses 507 studies. The mean over four training seeds and the sample standard deviation summarize training variability. Original D uses one previously frozen checkpoint.

| Model | Clinical agreement ↑ | RadGraph ER ↑ | BERTScore F1 ↑ | Positive preservation ↑ | Most frequent top-1 share ↓ |
| --- | --- | --- | --- | --- | --- |
| D · Final Model D | 0.5084 | 0.3131 | 0.9035 | 33.04% | 22.09% |
| 1:9 | 0.4073 ± 0.0023 | 0.3037 | 0.9004 | 22.39% | 24.11% |
| 2:8 | 0.4181 ± 0.0310 | 0.3030 | 0.9014 | 24.57% | 20.66% |
| 3:7 | 0.4416 ± 0.0337 | 0.3051 | 0.9018 | 26.85% | 20.71% |
| 4:6 | 0.4585 ± 0.0203 | 0.3048 | 0.9020 | 29.57% | 21.75% |
| 5:5 matched retraining | 0.4600 ± 0.0038 | 0.3071 | 0.9019 | 29.46% | 24.01% |
| 6:4 | 0.4673 ± 0.0112 | 0.3060 | 0.9023 | 31.63% | 22.49% |
| 7:3 | 0.4576 ± 0.0064 | 0.3051 | 0.9022 | 31.20% | 22.29% |
| 8:2 | 0.4810 ± 0.0094 | 0.3038 | 0.9029 | 31.63% | 31.61% |
| 9:1 | 0.4741 ± 0.0108 | 0.3024 | 0.9028 | 31.20% | 32.79% |
| 5:5 + residual | 0.4625 ± 0.0035 | 0.3050 | 0.9020 | 30.65% | 27.22% |

Among the eight unequal ratios, VAL nominates **8:2** using the four-seed mean clinical score, with RadGraph ER as the tiebreaker. The residual is a separate candidate. All new TEST results use the preselected seed 42.

## Model comparison on the same TEST split

Every row uses the historical 507 IU X-Ray TEST studies and the same candidate gallery. Top-1 content metrics exclude same-group and identical-text reports. UID Recall@5 uses the full gallery.

| Model | Clinical agreement ↑ | Positive preservation ↑ | RadGraph ER ↑ | BERTScore F1 ↑ | Most frequent top-1 share ↓ | UID Recall@5 ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| A · Frozen frontal | 0.2708 | 14.11% | 0.2756 | 0.8948 | 22.88% | 4.14% |
| B · Frontal + clinical projection | 0.4058 | 28.63% | 0.3073 | 0.9031 | 55.62% | 3.35% |
| C · Frozen dual view | 0.2470 | 10.08% | 0.2445 | 0.8879 | 21.70% | 1.97% |
| D · Final Model D | 0.4532 | 32.26% | 0.3101 | 0.9016 | 39.25% | 3.35% |
| 1:9 | 0.3807 | 22.18% | 0.2876 | 0.8989 | 28.01% | 3.16% |
| 2:8 | 0.3829 | 22.98% | 0.3093 | 0.9036 | 41.62% | 2.56% |
| 3:7 | 0.3854 | 23.79% | 0.3119 | 0.9037 | 43.00% | 2.56% |
| 4:6 | 0.3929 | 24.60% | 0.3077 | 0.9027 | 39.84% | 2.56% |
| 5:5 matched retraining | 0.3988 | 25.00% | 0.3038 | 0.8998 | 33.73% | 2.96% |
| 6:4 | 0.4130 | 27.02% | 0.3036 | 0.9019 | 33.73% | 2.96% |
| 7:3 | 0.3962 | 26.21% | 0.3028 | 0.9013 | 31.95% | 2.96% |
| 8:2 | 0.4092 | 27.82% | 0.3124 | 0.9032 | 47.93% | 2.96% |
| 9:1 | 0.4057 | 27.02% | 0.3121 | 0.9029 | 47.14% | 2.96% |
| 5:5 + residual | 0.4029 | 27.42% | 0.3111 | 0.9023 | 43.20% | 2.96% |

### Explicitly positive and negative findings

Clinical agreement averages positive and explicit-negative preservation and subtracts the mean of the two explicit reversal rates. These rates use automatic report labels. The most frequent top-1 share is the fraction of queries returning the single most frequently ranked report.

| Model | Positive preservation ↑ | Explicit-negative preservation ↑ | Positive → explicit negative ↓ | Explicit negative → positive ↓ |
| --- | --- | --- | --- | --- |
| A · Frozen frontal | 14.11% | 70.55% | 27.82% | 2.68% |
| B · Frontal + clinical projection | 28.63% | 75.84% | 20.16% | 3.14% |
| C · Frozen dual view | 10.08% | 64.90% | 24.60% | 0.99% |
| D · Final Model D | 32.26% | 78.70% | 16.94% | 3.38% |
| 1:9 | 22.18% | 78.35% | 22.18% | 2.21% |
| 2:8 | 22.98% | 80.73% | 25.81% | 1.34% |
| 3:7 | 23.79% | 80.38% | 25.40% | 1.69% |
| 4:6 | 24.60% | 79.74% | 23.79% | 1.98% |
| 5:5 matched retraining | 25.00% | 78.29% | 20.97% | 2.56% |
| 6:4 | 27.02% | 78.99% | 20.97% | 2.44% |
| 7:3 | 26.21% | 78.75% | 22.98% | 2.74% |
| 8:2 | 27.82% | 79.10% | 22.98% | 2.10% |
| 9:1 | 27.02% | 78.58% | 22.18% | 2.27% |
| 5:5 + residual | 27.42% | 80.03% | 24.19% | 2.68% |

### Paired differences

Subtract the control score from the candidate score on the same cases. The paired bootstrap resamples study groups with fixed weights and gallery. pp denotes percentage points.

| Candidate | Control | Metric | Paired difference | 95% CI |
| --- | --- | --- | --- | --- |
| 8:2 | D · Final Model D | Clinical agreement | -0.0440 | [-0.0789, -0.0103] |
| 8:2 | D · Final Model D | Positive preservation | -4.44 pp | [-8.57 pp, -0.41 pp] |
| 8:2 | D · Final Model D | Positive → explicit negative | +6.05 pp | [+2.40 pp, +9.88 pp] |
| 8:2 | D · Final Model D | Explicit negative → positive | -1.28 pp | [-2.00 pp, -0.65 pp] |
| 8:2 | D · Final Model D | RadGraph ER | +0.0023 | [-0.0042, +0.0087] |
| 8:2 | D · Final Model D | BERTScore F1 | +0.0016 | [+0.0007, +0.0024] |
| 8:2 | D · Final Model D | Most frequent top-1 share | +8.68 pp | [+5.72 pp, +11.64 pp] |
| 8:2 | 5:5 matched retraining | Clinical agreement | +0.0104 | [-0.0288, +0.0514] |
| 8:2 | 5:5 matched retraining | Positive preservation | +2.82 pp | [-2.17 pp, +7.94 pp] |
| 8:2 | 5:5 matched retraining | Positive → explicit negative | +2.02 pp | [-2.51 pp, +6.67 pp] |
| 8:2 | 5:5 matched retraining | Explicit negative → positive | -0.47 pp | [-1.11 pp, +0.12 pp] |
| 8:2 | 5:5 matched retraining | RadGraph ER | +0.0087 | [+0.0007, +0.0165] |
| 8:2 | 5:5 matched retraining | BERTScore F1 | +0.0034 | [+0.0022, +0.0045] |
| 8:2 | 5:5 matched retraining | Most frequent top-1 share | +14.20 pp | [+10.65 pp, +17.75 pp] |
| 5:5 + residual | D · Final Model D | Clinical agreement | -0.0503 | [-0.0924, -0.0104] |
| 5:5 + residual | D · Final Model D | Positive preservation | -4.84 pp | [-9.41 pp, -0.43 pp] |
| 5:5 + residual | D · Final Model D | Positive → explicit negative | +7.26 pp | [+2.91 pp, +11.96 pp] |
| 5:5 + residual | D · Final Model D | Explicit negative → positive | -0.70 pp | [-1.40 pp, -0.06 pp] |
| 5:5 + residual | D · Final Model D | RadGraph ER | +0.0010 | [-0.0042, +0.0063] |
| 5:5 + residual | D · Final Model D | BERTScore F1 | +0.0007 | [-0.0001, +0.0015] |
| 5:5 + residual | D · Final Model D | Most frequent top-1 share | +3.94 pp | [+0.99 pp, +6.71 pp] |
| 5:5 + residual | 5:5 matched retraining | Clinical agreement | +0.0041 | [-0.0249, +0.0329] |
| 5:5 + residual | 5:5 matched retraining | Positive preservation | +2.42 pp | [-1.24 pp, +6.31 pp] |
| 5:5 + residual | 5:5 matched retraining | Positive → explicit negative | +3.23 pp | [+0.00 pp, +6.80 pp] |
| 5:5 + residual | 5:5 matched retraining | Explicit negative → positive | +0.12 pp | [-0.46 pp, +0.68 pp] |
| 5:5 + residual | 5:5 matched retraining | RadGraph ER | +0.0074 | [+0.0008, +0.0140] |
| 5:5 + residual | 5:5 matched retraining | BERTScore F1 | +0.0025 | [+0.0016, +0.0034] |
| 5:5 + residual | 5:5 matched retraining | Most frequent top-1 share | +9.47 pp | [+6.31 pp, +12.43 pp] |

## Scope

TEST informed earlier project reporting and is a locked retrospective comparison here. The four-seed VAL variation and the paired TEST intervals capture different sources of variability. Clinical agreement uses automatic labels, with RadGraph and BERTScore as complementary metrics. Study groups stand in for patient identity. The results apply to this IU X-Ray cohort and gallery. Laterality, severity, and external performance require separate evaluation.

[Original A/B/C/D TEST results](../../architecture_training_20261120/FINAL_REPORT_RESULTS.md) · Local locked protocol (`outputs/dual_view_retrieval/runs/fusion_residual_extended_20261130/protocol.json`) · Local three-fold search results (`outputs/dual_view_retrieval/runs/fusion_residual_extended_20261130/inner_folds.csv`) · Local training curves (`outputs/dual_view_retrieval/runs/fusion_residual_extended_20261130/full_fit_losses.csv`) · Local per-seed VAL results (`outputs/dual_view_retrieval/runs/fusion_residual_extended_20261130/val_all.csv`) · Local full TEST results (`outputs/dual_view_retrieval/runs/fusion_residual_extended_20261130/test_all.csv`) · Local paired comparison (`outputs/dual_view_retrieval/runs/fusion_residual_extended_20261130/test_paired.json`)

## Reproduction

From the repository root with the project Conda environment active, run:

```text
python experiments/fusion_residual/train.py all
python experiments/fusion_residual/test_eval.py
python experiments/fusion_residual/report.py
```
