# Chest X-ray Report Retrieval with BiomedCLIP

**Zhou Yiu Tak · COMP4471**

## Abstract

We study whether frontal and lateral chest X-rays from the same study can retrieve an existing report with similar clinical findings. We adapt frozen BiomedCLIP by training a single linear projection with soft targets that combine report semantics and agreement on 13 findings. On 507 IU X-Ray test studies, our final model improved clinical agreement from 0.2470 for frozen dual-view BiomedCLIP to 0.4532. We then independently trained eight unequal frontal–lateral weightings and tested a nonlinear residual connection. Several variants improved an individual measure, including RadGraph ER F1 or the diversity of top-ranked reports. The original equal-weight Final D retained the best clinical agreement and preserved the most positive findings.

## 1. Problem and method

Given two views of the same chest study, the system ranks existing reports from a reference collection. The retrieved reports are intended as examples for clinicians reviewing a case. Similar wording can hide a clinically important disagreement. For example, *no pleural effusion* and *small pleural effusion* refer to the same finding but disagree on whether it is present.

We follow the general image-to-report retrieval setup of CXR-RePaiR and use the pretrained BiomedCLIP image and text encoders. Each view is encoded separately with shared, frozen weights. Final D averages the frontal and lateral 512-dimensional embeddings, normalizes the average, and applies a trainable, bias-free 512 × 512 linear projection $W$. The projected vector is normalized and compared by cosine similarity with precomputed vectors for candidate reports' Findings and Impression sections. [Endo et al., 2021](https://proceedings.mlr.press/v158/endo21a.html) · [Zhang et al., 2025](https://pubmed.ncbi.nlm.nih.gov/42932457/)

For each training study, the original report provides supervision for ranking other eligible reports. We combine a semantic distribution with a distribution that also rewards agreement on explicit positive and negative findings and penalizes reversals. CheXbert supplies the 13 finding labels. Cross-entropy matches the model's predicted distribution to those fixed soft targets. AdamW updates $W$, while both BiomedCLIP encoders stay frozen. [CheXbert](https://aclanthology.org/2020.emnlp-main.117/) · [Training notebook](Chest_Xray_Retrieval_Clinical_Training.ipynb)

## 2. Data and evaluation

The IU X-Ray cohort includes 2,362 training studies, 507 validation studies and 507 test studies. A uses the frozen frontal encoder, B adds a trained clinical projection to the frontal features, C uses frozen dual-view mean fusion, and D adds the trained clinical projection to the dual-view features. We reuse the locked A–D test results and score the new variants on the same 507 queries and report gallery. [IU X-Ray dataset](https://pmc.ncbi.nlm.nih.gov/articles/PMC5009925/) · [Original A–D evaluation](architecture_training_20261120/FINAL_REPORT_RESULTS.md)

The primary score averages positive and explicit-negative preservation rates and subtracts the average of the two explicit reversal rates. Positive preservation measures how many automatically labeled positive findings in the reference reports remain positive in the retrieved reports. RadGraph ER F1 checks clinical entities, assertion status and relation presence. BERTScore F1 measures contextual text similarity. These scores compare the first eligible retrieved report with the reference after excluding same-group and identical-text candidates. UID Recall@5 uses the full gallery and checks for the exact study report. We also report the fraction of queries for which the single most frequently retrieved report ranked first. [RadGraph](https://arxiv.org/abs/2106.14463) · [BERTScore](https://arxiv.org/abs/1904.09675)

## 3. Model variants

| Experiment | Settings |
| --- | --- |
| **Fixed fusion ratios** | Tested frontal:lateral weights of **1:9, 2:8, 3:7, 4:6, 6:4, 7:3, 8:2 and 9:1**. Each ratio had its own independently trained projection $W$. |
| **Matched 5:5 refit** | Independently retrained the same architecture as Final D under the new sweep's training and selection protocol. |
| **Residual connection** | Used 5:5 input fusion. Given the normalized projected vector $z$, the model outputs $\mathrm{normalize}(z + 0.5\,U\,\mathrm{GELU}(Vz))$. We tested hidden widths of 64 and 128, initialized $U$ to zero, and trained the residual branch jointly with $W$. |

The ratios shared four candidate learning-rate and weight-decay settings. For the residual model, we evaluated those settings at both hidden widths. We chose hyperparameters and checkpoints using mean clinical agreement across three grouped folds within TRAIN. Eight of the ten configurations reached the initial 1,800-step search boundary, so we extended the two best settings for each configuration and checked up to 4,800 steps. We then refit each selected configuration on all training studies with four seeds. The selected residual model used width 128 and 2,600 steps. The 1:9 variant and the matched 5:5 refit reached the extended step boundary. [Selected settings and all validation results](experiments/fusion_residual/RESULTS.md)

The eight unequal ratios were compared on validation using their four-seed mean, which selected **8:2** (0.4810). The matched 5:5 refit reached 0.4600, the residual model reached 0.4625, and the original Final D checkpoint scored 0.5084. Seed 42 was fixed in advance for the new test comparisons. The two nominated test comparisons were 8:2 and the residual model against the original D. Validation results by seed (`outputs/dual_view_retrieval/runs/fusion_residual_extended_20261130/val_all.csv`)

## 4. Test results

| Model | Clinical agreement ↑ | Positive preservation ↑ | RadGraph ER F1 ↑ | BERTScore F1 ↑ | UID Recall@5 ↑ | Most frequent Top-1 share ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Frozen frontal | 0.2708 | 14.11% | 0.2756 | 0.8948 | **4.14%** | 22.88% |
| B · Frontal + trained projection | 0.4058 | 28.63% | 0.3073 | 0.9031 | 3.35% | 55.62% |
| C · Frozen dual view | 0.2470 | 10.08% | 0.2445 | 0.8879 | 1.97% | **21.70%** |
| **D · Original Final D** | **0.4532** | **32.26%** | 0.3101 | 0.9016 | 3.35% | 39.25% |
| 1:9 | 0.3807 | 22.18% | 0.2876 | 0.8989 | 3.16% | 28.01% |
| 2:8 | 0.3829 | 22.98% | 0.3093 | 0.9036 | 2.56% | 41.62% |
| 3:7 | 0.3854 | 23.79% | 0.3119 | **0.9037** | 2.56% | 43.00% |
| 4:6 | 0.3929 | 24.60% | 0.3077 | 0.9027 | 2.56% | 39.84% |
| 5:5 · Matched refit | 0.3988 | 25.00% | 0.3038 | 0.8998 | 2.96% | 33.73% |
| 6:4 | 0.4130 | 27.02% | 0.3036 | 0.9019 | 2.96% | 33.73% |
| 7:3 | 0.3962 | 26.21% | 0.3028 | 0.9013 | 2.96% | 31.95% |
| 8:2 · Validation nominee | 0.4092 | 27.82% | **0.3124** | 0.9032 | 2.96% | 47.93% |
| 9:1 | 0.4057 | 27.02% | 0.3121 | 0.9029 | 2.96% | 47.14% |
| 5:5 · Residual | 0.4029 | 27.42% | 0.3111 | 0.9023 | 2.96% | 43.20% |

**Table 1.** Retrospective comparison on the shared IU X-Ray test cohort. New rows use the prespecified seed-42 checkpoint. Bold values indicate the best observed value in each metric. Full test table (`outputs/dual_view_retrieval/runs/fusion_residual_extended_20261130/test_all.csv`)

![Test comparison for the original ABCD models, independent fusion ratios and residual variant](experiments/fusion_residual/Fusion_Residual_TEST.png)

### 4.1 Unequal fusion weights

The **8:2** version raised RadGraph ER F1 from 0.3101 to 0.3124 and BERTScore F1 from 0.9016 to 0.9032 relative to Final D. The paired 95% interval for the RadGraph increase of 0.0023 was [−0.0042, +0.0087]. Its positive preservation fell from 32.26% to 27.82%, and the most frequent report's Top-1 share rose from 39.25% to 47.93%. Clinical agreement fell by **0.0440**, with a paired 97.5% interval of **[−0.0832, −0.0067]**. Paired differences (`outputs/dual_view_retrieval/runs/fusion_residual_extended_20261130/test_paired.json`)

The **6:4** version had the highest observed test clinical score among the eight unequal ratios at 0.4130 and reduced the most frequent Top-1 share to 33.73%, a reduction of 5.52 percentage points relative to D. Its clinical difference relative to the matched 5:5 refit was +0.0142 (paired 95% interval [−0.0172, +0.0457]). Because 6:4 was identified from the test table, this comparison is descriptive. [Experiment results](experiments/fusion_residual/RESULTS.md)

### 4.2 Residual connection

The residual version scored 0.4029 on clinical agreement, an increase of 0.0041 over the matched 5:5 refit (paired 95% interval [−0.0249, +0.0329]). Relative to the original Final D, it increased RadGraph ER F1 by 0.0010, with a paired 95% interval of [−0.0042, +0.0063]. Clinical agreement fell by **0.0503**, with a paired 97.5% interval of **[−0.0989, −0.0059]**. Positive preservation dropped by 4.84 percentage points, and the most frequent Top-1 share rose by 3.94 points. The 97.5% intervals account for evaluating two nominated clinical comparisons against D. Paired differences (`outputs/dual_view_retrieval/runs/fusion_residual_extended_20261130/test_paired.json`)

## 5. Discussion and limitations

Final D improved clinical agreement by 0.2062 over frozen dual-view C (paired 95% interval [+0.1513, +0.2599]). Unequal fusion and residual learning improved individual metrics, but their gains came with trade-offs. The original Final D achieved the highest clinical agreement and positive preservation across the evaluated configurations. We therefore retained equal frontal–lateral fusion with a single trained projection as our final model. [Original comparison and uncertainty](architecture_training_20261120/FINAL_REPORT_RESULTS.md)

Final D preserved 32.26% of automatically labeled positive findings and inverted 16.94% of the reference-positive events to explicit negatives. One report ranked first for 39.25% of queries. These results reflect automatic report comparisons in a single IU X-Ray cohort, with study-based grouping used as a patient proxy. Patient-level independence and performance on an external cohort remain open questions. The test cohort had been used in earlier project reporting, and the new comparisons used configurations locked before the test run. The paired intervals describe query-group uncertainty for this fixed gallery, while the four-seed validation results describe training variability. [Evaluation protocol and limitations](experiments/fusion_residual/RESULTS.md)

## Reproducibility

- [Training and model selection code](experiments/fusion_residual/train.py)
- Locked experiment protocol (`outputs/dual_view_retrieval/runs/fusion_residual_extended_20261130/protocol.json`)
- Scores at all training-fold checkpoints (`outputs/dual_view_retrieval/runs/fusion_residual_extended_20261130/inner_folds.csv`)
- [Preset test evaluation](experiments/fusion_residual/test_eval.py)
