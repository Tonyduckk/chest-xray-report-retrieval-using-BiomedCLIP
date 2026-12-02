# Penalty for reports that score highly across training images

Experiment `hub_penalty` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Estimate the general attraction of each candidate across TRAIN images and subtract a corresponding background score.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | hub_penalty |
| id | hub_penalty_1 |
| hub | 0.12 |
| k | 16 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| hub_penalty_1 | hub=0.12, k=16 | 250 | 0.4045 | 26.0% | 0.9534 | 31.3% |
| hub_penalty_1 | hub=0.12, k=16 | 550 | 0.4348 | 29.8% | 0.9533 | 30.1% |
| hub_penalty_1 | hub=0.12, k=16 | 950 | 0.4397 | 29.4% | 0.9537 | 35.1% |
| hub_penalty_2 | hub=0.32, k=16 | 250 | 0.4108 | 27.5% | 0.9524 | 27.6% |
| hub_penalty_2 | hub=0.32, k=16 | 550 | 0.4342 | 31.7% | 0.9522 | 22.0% |
| hub_penalty_2 | hub=0.32, k=16 | 950 | 0.4370 | 31.8% | 0.9522 | 25.4% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4808 | 31.7% | 83.6% | 0.3068 | 0.9036 | 39.8% | 4.3% |
| 43 | 0.4607 | 27.8% | 83.7% | 0.3078 | 0.9031 | 22.9% | 4.3% |
| 44 | 0.4781 | 31.3% | 82.5% | 0.3004 | 0.9019 | 28.6% | 4.5% |
| 45 | 0.4763 | 30.0% | 83.7% | 0.3032 | 0.9026 | 40.6% | 4.1% |

Clinical agreement across four seeds is **0.4740 ± 0.0090** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/hub_penalty`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/hub_penalty__42_report_scores.csv`)

## Comparison with the original checkpoint held fixed

| Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- |
| 0.4846 | 30.4% | 83.0% | 0.3069 | 0.9022 | 18.9% |

The exploratory difference in clinical agreement against Final D is -0.0238 (paired 95% CI [-0.0461, -0.0048]).
