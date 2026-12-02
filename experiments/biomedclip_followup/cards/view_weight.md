# Unequal frontal and lateral fusion

Experiment `view_weight` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Use a fixed weighted average of the two unit vectors, normalize it, and train W. The frontal setting is the weight of the frontal view.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | view_weight |
| id | view_weight_2 |
| frontal | 0.72 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| view_weight_1 | frontal=0.3 | 250 | 0.3735 | 21.8% | 0.9533 | 35.0% |
| view_weight_1 | frontal=0.3 | 550 | 0.4134 | 26.2% | 0.9538 | 33.9% |
| view_weight_1 | frontal=0.3 | 950 | 0.4218 | 25.9% | 0.9543 | 36.4% |
| view_weight_2 | frontal=0.72 | 250 | 0.4081 | 27.1% | 0.9535 | 31.2% |
| view_weight_2 | frontal=0.72 | 550 | 0.4415 | 29.6% | 0.9541 | 34.0% |
| view_weight_2 | frontal=0.72 | 950 | 0.4443 | 29.8% | 0.9542 | 39.6% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4748 | 32.6% | 84.0% | 0.3091 | 0.9045 | 44.4% | 4.3% |
| 43 | 0.4804 | 31.3% | 84.5% | 0.3123 | 0.9045 | 34.1% | 3.6% |
| 44 | 0.4762 | 32.2% | 82.8% | 0.3022 | 0.9025 | 35.1% | 4.1% |
| 45 | 0.4809 | 32.2% | 84.0% | 0.3042 | 0.9037 | 45.0% | 4.3% |

Clinical agreement across four seeds is **0.4781 ± 0.0030** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/view_weight`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/view_weight__42_report_scores.csv`)

## Comparison with the original checkpoint held fixed

| Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- |
| 0.4751 | 29.6% | 83.7% | 0.3188 | 0.9043 | 30.6% |

The exploratory difference in clinical agreement against Final D is -0.0333 (paired 95% CI [-0.0611, -0.0080]).
