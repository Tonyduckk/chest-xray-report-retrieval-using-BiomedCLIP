# Exponential moving average of training weights

Experiment `weight_average` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Use the exponential moving average of W for inference.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | weight_average |
| id | weight_average_1 |
| ema | 0.98 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| weight_average_1 | ema=0.98 | 250 | 0.3972 | 24.5% | 0.9536 | 26.4% |
| weight_average_1 | ema=0.98 | 550 | 0.4233 | 27.2% | 0.9542 | 31.2% |
| weight_average_1 | ema=0.98 | 950 | 0.4367 | 28.7% | 0.9541 | 33.8% |
| weight_average_2 | ema=0.995 | 250 | 0.3520 | 20.7% | 0.9549 | 33.9% |
| weight_average_2 | ema=0.995 | 550 | 0.4047 | 25.4% | 0.9542 | 30.0% |
| weight_average_2 | ema=0.995 | 950 | 0.4316 | 28.4% | 0.9543 | 33.4% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4935 | 31.7% | 84.7% | 0.3098 | 0.9034 | 34.3% | 4.1% |
| 43 | 0.4860 | 30.4% | 84.8% | 0.3086 | 0.9035 | 36.5% | 3.9% |
| 44 | 0.4870 | 30.4% | 84.5% | 0.3072 | 0.9032 | 32.7% | 3.9% |
| 45 | 0.4899 | 31.3% | 84.4% | 0.3082 | 0.9033 | 34.3% | 4.1% |

Clinical agreement across four seeds is **0.4891 ± 0.0034** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/weight_average`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/weight_average__42_report_scores.csv`)
