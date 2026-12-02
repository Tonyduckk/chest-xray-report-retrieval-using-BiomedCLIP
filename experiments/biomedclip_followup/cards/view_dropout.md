# Random view dropout during training

Experiment `view_dropout` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Keep one randomly chosen view at the configured training probability. Use equal-weight dual views for the remaining cases and at inference.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | view_dropout |
| id | view_dropout_1 |
| drop_view | 0.12 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| view_dropout_1 | drop_view=0.12 | 250 | 0.3925 | 24.2% | 0.9536 | 34.6% |
| view_dropout_1 | drop_view=0.12 | 550 | 0.4259 | 27.3% | 0.9541 | 36.6% |
| view_dropout_1 | drop_view=0.12 | 950 | 0.4363 | 27.8% | 0.9547 | 39.9% |
| view_dropout_2 | drop_view=0.3 | 250 | 0.3803 | 22.5% | 0.9536 | 36.9% |
| view_dropout_2 | drop_view=0.3 | 550 | 0.4264 | 26.7% | 0.9544 | 39.6% |
| view_dropout_2 | drop_view=0.3 | 950 | 0.4353 | 27.0% | 0.9547 | 43.8% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4937 | 30.9% | 85.9% | 0.3151 | 0.9054 | 50.3% | 4.5% |
| 43 | 0.4798 | 28.7% | 84.5% | 0.3131 | 0.9041 | 33.5% | 3.6% |
| 44 | 0.4790 | 30.9% | 83.9% | 0.3054 | 0.9030 | 36.1% | 4.1% |
| 45 | 0.4985 | 32.2% | 85.3% | 0.3111 | 0.9045 | 52.1% | 4.1% |

Clinical agreement across four seeds is **0.4877 ± 0.0098** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/view_dropout`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/view_dropout__42_report_scores.csv`)
