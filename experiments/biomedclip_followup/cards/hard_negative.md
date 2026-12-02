# Separating high-scoring contradictory reports

Experiment `hard_negative` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Supplement soft cross-entropy with a ranking loss that separates high-scoring contradictory reports from compatible reports.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | hard_negative |
| id | hard_negative_1 |
| hard | 0.06 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| hard_negative_1 | hard=0.06 | 250 | 0.3990 | 22.8% | 0.9539 | 43.3% |
| hard_negative_1 | hard=0.06 | 550 | 0.4348 | 26.4% | 0.9543 | 44.4% |
| hard_negative_1 | hard=0.06 | 950 | 0.4364 | 25.1% | 0.9548 | 47.5% |
| hard_negative_2 | hard=0.2 | 250 | 0.3473 | 19.2% | 0.9477 | 40.0% |
| hard_negative_2 | hard=0.2 | 550 | 0.3737 | 22.5% | 0.9473 | 46.2% |
| hard_negative_2 | hard=0.2 | 950 | 0.3790 | 22.9% | 0.9474 | 40.0% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4486 | 27.0% | 84.4% | 0.3049 | 0.9026 | 55.8% | 3.7% |
| 43 | 0.4523 | 22.2% | 85.4% | 0.2679 | 0.8951 | 61.7% | 4.1% |
| 44 | 0.4741 | 26.5% | 82.6% | 0.2621 | 0.8931 | 57.6% | 4.5% |
| 45 | 0.4409 | 27.0% | 82.4% | 0.3051 | 0.9029 | 48.5% | 3.6% |

Clinical agreement across four seeds is **0.4540 ± 0.0142** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/hard_negative`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/hard_negative__42_report_scores.csv`)
