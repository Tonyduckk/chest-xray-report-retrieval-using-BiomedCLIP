# View-specific projections

Experiment `view_specific` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Add a learned linear projection of the frontal–lateral difference to the shared projection of their mean, then normalize.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | view_specific |
| id | view_specific_2 |
| side_reg | 1.0 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| view_specific_1 | side_reg=0.2 | 250 | 0.4067 | 25.3% | 0.9538 | 31.7% |
| view_specific_1 | side_reg=0.2 | 550 | 0.4345 | 29.1% | 0.9538 | 33.7% |
| view_specific_1 | side_reg=0.2 | 950 | 0.4424 | 28.7% | 0.9544 | 37.9% |
| view_specific_2 | side_reg=1 | 250 | 0.4104 | 25.3% | 0.9545 | 33.1% |
| view_specific_2 | side_reg=1 | 550 | 0.4351 | 30.0% | 0.9534 | 29.8% |
| view_specific_2 | side_reg=1 | 950 | 0.4499 | 31.1% | 0.9537 | 32.9% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4749 | 33.0% | 82.5% | 0.3024 | 0.9035 | 37.1% | 4.1% |
| 43 | 0.4594 | 30.4% | 81.2% | 0.2942 | 0.9003 | 18.3% | 3.9% |
| 44 | 0.4686 | 32.6% | 80.3% | 0.3034 | 0.9028 | 21.1% | 4.1% |
| 45 | 0.4872 | 33.5% | 81.9% | 0.3089 | 0.9035 | 28.4% | 4.5% |

Clinical agreement across four seeds is **0.4725 ± 0.0117** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/view_specific`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/view_specific__42_report_scores.csv`)
