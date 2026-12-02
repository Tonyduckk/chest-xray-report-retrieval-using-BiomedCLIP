# Retrieval assisted by similar training studies

Experiment `neighbor` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Find similar TRAIN radiographs by image cosine, weight their paired report vectors by similarity, and mix the result with the projected query vector.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | neighbor |
| id | neighbor_1 |
| neighbor_blend | 0.12 |
| k | 8 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| neighbor_1 | neighbor_blend=0.12, k=8 | 250 | 0.3935 | 21.6% | 0.9556 | 36.6% |
| neighbor_1 | neighbor_blend=0.12, k=8 | 550 | 0.4193 | 24.7% | 0.9552 | 39.5% |
| neighbor_1 | neighbor_blend=0.12, k=8 | 950 | 0.4297 | 25.3% | 0.9556 | 43.6% |
| neighbor_2 | neighbor_blend=0.3, k=24 | 250 | 0.3765 | 17.3% | 0.9570 | 47.6% |
| neighbor_2 | neighbor_blend=0.3, k=24 | 550 | 0.3889 | 19.0% | 0.9564 | 35.4% |
| neighbor_2 | neighbor_blend=0.3, k=24 | 950 | 0.4024 | 19.4% | 0.9565 | 40.5% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4802 | 30.9% | 86.3% | 0.3155 | 0.9065 | 58.4% | 4.1% |
| 43 | 0.4583 | 27.4% | 86.0% | 0.3157 | 0.9060 | 45.0% | 3.7% |
| 44 | 0.4773 | 30.9% | 85.6% | 0.3093 | 0.9054 | 46.4% | 3.6% |
| 45 | 0.4823 | 30.4% | 86.7% | 0.3153 | 0.9064 | 59.8% | 3.4% |

Clinical agreement across four seeds is **0.4745 ± 0.0110** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/neighbor`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/neighbor__42_report_scores.csv`)

## Comparison with the original checkpoint held fixed

| Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- |
| 0.4833 | 29.6% | 86.1% | 0.3168 | 0.9057 | 43.0% |

The exploratory difference in clinical agreement against Final D is -0.0250 (paired 95% CI [-0.0567, +0.0073]).
