# Matched linear D retraining

Experiment `control` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Average the two image unit vectors with equal weights and update an identity-initialized 512 × 512 W. A frozen full-report encoder represents the candidates.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | control |
| id | control_1 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| control_1 | Default | 250 | 0.3979 | 24.6% | 0.9536 | 32.7% |
| control_1 | Default | 550 | 0.4291 | 28.2% | 0.9540 | 33.6% |
| control_1 | Default | 950 | 0.4377 | 28.4% | 0.9544 | 39.2% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4874 | 31.3% | 84.7% | 0.3138 | 0.9049 | 46.2% | 4.3% |
| 43 | 0.4843 | 29.6% | 84.2% | 0.3113 | 0.9036 | 25.2% | 3.9% |
| 44 | 0.4844 | 30.9% | 83.5% | 0.3052 | 0.9031 | 34.1% | 4.1% |
| 45 | 0.4972 | 32.2% | 84.6% | 0.3087 | 0.9040 | 46.7% | 3.9% |

Clinical agreement across four seeds is **0.4883 ± 0.0061** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/control`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/control__42_report_scores.csv`)

## Comparison with the original checkpoint held fixed

| Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- |
| 0.5084 | 33.0% | 84.3% | 0.3131 | 0.9035 | 22.1% |

The exploratory difference in clinical agreement against Final D is +0.0000 (paired 95% CI [+0.0000, +0.0000]).
