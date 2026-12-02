# Learned projections for 13 clinical findings

Experiment `clinical_axes` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Fit separate 13-output ridge regressions to TRAIN image and report vectors. Add a match score from their predictions to the original cosine ranking.

Training uses 2,362 studies, 550 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | clinical_axes |
| id | clinical_axes_2 |
| axes | 0.16 |
| ridge | 0.25 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| clinical_axes_1 | axes=0.06, ridge=0.1 | 250 | 0.4523 | 35.6% | 0.9517 | 22.9% |
| clinical_axes_1 | axes=0.06, ridge=0.1 | 550 | 0.4645 | 37.2% | 0.9514 | 21.5% |
| clinical_axes_1 | axes=0.06, ridge=0.1 | 950 | 0.4677 | 36.7% | 0.9518 | 25.9% |
| clinical_axes_2 | axes=0.16, ridge=0.25 | 250 | 0.4528 | 38.7% | 0.9493 | 17.9% |
| clinical_axes_2 | axes=0.16, ridge=0.25 | 550 | 0.4712 | 40.9% | 0.9490 | 18.4% |
| clinical_axes_2 | axes=0.16, ridge=0.25 | 950 | 0.4707 | 40.1% | 0.9494 | 22.0% |
| clinical_axes_3 | axes=0.32, ridge=0.5 | 250 | 0.4632 | 41.6% | 0.9482 | 18.0% |
| clinical_axes_3 | axes=0.32, ridge=0.5 | 550 | 0.4649 | 41.7% | 0.9482 | 20.8% |
| clinical_axes_3 | axes=0.32, ridge=0.5 | 950 | 0.4694 | 42.1% | 0.9483 | 21.4% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4280 | 31.7% | 72.2% | 0.2664 | 0.8968 | 11.8% | 3.9% |
| 43 | 0.4244 | 31.7% | 70.7% | 0.2618 | 0.8955 | 12.4% | 3.7% |
| 44 | 0.4335 | 32.2% | 72.2% | 0.2647 | 0.8972 | 13.2% | 3.9% |
| 45 | 0.4395 | 33.5% | 71.5% | 0.2588 | 0.8950 | 15.6% | 3.9% |

Clinical agreement across four seeds is **0.4313 ± 0.0066** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/clinical_axes`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/clinical_axes__42_report_scores.csv`)

## Comparison with the original checkpoint held fixed

| Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- |
| 0.4332 | 32.6% | 71.1% | 0.2637 | 0.8953 | 10.7% |

The exploratory difference in clinical agreement against Final D is -0.0751 (paired 95% CI [-0.1084, -0.0442]).
