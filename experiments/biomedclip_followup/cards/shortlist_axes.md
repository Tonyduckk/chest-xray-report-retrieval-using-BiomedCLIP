# Clinical reranking within a semantic shortlist

Experiment `shortlist_axes` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Take the top K eligible reports by cosine and reorder them with the learned clinical score. Full-gallery UID evaluation uses its own full-gallery shortlist.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| id | t09 |
| family | shortlist_axes |
| base | control |
| k | 32 |
| axes | 0.07 |
| ridge | 0.18 |
| Inherited base configuration | {"spec": {"family": "control", "id": "control_1"}, "step": 950} |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| t05 | base=control, k=4, axes=0.07, ridge=0.18 | 950 | 0.4572 | 33.3% | 0.9531 | 27.5% |
| t06 | base=control, k=4, axes=0.17, ridge=0.18 | 950 | 0.4553 | 33.6% | 0.9528 | 22.9% |
| t07 | base=control, k=12, axes=0.07, ridge=0.18 | 950 | 0.4614 | 35.2% | 0.9524 | 25.3% |
| t08 | base=control, k=12, axes=0.17, ridge=0.18 | 950 | 0.4553 | 36.0% | 0.9515 | 21.8% |
| t09 | base=control, k=32, axes=0.07, ridge=0.18 | 950 | 0.4645 | 36.1% | 0.9520 | 25.2% |
| t10 | base=control, k=32, axes=0.17, ridge=0.18 | 950 | 0.4550 | 36.8% | 0.9503 | 22.1% |
| t19 | base=polarity_cost, k=4, axes=0.07, ridge=0.18 | 950 | 0.4618 | 36.2% | 0.9517 | 25.8% |
| t20 | base=polarity_cost, k=4, axes=0.17, ridge=0.18 | 950 | 0.4603 | 36.8% | 0.9515 | 23.2% |
| t21 | base=polarity_cost, k=12, axes=0.07, ridge=0.18 | 950 | 0.4666 | 37.8% | 0.9513 | 25.8% |
| t22 | base=polarity_cost, k=12, axes=0.17, ridge=0.18 | 950 | 0.4698 | 39.4% | 0.9506 | 21.9% |
| t23 | base=polarity_cost, k=32, axes=0.07, ridge=0.18 | 950 | 0.4672 | 38.0% | 0.9510 | 25.5% |
| t24 | base=polarity_cost, k=32, axes=0.17, ridge=0.18 | 950 | 0.4683 | 39.8% | 0.9495 | 20.9% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4814 | 35.7% | 77.5% | 0.2893 | 0.8999 | 25.0% | 4.7% |
| 43 | 0.4778 | 34.8% | 77.7% | 0.2861 | 0.8998 | 14.4% | 4.9% |
| 44 | 0.4834 | 36.1% | 76.9% | 0.2846 | 0.8990 | 18.7% | 4.7% |
| 45 | 0.4828 | 35.2% | 77.6% | 0.2871 | 0.9001 | 25.0% | 4.9% |

Clinical agreement across four seeds is **0.4814 ± 0.0025** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/tradeoff/models/shortlist_axes`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/shortlist_axes__42_report_scores.csv`)

## Comparison with the original checkpoint held fixed

| Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- |
| 0.4857 | 35.7% | 77.8% | 0.2888 | 0.8992 | 18.5% |

The exploratory difference in clinical agreement against Final D is -0.0227 (paired 95% CI [-0.0505, +0.0040]).
