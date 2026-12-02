# Reduced influence of learned clinical projections

Experiment `gentle_axes` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Give learned 13-finding agreement a small contribution to the cosine score. Compare two base W matrices and several shrinkage and score weights.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| id | t03 |
| family | gentle_axes |
| base | control |
| axes | 0.06 |
| ridge | 0.1 |
| Inherited base configuration | {"spec": {"family": "control", "id": "control_1"}, "step": 950} |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| t01 | base=control, axes=0.018, ridge=0.1 | 950 | 0.4552 | 32.5% | 0.9536 | 35.0% |
| t02 | base=control, axes=0.038, ridge=0.18 | 950 | 0.4667 | 34.8% | 0.9528 | 31.0% |
| t03 | base=control, axes=0.06, ridge=0.1 | 950 | 0.4677 | 36.7% | 0.9518 | 25.9% |
| t04 | base=control, axes=0.1, ridge=0.35 | 950 | 0.4653 | 38.0% | 0.9509 | 27.0% |
| t15 | base=polarity_cost, axes=0.018, ridge=0.1 | 950 | 0.4552 | 34.6% | 0.9522 | 30.6% |
| t16 | base=polarity_cost, axes=0.038, ridge=0.18 | 950 | 0.4661 | 36.6% | 0.9516 | 27.8% |
| t17 | base=polarity_cost, axes=0.06, ridge=0.1 | 950 | 0.4691 | 37.9% | 0.9509 | 25.2% |
| t18 | base=polarity_cost, axes=0.1, ridge=0.35 | 950 | 0.4695 | 39.3% | 0.9504 | 26.0% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4873 | 35.7% | 77.9% | 0.2902 | 0.9002 | 25.2% | 4.3% |
| 43 | 0.4831 | 35.2% | 77.1% | 0.2869 | 0.9001 | 15.2% | 4.7% |
| 44 | 0.4825 | 35.2% | 77.4% | 0.2830 | 0.8988 | 17.9% | 4.3% |
| 45 | 0.4821 | 34.8% | 77.8% | 0.2870 | 0.9000 | 25.2% | 4.7% |

Clinical agreement across four seeds is **0.4837 ± 0.0024** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/tradeoff/models/gentle_axes`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/gentle_axes__42_report_scores.csv`)

## Comparison with the original checkpoint held fixed

| Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- |
| 0.4809 | 34.8% | 78.0% | 0.2904 | 0.8993 | 20.3% |

The exploratory difference in clinical agreement against Final D is -0.0275 (paired 95% CI [-0.0562, -0.0003]).
