# Clipped clinical score adjustment

Experiment `bounded_axes` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Center the clinical score over the eligible gallery, clip it to the positive and negative cap, and add it to the cosine score.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| id | t27 |
| family | bounded_axes |
| base | polarity_cost |
| cap | 0.025 |
| axes | 0.16 |
| ridge | 0.25 |
| Inherited base configuration | {"spec": {"family": "polarity_cost", "id": "polarity_cost_1", "clinical_temp": 0.17, "flip_cost": 1.4}, "step": 950} |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| t11 | base=control, cap=0.004, axes=0.16, ridge=0.25 | 950 | 0.4396 | 28.7% | 0.9543 | 38.5% |
| t12 | base=control, cap=0.012, axes=0.16, ridge=0.25 | 950 | 0.4435 | 29.3% | 0.9541 | 37.9% |
| t13 | base=control, cap=0.025, axes=0.16, ridge=0.25 | 950 | 0.4508 | 30.4% | 0.9540 | 35.7% |
| t25 | base=polarity_cost, cap=0.004, axes=0.16, ridge=0.25 | 950 | 0.4523 | 32.9% | 0.9528 | 32.7% |
| t26 | base=polarity_cost, cap=0.012, axes=0.16, ridge=0.25 | 950 | 0.4533 | 33.1% | 0.9527 | 32.1% |
| t27 | base=polarity_cost, cap=0.025, axes=0.16, ridge=0.25 | 950 | 0.4564 | 33.9% | 0.9525 | 30.6% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.5055 | 36.5% | 82.4% | 0.2959 | 0.9018 | 44.6% | 4.5% |
| 43 | 0.4956 | 33.0% | 82.6% | 0.2950 | 0.9011 | 25.6% | 4.7% |
| 44 | 0.5180 | 38.3% | 82.0% | 0.2917 | 0.9007 | 35.7% | 4.7% |
| 45 | 0.5145 | 37.0% | 82.2% | 0.2932 | 0.9009 | 45.6% | 4.5% |

Clinical agreement across four seeds is **0.5084 ± 0.0100** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/tradeoff/models/bounded_axes`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/bounded_axes__42_report_scores.csv`)

## Comparison with the original checkpoint held fixed

| Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- |
| 0.5104 | 34.3% | 83.0% | 0.3048 | 0.9019 | 21.3% |

The exploratory difference in clinical agreement against Final D is +0.0020 (paired 95% CI [-0.0150, +0.0191]).
