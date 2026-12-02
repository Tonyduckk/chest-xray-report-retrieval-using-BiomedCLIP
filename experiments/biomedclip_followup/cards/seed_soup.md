# Average of three independently trained linear projections

Experiment `seed_soup` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Average three linear W matrices trained with the same settings at independent seeds. Each confirmation uses its seed and two additional seeds offset by 100 and 200. Inference uses the averaged W.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| id | t28 |
| family | seed_soup |
| base | polarity_cost |
| Inherited base configuration | {"spec": {"family": "polarity_cost", "id": "polarity_cost_1", "clinical_temp": 0.17, "flip_cost": 1.4}, "step": 950} |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| t14 | base=control | 950 | 0.4278 | 28.0% | 0.9542 | 34.2% |
| t28 | base=polarity_cost | 950 | 0.4489 | 33.0% | 0.9530 | 28.5% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.5087 | 37.0% | 82.6% | 0.2953 | 0.9015 | 38.7% | 4.3% |
| 43 | 0.4908 | 34.3% | 82.7% | 0.2936 | 0.9009 | 30.6% | 3.9% |
| 44 | 0.4956 | 34.3% | 83.2% | 0.2960 | 0.9014 | 35.9% | 4.1% |
| 45 | 0.4997 | 34.3% | 83.0% | 0.2966 | 0.9013 | 36.9% | 4.1% |

Clinical agreement across four seeds is **0.4987 ± 0.0076** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/tradeoff/models/seed_soup`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/seed_soup__42_report_scores.csv`)
