# Section-wise and full-report embedding fusion

Experiment `sections` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Encode Findings and Impression independently with the same text encoder and blend them with the full report. A missing section uses the full report as its fallback.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | sections |
| id | sections_1 |
| section | 0.5 |
| impression_share | 0.5 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| sections_1 | section=0.5, impression_share=0.5 | 250 | 0.4135 | 27.5% | 0.9535 | 37.4% |
| sections_1 | section=0.5, impression_share=0.5 | 550 | 0.4311 | 30.9% | 0.9518 | 29.8% |
| sections_1 | section=0.5, impression_share=0.5 | 950 | 0.4355 | 30.5% | 0.9521 | 34.4% |
| sections_2 | section=0.75, impression_share=0.65 | 250 | 0.3659 | 28.3% | 0.9500 | 34.8% |
| sections_2 | section=0.75, impression_share=0.65 | 550 | 0.4082 | 31.1% | 0.9491 | 39.0% |
| sections_2 | section=0.75, impression_share=0.65 | 950 | 0.4292 | 30.5% | 0.9495 | 48.6% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4425 | 31.7% | 79.1% | 0.3059 | 0.9025 | 40.2% | 4.1% |
| 43 | 0.4206 | 27.8% | 80.8% | 0.3044 | 0.9029 | 36.3% | 3.9% |
| 44 | 0.4238 | 28.3% | 79.0% | 0.3012 | 0.9020 | 44.8% | 3.6% |
| 45 | 0.4358 | 30.9% | 79.4% | 0.3055 | 0.9024 | 48.3% | 3.7% |

Clinical agreement across four seeds is **0.4307 ± 0.0102** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/sections`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/sections__42_report_scores.csv`)

## Comparison with the original checkpoint held fixed

| Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- |
| 0.5269 | 34.8% | 82.2% | 0.2458 | 0.8889 | 25.2% |

The exploratory difference in clinical agreement against Final D is +0.0186 (paired 95% CI [-0.0079, +0.0464]).
