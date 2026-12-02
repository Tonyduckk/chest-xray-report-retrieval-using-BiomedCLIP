# Inverse-frequency weighting for rare findings

Experiment `rare_findings` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Use bounded inverse-frequency weights from TRAIN positives to adjust query targets. Both encoders remain frozen.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | rare_findings |
| id | rare_findings_2 |
| rare | 0.7 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| rare_findings_1 | rare=0.35 | 250 | 0.3980 | 24.5% | 0.9537 | 33.9% |
| rare_findings_1 | rare=0.35 | 550 | 0.4288 | 28.3% | 0.9539 | 33.6% |
| rare_findings_1 | rare=0.35 | 950 | 0.4367 | 27.8% | 0.9544 | 39.7% |
| rare_findings_2 | rare=0.7 | 250 | 0.3981 | 24.3% | 0.9537 | 34.9% |
| rare_findings_2 | rare=0.7 | 550 | 0.4297 | 28.4% | 0.9539 | 33.9% |
| rare_findings_2 | rare=0.7 | 950 | 0.4370 | 27.8% | 0.9543 | 40.3% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4925 | 31.3% | 85.4% | 0.3153 | 0.9051 | 46.5% | 4.1% |
| 43 | 0.4712 | 28.3% | 84.3% | 0.3117 | 0.9035 | 25.6% | 3.9% |
| 44 | 0.4832 | 31.7% | 83.4% | 0.3064 | 0.9029 | 33.5% | 4.3% |
| 45 | 0.4859 | 30.9% | 84.1% | 0.3097 | 0.9037 | 45.4% | 3.9% |

Clinical agreement across four seeds is **0.4832 ± 0.0089** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/rare_findings`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/rare_findings__42_report_scores.csv`)
