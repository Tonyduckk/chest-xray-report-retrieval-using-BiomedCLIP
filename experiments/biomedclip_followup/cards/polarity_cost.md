# Clinical target temperature and reversal penalties

Experiment `polarity_cost` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Adjust the clinical target temperature and explicit polarity-reversal cost. The single learned W continues to rank existing reports.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | polarity_cost |
| id | polarity_cost_1 |
| clinical_temp | 0.17 |
| flip_cost | 1.4 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| polarity_cost_1 | clinical_temp=0.17, flip_cost=1.4 | 250 | 0.4273 | 30.7% | 0.9522 | 25.2% |
| polarity_cost_1 | clinical_temp=0.17, flip_cost=1.4 | 550 | 0.4496 | 33.2% | 0.9522 | 27.4% |
| polarity_cost_1 | clinical_temp=0.17, flip_cost=1.4 | 950 | 0.4513 | 32.8% | 0.9529 | 33.2% |
| polarity_cost_2 | clinical_temp=0.32, flip_cost=2.1 | 250 | 0.3906 | 23.7% | 0.9538 | 25.7% |
| polarity_cost_2 | clinical_temp=0.32, flip_cost=2.1 | 550 | 0.4217 | 26.5% | 0.9542 | 30.6% |
| polarity_cost_2 | clinical_temp=0.32, flip_cost=2.1 | 950 | 0.4290 | 26.1% | 0.9545 | 37.6% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.5028 | 35.2% | 84.0% | 0.3022 | 0.9034 | 49.7% | 3.9% |
| 43 | 0.4877 | 32.2% | 83.6% | 0.3027 | 0.9022 | 28.4% | 4.5% |
| 44 | 0.5126 | 37.0% | 83.0% | 0.2960 | 0.9017 | 38.1% | 4.1% |
| 45 | 0.5099 | 35.7% | 83.8% | 0.3000 | 0.9027 | 50.1% | 3.9% |

Clinical agreement across four seeds is **0.5032 ± 0.0112** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/polarity_cost`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/polarity_cost__42_report_scores.csv`)
