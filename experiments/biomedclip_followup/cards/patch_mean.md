# Global and mean patch embedding fusion

Experiment `patch_mean` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Average the final patch vectors, apply the frozen visual projection, and mix the result with the original global CLS image vector.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | patch_mean |
| id | patch_mean_2 |
| patch | 0.4 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| patch_mean_1 | patch=0.18 | 250 | 0.4006 | 24.9% | 0.9537 | 32.0% |
| patch_mean_1 | patch=0.18 | 550 | 0.4295 | 28.3% | 0.9539 | 33.2% |
| patch_mean_1 | patch=0.18 | 950 | 0.4375 | 28.0% | 0.9544 | 38.2% |
| patch_mean_2 | patch=0.4 | 250 | 0.4035 | 25.0% | 0.9538 | 32.3% |
| patch_mean_2 | patch=0.4 | 550 | 0.4264 | 27.6% | 0.9538 | 33.9% |
| patch_mean_2 | patch=0.4 | 950 | 0.4443 | 28.8% | 0.9544 | 37.5% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4842 | 31.7% | 84.8% | 0.3129 | 0.9047 | 48.7% | 3.7% |
| 43 | 0.4671 | 27.8% | 83.9% | 0.3105 | 0.9029 | 22.3% | 3.6% |
| 44 | 0.4783 | 30.0% | 84.0% | 0.3074 | 0.9033 | 35.7% | 4.1% |
| 45 | 0.4925 | 31.3% | 85.1% | 0.3129 | 0.9043 | 47.1% | 3.6% |

Clinical agreement across four seeds is **0.4805 ± 0.0107** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/patch_mean`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/patch_mean__42_report_scores.csv`)

## Comparison with the original checkpoint held fixed

| Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- |
| 0.4670 | 28.7% | 85.8% | 0.3158 | 0.9057 | 56.8% |

The exploratory difference in clinical agreement against Final D is -0.0414 (paired 95% CI [-0.0822, -0.0042]).
