# Joint learning rate and weight decay search

Experiment `optimizer` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Keep the architecture and loss fixed. Sample a log-scale learning-rate and decay grid with a fixed seed and choose the training step by inner-fold clinical agreement.

Training uses 2,362 studies, 550 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | optimizer |
| id | optimizer_4 |
| lr | 0.0005130148258191503 |
| decay | 0.007666044716844782 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| optimizer_1 | lr=5.8273e-05, decay=2.51e-06 | 250 | 0.3798 | 22.9% | 0.9531 | 23.7% |
| optimizer_1 | lr=5.8273e-05, decay=2.51e-06 | 550 | 0.4024 | 25.9% | 0.9536 | 25.2% |
| optimizer_1 | lr=5.8273e-05, decay=2.51e-06 | 950 | 0.4237 | 27.7% | 0.9540 | 29.5% |
| optimizer_2 | lr=5.8273e-05, decay=0.007666 | 250 | 0.3798 | 22.9% | 0.9531 | 23.7% |
| optimizer_2 | lr=5.8273e-05, decay=0.007666 | 550 | 0.4024 | 25.9% | 0.9536 | 25.2% |
| optimizer_2 | lr=5.8273e-05, decay=0.007666 | 950 | 0.4237 | 27.7% | 0.9540 | 29.5% |
| optimizer_3 | lr=0.00051301, decay=2.51e-06 | 250 | 0.4218 | 26.5% | 0.9551 | 26.4% |
| optimizer_3 | lr=0.00051301, decay=2.51e-06 | 550 | 0.4479 | 29.4% | 0.9541 | 39.5% |
| optimizer_3 | lr=0.00051301, decay=2.51e-06 | 950 | 0.4330 | 28.2% | 0.9532 | 30.0% |
| optimizer_4 | lr=0.00051301, decay=0.007666 | 250 | 0.4218 | 26.5% | 0.9551 | 26.4% |
| optimizer_4 | lr=0.00051301, decay=0.007666 | 550 | 0.4480 | 29.4% | 0.9541 | 39.6% |
| optimizer_4 | lr=0.00051301, decay=0.007666 | 950 | 0.4331 | 28.2% | 0.9532 | 30.0% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4778 | 30.4% | 85.9% | 0.3146 | 0.9056 | 52.3% | 3.4% |
| 43 | 0.4688 | 30.0% | 82.5% | 0.3091 | 0.9023 | 17.8% | 3.9% |
| 44 | 0.4812 | 32.6% | 82.4% | 0.3082 | 0.9030 | 17.2% | 4.1% |
| 45 | 0.4885 | 33.9% | 82.8% | 0.3046 | 0.9029 | 32.9% | 3.7% |

Clinical agreement across four seeds is **0.4791 ± 0.0082** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/optimizer`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/optimizer__42_report_scores.csv`)
