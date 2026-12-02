# Aspect-ratio padding to retain the full radiograph

Experiment `whole_frame` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Resize with the original aspect ratio and pad to 224 × 224. Compare mixing the full-image representation with the default center-cropped version against using only the full image.

Training uses 2,362 studies, 950 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | whole_frame |
| id | whole_frame_1 |
| padded | 0.5 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| whole_frame_1 | padded=0.5 | 250 | 0.4014 | 25.3% | 0.9538 | 33.0% |
| whole_frame_1 | padded=0.5 | 550 | 0.4289 | 28.3% | 0.9538 | 34.6% |
| whole_frame_1 | padded=0.5 | 950 | 0.4383 | 28.6% | 0.9546 | 38.4% |
| whole_frame_2 | padded=1 | 250 | 0.3903 | 24.7% | 0.9534 | 32.8% |
| whole_frame_2 | padded=1 | 550 | 0.4232 | 27.7% | 0.9538 | 33.7% |
| whole_frame_2 | padded=1 | 950 | 0.4290 | 27.8% | 0.9541 | 35.4% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4891 | 31.7% | 85.1% | 0.3147 | 0.9050 | 52.5% | 3.4% |
| 43 | 0.4846 | 29.6% | 83.5% | 0.3165 | 0.9038 | 23.3% | 3.7% |
| 44 | 0.4809 | 31.3% | 83.7% | 0.3091 | 0.9036 | 37.7% | 3.7% |
| 45 | 0.4939 | 33.0% | 84.4% | 0.3102 | 0.9042 | 49.5% | 3.4% |

Clinical agreement across four seeds is **0.4871 ± 0.0056** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/whole_frame`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/whole_frame__42_report_scores.csv`)

## Comparison with the original checkpoint held fixed

| Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- |
| 0.4921 | 30.9% | 84.5% | 0.3136 | 0.9038 | 33.9% |

The exploratory difference in clinical agreement against Final D is -0.0162 (paired 95% CI [-0.0479, +0.0135]).
