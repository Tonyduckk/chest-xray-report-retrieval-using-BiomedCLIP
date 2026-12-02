# LoRA on the final BiomedCLIP text projection

Experiment `text_lora` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Learn a low-rank update to BiomedCLIP's final text projection together with image-side W.

Training uses 2,362 studies, 550 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | text_lora |
| id | text_lora_2 |
| rank | 12 |
| tail_lr | 0.00055 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| text_lora_1 | rank=4, tail_lr=0.0002 | 250 | 0.4007 | 24.4% | 0.9538 | 36.4% |
| text_lora_1 | rank=4, tail_lr=0.0002 | 550 | 0.4298 | 28.2% | 0.9525 | 44.4% |
| text_lora_1 | rank=4, tail_lr=0.0002 | 950 | 0.4288 | 26.0% | 0.9519 | 53.6% |
| text_lora_2 | rank=12, tail_lr=0.00055 | 250 | 0.3978 | 23.5% | 0.9539 | 28.8% |
| text_lora_2 | rank=12, tail_lr=0.00055 | 550 | 0.4342 | 28.1% | 0.9530 | 42.1% |
| text_lora_2 | rank=12, tail_lr=0.00055 | 950 | 0.4167 | 27.3% | 0.9508 | 35.2% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4470 | 30.4% | 80.1% | 0.2838 | 0.8990 | 33.7% | 3.4% |
| 43 | 0.4871 | 34.3% | 79.4% | 0.2811 | 0.8964 | 27.0% | 2.6% |
| 44 | 0.4844 | 36.1% | 81.0% | 0.2865 | 0.8993 | 24.9% | 3.2% |
| 45 | 0.4961 | 40.4% | 78.4% | 0.2700 | 0.8959 | 34.7% | 3.2% |

Clinical agreement across four seeds is **0.4787 ± 0.0217** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/text_lora`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/text_lora__42_report_scores.csv`)
