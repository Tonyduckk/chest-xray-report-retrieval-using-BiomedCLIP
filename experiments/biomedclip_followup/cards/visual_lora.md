# LoRA on the final BiomedCLIP visual MLP

Experiment `visual_lora` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Train a low-rank update to the MLP output projection in BiomedCLIP's final visual transformer block along with W. CLS pooling allows the update to use cached inputs to the final MLP.

Training uses 2,362 studies, 550 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | visual_lora |
| id | visual_lora_2 |
| rank | 12 |
| tail_lr | 0.00055 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| visual_lora_1 | rank=4, tail_lr=0.0002 | 250 | 0.4011 | 25.0% | 0.9537 | 32.2% |
| visual_lora_1 | rank=4, tail_lr=0.0002 | 550 | 0.4320 | 28.7% | 0.9539 | 34.4% |
| visual_lora_1 | rank=4, tail_lr=0.0002 | 950 | 0.4378 | 28.5% | 0.9543 | 39.7% |
| visual_lora_2 | rank=12, tail_lr=0.00055 | 250 | 0.4011 | 24.8% | 0.9546 | 36.5% |
| visual_lora_2 | rank=12, tail_lr=0.00055 | 550 | 0.4435 | 30.0% | 0.9541 | 40.5% |
| visual_lora_2 | rank=12, tail_lr=0.00055 | 950 | 0.4384 | 28.3% | 0.9543 | 43.0% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4886 | 31.3% | 85.1% | 0.3083 | 0.9042 | 43.8% | 4.3% |
| 43 | 0.4723 | 29.6% | 84.5% | 0.3033 | 0.9038 | 51.1% | 4.3% |
| 44 | 0.4775 | 30.9% | 84.1% | 0.3025 | 0.9034 | 41.4% | 4.5% |
| 45 | 0.4823 | 31.3% | 84.0% | 0.3025 | 0.9034 | 41.0% | 3.9% |

Clinical agreement across four seeds is **0.4802 ± 0.0069** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/visual_lora`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/visual_lora__42_report_scores.csv`)
