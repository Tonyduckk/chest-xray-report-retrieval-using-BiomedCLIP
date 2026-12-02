# LoRA on both encoder tails

Experiment `both_lora` uses BiomedCLIP ViT-B/16 and PubMedBERT with paired frontal and lateral radiographs.

## Architecture and training

Learn low-rank updates to the final visual MLP output and text projection alongside image-side W.

Training uses 2,362 studies, 550 updates, and batches of 64. The base linear head uses AdamW with default learning rate 0.000150562532 and default weight decay 5.12306503e-05. The selected configuration can override these defaults.

The soft training targets combine full-report semantics and agreement across 13 findings.

| TRAIN-selected parameter | Value |
| --- | --- |
| family | both_lora |
| id | both_lora_2 |
| rank | 12 |
| tail_lr | 0.00055 |

## Three-fold comparison within TRAIN

| Configuration | Hyperparameters | Updates | Clinical agreement | Positive preservation | Teacher cosine | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| both_lora_1 | rank=4, tail_lr=0.0002 | 250 | 0.4107 | 26.3% | 0.9538 | 39.9% |
| both_lora_1 | rank=4, tail_lr=0.0002 | 550 | 0.4314 | 29.9% | 0.9523 | 45.4% |
| both_lora_1 | rank=4, tail_lr=0.0002 | 950 | 0.4411 | 28.6% | 0.9523 | 38.8% |
| both_lora_2 | rank=12, tail_lr=0.00055 | 250 | 0.4008 | 24.6% | 0.9536 | 29.1% |
| both_lora_2 | rank=12, tail_lr=0.00055 | 550 | 0.4463 | 30.3% | 0.9535 | 38.2% |
| both_lora_2 | rank=12, tail_lr=0.00055 | 950 | 0.4300 | 29.3% | 0.9492 | 34.2% |

## VAL results on 507 studies

| Seed | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Full-gallery UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4268 | 27.4% | 79.6% | 0.2870 | 0.8999 | 30.2% | 3.7% |
| 43 | 0.4874 | 34.8% | 80.0% | 0.2815 | 0.8971 | 25.6% | 2.8% |
| 44 | 0.4811 | 34.3% | 80.8% | 0.2857 | 0.8986 | 27.0% | 3.4% |
| 45 | 0.4772 | 38.3% | 77.4% | 0.2670 | 0.8955 | 28.4% | 3.2% |

Clinical agreement across four seeds is **0.4681 ± 0.0279** (mean ± sample standard deviation).

Local checkpoints and TRAIN statistics (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/both_lora`) · Local per-query report scores (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/both_lora__42_report_scores.csv`)
