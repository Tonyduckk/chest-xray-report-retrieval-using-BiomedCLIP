# Model A · Frozen frontal

2026-11-20 · [Clinical training notebook](../Chest_Xray_Retrieval_Clinical_Training.ipynb)

## Architecture

Frontal radiograph → frozen BiomedCLIP encoder → L2 normalization → cosine similarity against frozen BiomedCLIP report vectors → retrieve existing reports.

The image encoder is ViT-B/16 (224 pixels) and the report encoder is PubMedBERT (256-token context). Each outputs a 512-dimensional vector. The cached features bind BiomedCLIP revision 9f341de24bfb00180f1b847274256e9b65a3a32e. The model has 0 trainable parameters.

## Configuration

| Setting | Value |
| --- | --- |
| Training and search | Frozen baseline |
| Input | Frontal |
| Fusion weight | Single view, 1.0 |
| Training updates | 0 |
| Optimizer, learning rate, decay, and λ | N/A |
| Gallery tie-breaking seed | 2026 |

## VAL with same-text and same-group reports excluded

The main evaluation uses 507 VAL queries. Excluding same-group and identical normalized text leaves 496–506 candidates per query. Clinical agreement averages the two preservation rates and subtracts the mean of the reversal rates. The denominators are 230 reference-positive events and 1,746 explicitly negative events. Shared-positive P@5 uses 158 eligible queries. Explicit-normal P@5 uses a separate subset of 196.

| Metric | A | B |
| --- | --- | --- |
| Clinical selection score ↑ | 0.2534 | 0.4708 |
| Positive preservation ↑ | 10.00% | 28.70% |
| Explicit-negative preservation ↑ | 69.76% | 83.91% |
| positive → explicit negative ↓ | 27.83% | 16.09% |
| explicit negative → positive ↓ | 1.26% | 2.35% |
| positive → blank or uncertain ↓ | 62.17% | 55.22% |
| Shared-positive P@5 ↑ | 12.66% | 26.58% |
| Explicit-normal subgroup P@5 ↑ | 68.06% | 34.39% |
| BERTScore F1 ↑ | 0.9005 | 0.9048 |
| RadGraph ER F1 ↑ | 0.2866 | 0.3219 |
| RadGraph complete F1 ↑ | 0.2009 | 0.2485 |
| Most frequent top-1 report share | 21.10% | 29.39% |
| Distinct top-1 UIDs | 84 | 29 |

## Full-gallery VAL

| Metric | A |
| --- | --- |
| Clinical selection score | 0.2545 |
| Positive preservation | 10.00% |
| Explicit-negative preservation | 69.99% |
| Shared-positive P@5 | 14.05% |
| BERTScore F1 | 0.9011 |
| RadGraph ER F1 | 0.2912 |
| UID R@1 | 0.59% |
| UID R@5 | 3.94% |
| UID R@10 | 5.13% |
| Median paired rank | 197 |

These are development results. The 13 automatic labels can miss laterality, severity, and timing. Label agreement is related to the training objective, while BERTScore and RadGraph are computed after selection. Grouping used study UIDs as patient proxies and checked duplicate radiographs. Patient-level independence remains unverified.

Local full VAL comparison (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/comparison.csv`) · Local evaluation record (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/execution.json`)
