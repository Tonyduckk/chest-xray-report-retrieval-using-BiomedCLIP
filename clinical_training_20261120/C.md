# Model C · Frozen dual view

2026-11-20 · [Clinical training notebook](../Chest_Xray_Retrieval_Clinical_Training.ipynb)

## Architecture

Frontal and lateral radiographs from one study → shared frozen BiomedCLIP encoder → normalize each vector → equal mean → normalize → cosine similarity against frozen BiomedCLIP report vectors → retrieve existing reports.

The image encoder is ViT-B/16 (224 pixels) and the report encoder is PubMedBERT (256-token context). Each outputs a 512-dimensional vector. The cached features bind BiomedCLIP revision 9f341de24bfb00180f1b847274256e9b65a3a32e. The model has 0 trainable parameters.

## Configuration

| Setting | Value |
| --- | --- |
| Training and search | Frozen baseline |
| Input | Frontal and lateral |
| Fusion weight | 0.5 / 0.5 |
| Training updates | 0 |
| Optimizer, learning rate, decay, and λ | N/A |
| Gallery tie-breaking seed | 2026 |

## VAL with same-text and same-group reports excluded

The main evaluation uses 507 VAL queries. Excluding same-group and identical normalized text leaves 496–506 candidates per query. Clinical agreement averages the two preservation rates and subtracts the mean of the reversal rates. The denominators are 230 reference-positive events and 1,746 explicitly negative events. Shared-positive P@5 uses 158 eligible queries. Explicit-normal P@5 uses a separate subset of 196.

| Metric | C | D | Historical V3 D |
| --- | --- | --- | --- |
| Clinical selection score ↑ | 0.3351 | 0.5084 | 0.3342 |
| Positive preservation ↑ | 13.91% | 33.04% | 28.26% |
| Explicit-negative preservation ↑ | 81.27% | 84.31% | 55.67% |
| positive → explicit negative ↓ | 26.96% | 13.04% | 12.17% |
| explicit negative → positive ↓ | 1.20% | 2.63% | 4.93% |
| positive → blank or uncertain ↓ | 59.13% | 53.91% | 59.57% |
| Shared-positive P@5 ↑ | 16.96% | 31.52% | 31.77% |
| Explicit-normal subgroup P@5 ↑ | 11.63% | 30.00% | 42.76% |
| BERTScore F1 ↑ | 0.8899 | 0.9035 | 0.8893 |
| RadGraph ER F1 ↑ | 0.2557 | 0.3131 | 0.2396 |
| RadGraph complete F1 ↑ | 0.1550 | 0.2419 | 0.1754 |
| Most frequent top-1 report share | 54.04% | 22.09% | 4.93% |
| Distinct top-1 UIDs | 30 | 40 | 164 |

## Full-gallery VAL

| Metric | C |
| --- | --- |
| Clinical selection score | 0.3400 |
| Positive preservation | 14.35% |
| Explicit-negative preservation | 81.39% |
| Shared-positive P@5 | 17.59% |
| BERTScore F1 | 0.8903 |
| RadGraph ER F1 | 0.2585 |
| UID R@1 | 0.39% |
| UID R@5 | 1.58% |
| UID R@10 | 3.75% |
| Median paired rank | 204 |

These are development results. The 13 automatic labels can miss laterality, severity, and timing. Label agreement is related to the training objective, while BERTScore and RadGraph are computed after selection. Grouping used study UIDs as patient proxies and checked duplicate radiographs. Patient-level independence remains unverified.

Local full VAL comparison (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/comparison.csv`) · Local evaluation record (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/execution.json`)
