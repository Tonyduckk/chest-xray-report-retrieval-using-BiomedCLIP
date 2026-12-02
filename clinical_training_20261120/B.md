# Model B · Frontal with W

2026-11-20 · [Clinical training notebook](../Chest_Xray_Retrieval_Clinical_Training.ipynb)

## Architecture

Frontal radiograph → frozen BiomedCLIP encoder → L2 normalization → bias-free 512 × 512 W → L2 normalization → cosine similarity against frozen BiomedCLIP report vectors → retrieve existing reports.

The image encoder is ViT-B/16 (224 pixels) and the report encoder is PubMedBERT (256-token context). Each outputs a 512-dimensional vector. The cached features bind BiomedCLIP revision 9f341de24bfb00180f1b847274256e9b65a3a32e. Training updates W's 262,144 parameters, starting from the identity.

## Training objective

Train on all 2,362 studies and score 1,943 TRAIN reports deduplicated by normalized text. Exclude same-group and identical-text candidates when constructing each target. S-PubMedBert cosine defines the semantic target. The clinical target adjusts the semantic score using +1 for matching polarity, −1 for opposite polarity, and 0 for blank or uncertain across 13 CheXbert labels. Mix the distributions with weights 1−λ and λ and use cross-entropy to update W.

## Hyperparameters

| Setting | Value |
| --- | --- |
| Optimizer | AdamW, β=[0.9, 0.999], ε=1e-08 |
| batch size | 64 |
| Maximum updates | 1000 |
| Validation interval / early-stopping patience | 50 updates / 5 checks |
| Student / semantic teacher / clinical temperature | 0.07 / 0.06128100156217449 / 0.25 |
| Reversal penalty | 1.0 |
| Sampling / training search / confirmation seeds | 1 / 42 / [43, 44, 45] |
| Gallery tie-breaking seed | 2026 |
| Training runs | 18 search trials + 3 confirmation runs + 1 λ=0 control |

| Parameter | Sampling range | Distribution | Drawn values |
| --- | --- | --- | --- |
| Learning rate | [1e-05, 0.002] | log-uniform | [2.146424382164984e-05, 0.00015056253242260755, 0.0015383157091220989] |
| Weight decay | [1e-05, 0.05] | log-uniform | [0.00014238203224004674, 0.03228686290249271] |
| Clinical target weight λ | [0.45, 1.0] | uniform | [0.6750595250030387, 0.6828295469349166, 0.905236426601243] |

**Selected trial_012 (i/j/k=[2, 0, 0]).** Learning rate 0.0015383157091220989, weight decay 0.00014238203224004674, and λ=0.6750595250030387. VAL selected step 100 of 350 updates at clinical agreement 0.4708.

| Trial | i/j/k | Learning rate | Weight decay | λ | Selected step | VAL Clinical agreement | Selected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| trial_000 | 0/0/0 | 2.146424382164984e-05 | 0.00014238203224004674 | 0.6750595250030387 | 900 | 0.4177 |  |
| trial_001 | 0/0/1 | 2.146424382164984e-05 | 0.00014238203224004674 | 0.6828295469349166 | 900 | 0.4196 |  |
| trial_002 | 0/0/2 | 2.146424382164984e-05 | 0.00014238203224004674 | 0.905236426601243 | 950 | 0.4281 |  |
| trial_003 | 0/1/0 | 2.146424382164984e-05 | 0.03228686290249271 | 0.6750595250030387 | 900 | 0.4177 |  |
| trial_004 | 0/1/1 | 2.146424382164984e-05 | 0.03228686290249271 | 0.6828295469349166 | 900 | 0.4196 |  |
| trial_005 | 0/1/2 | 2.146424382164984e-05 | 0.03228686290249271 | 0.905236426601243 | 950 | 0.4281 |  |
| trial_006 | 1/0/0 | 0.00015056253242260755 | 0.00014238203224004674 | 0.6750595250030387 | 300 | 0.4506 |  |
| trial_007 | 1/0/1 | 0.00015056253242260755 | 0.00014238203224004674 | 0.6828295469349166 | 300 | 0.4509 |  |
| trial_008 | 1/0/2 | 0.00015056253242260755 | 0.00014238203224004674 | 0.905236426601243 | 600 | 0.4621 |  |
| trial_009 | 1/1/0 | 0.00015056253242260755 | 0.03228686290249271 | 0.6750595250030387 | 300 | 0.4506 |  |
| trial_010 | 1/1/1 | 0.00015056253242260755 | 0.03228686290249271 | 0.6828295469349166 | 300 | 0.4509 |  |
| trial_011 | 1/1/2 | 0.00015056253242260755 | 0.03228686290249271 | 0.905236426601243 | 600 | 0.4621 |  |
| trial_012 | 2/0/0 | 0.0015383157091220989 | 0.00014238203224004674 | 0.6750595250030387 | 100 | 0.4708 | Best |
| trial_013 | 2/0/1 | 0.0015383157091220989 | 0.00014238203224004674 | 0.6828295469349166 | 100 | 0.4697 |  |
| trial_014 | 2/0/2 | 0.0015383157091220989 | 0.00014238203224004674 | 0.905236426601243 | 100 | 0.4673 |  |
| trial_015 | 2/1/0 | 0.0015383157091220989 | 0.03228686290249271 | 0.6750595250030387 | 100 | 0.4705 |  |
| trial_016 | 2/1/1 | 0.0015383157091220989 | 0.03228686290249271 | 0.6828295469349166 | 100 | 0.4697 |  |
| trial_017 | 2/1/2 | 0.0015383157091220989 | 0.03228686290249271 | 0.905236426601243 | 100 | 0.4670 |  |

Local results for all trials (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/B/search/results.csv`) · Local selected parameters (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/B/search/best.json`) · Local selected W weights (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/B/search/best_model.pt`) · Local selected learning curve (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/B/search/trial_012/history.csv`)

Checkpoint SHA-256

1c68667b22b759399aeaa337ce28105e29c9888df67c719ebef4e4dcfa89c08f

## Confirmation on three new seeds

| Seed | Selected step | Clinical agreement | Positive preservation | Explicit-negative preservation | positive → negative | negative → positive | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 43 | 350 | 0.4832 | 33.48% | 83.51% | 16.96% | 3.38% | 25.25% |
| 44 | 200 | 0.4685 | 31.30% | 84.65% | 18.70% | 3.55% | 48.92% |
| 45 | 350 | 0.4670 | 32.17% | 85.74% | 21.30% | 3.21% | 53.85% |

The three confirmation runs give 0.4729 ± 0.0090 (mean ± sample standard deviation). With the same hyperparameters at λ=0, the selected checkpoint is the initial W at step 0 and clinical agreement is 0.2534. Search and confirmation share the VAL split. The comparison table uses the search winner, and each repeat retains its own weights.

## VAL with same-text and same-group reports excluded

The main evaluation uses 507 VAL queries. Excluding same-group and identical normalized text leaves 496–506 candidates per query. Clinical agreement averages the two preservation rates and subtracts the mean of the reversal rates. The denominators are 230 reference-positive events and 1,746 explicitly negative events. Shared-positive P@5 uses 158 eligible queries. Explicit-normal P@5 uses a separate subset of 196.

| Metric | B | A | D |
| --- | --- | --- | --- |
| Clinical selection score ↑ | 0.4708 | 0.2534 | 0.5084 |
| Positive preservation ↑ | 28.70% | 10.00% | 33.04% |
| Explicit-negative preservation ↑ | 83.91% | 69.76% | 84.31% |
| positive → explicit negative ↓ | 16.09% | 27.83% | 13.04% |
| explicit negative → positive ↓ | 2.35% | 1.26% | 2.63% |
| positive → blank or uncertain ↓ | 55.22% | 62.17% | 53.91% |
| Shared-positive P@5 ↑ | 26.58% | 12.66% | 31.52% |
| Explicit-normal subgroup P@5 ↑ | 34.39% | 68.06% | 30.00% |
| BERTScore F1 ↑ | 0.9048 | 0.9005 | 0.9035 |
| RadGraph ER F1 ↑ | 0.3219 | 0.2866 | 0.3131 |
| RadGraph complete F1 ↑ | 0.2485 | 0.2009 | 0.2419 |
| Most frequent top-1 report share | 29.39% | 21.10% | 22.09% |
| Distinct top-1 UIDs | 29 | 84 | 40 |

## Full-gallery VAL

| Metric | B |
| --- | --- |
| Clinical selection score | 0.4772 |
| Positive preservation | 29.57% |
| Explicit-negative preservation | 84.25% |
| Shared-positive P@5 | 26.96% |
| BERTScore F1 | 0.9056 |
| RadGraph ER F1 | 0.3282 |
| UID R@1 | 0.99% |
| UID R@5 | 3.16% |
| UID R@10 | 4.73% |
| Median paired rank | 199 |

Clinical B improves clinical agreement and graph-based text agreement over frozen frontal A. It leads this round in BERTScore and RadGraph, while D preserves more automatically labeled positives. B frequently retrieves the same first-ranked report in several confirmation runs.

These are development results. The 13 automatic labels can miss laterality, severity, and timing. Label agreement is related to the training objective, while BERTScore and RadGraph are computed after selection. Grouping used study UIDs as patient proxies and checked duplicate radiographs. Patient-level independence remains unverified.

Local full VAL comparison (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/comparison.csv`) · Local evaluation record (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/execution.json`)
