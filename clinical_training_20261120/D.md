# Model D · Dual view with W

2026-11-20 · [Clinical training notebook](../Chest_Xray_Retrieval_Clinical_Training.ipynb)

## Architecture

Frontal and lateral radiographs from one study → shared frozen BiomedCLIP encoder → normalize each vector → equal mean → normalize → bias-free 512 × 512 W → L2 normalization → cosine similarity against frozen BiomedCLIP report vectors → retrieve existing reports.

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

**Selected trial_008 (i/j/k=[1, 0, 2]).** Learning rate 0.00015056253242260755, weight decay 0.00014238203224004674, and λ=0.905236426601243. VAL selected step 950 of 1000 updates at clinical agreement 0.5084.

| Trial | i/j/k | Learning rate | Weight decay | λ | Selected step | VAL Clinical agreement | Selected |
| --- | --- | --- | --- | --- | --- | --- | --- |
| trial_000 | 0/0/0 | 2.146424382164984e-05 | 0.00014238203224004674 | 0.6750595250030387 | 0 | 0.3351 |  |
| trial_001 | 0/0/1 | 2.146424382164984e-05 | 0.00014238203224004674 | 0.6828295469349166 | 0 | 0.3351 |  |
| trial_002 | 0/0/2 | 2.146424382164984e-05 | 0.00014238203224004674 | 0.905236426601243 | 0 | 0.3351 |  |
| trial_003 | 0/1/0 | 2.146424382164984e-05 | 0.03228686290249271 | 0.6750595250030387 | 0 | 0.3351 |  |
| trial_004 | 0/1/1 | 2.146424382164984e-05 | 0.03228686290249271 | 0.6828295469349166 | 0 | 0.3351 |  |
| trial_005 | 0/1/2 | 2.146424382164984e-05 | 0.03228686290249271 | 0.905236426601243 | 0 | 0.3351 |  |
| trial_006 | 1/0/0 | 0.00015056253242260755 | 0.00014238203224004674 | 0.6750595250030387 | 500 | 0.4713 |  |
| trial_007 | 1/0/1 | 0.00015056253242260755 | 0.00014238203224004674 | 0.6828295469349166 | 500 | 0.4719 |  |
| trial_008 | 1/0/2 | 0.00015056253242260755 | 0.00014238203224004674 | 0.905236426601243 | 950 | 0.5084 | Best |
| trial_009 | 1/1/0 | 0.00015056253242260755 | 0.03228686290249271 | 0.6750595250030387 | 500 | 0.4713 |  |
| trial_010 | 1/1/1 | 0.00015056253242260755 | 0.03228686290249271 | 0.6828295469349166 | 500 | 0.4722 |  |
| trial_011 | 1/1/2 | 0.00015056253242260755 | 0.03228686290249271 | 0.905236426601243 | 950 | 0.5081 |  |
| trial_012 | 2/0/0 | 0.0015383157091220989 | 0.00014238203224004674 | 0.6750595250030387 | 350 | 0.4961 |  |
| trial_013 | 2/0/1 | 0.0015383157091220989 | 0.00014238203224004674 | 0.6828295469349166 | 350 | 0.4961 |  |
| trial_014 | 2/0/2 | 0.0015383157091220989 | 0.00014238203224004674 | 0.905236426601243 | 450 | 0.5025 |  |
| trial_015 | 2/1/0 | 0.0015383157091220989 | 0.03228686290249271 | 0.6750595250030387 | 450 | 0.4964 |  |
| trial_016 | 2/1/1 | 0.0015383157091220989 | 0.03228686290249271 | 0.6828295469349166 | 450 | 0.4991 |  |
| trial_017 | 2/1/2 | 0.0015383157091220989 | 0.03228686290249271 | 0.905236426601243 | 450 | 0.5029 |  |

Local results for all trials (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/D/search/results.csv`) · Local selected parameters (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/D/search/best.json`) · Local selected W weights (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/D/search/best_model.pt`) · Local selected learning curve (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/D/search/trial_008/history.csv`)

Checkpoint SHA-256

dc3eaf2223665262c240ef8acf2a8575b7fe790f1a2f0b96b75a296fe52d85dd

## Confirmation on three new seeds

| Seed | Selected step | Clinical agreement | Positive preservation | Explicit-negative preservation | positive → negative | negative → positive | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 43 | 550 | 0.4844 | 30.87% | 84.77% | 15.65% | 3.09% | 45.36% |
| 44 | 1000 | 0.4973 | 32.61% | 82.88% | 13.04% | 2.98% | 31.36% |
| 45 | 750 | 0.4935 | 32.17% | 83.91% | 14.35% | 3.04% | 39.45% |

The three confirmation runs give 0.4917 ± 0.0066 (mean ± sample standard deviation). With the same hyperparameters at λ=0, the selected checkpoint is the initial W at step 0 and clinical agreement is 0.3351. Search and confirmation share the VAL split. The comparison table uses the search winner, and each repeat retains its own weights.

## VAL with same-text and same-group reports excluded

The main evaluation uses 507 VAL queries. Excluding same-group and identical normalized text leaves 496–506 candidates per query. Clinical agreement averages the two preservation rates and subtracts the mean of the reversal rates. The denominators are 230 reference-positive events and 1,746 explicitly negative events. Shared-positive P@5 uses 158 eligible queries. Explicit-normal P@5 uses a separate subset of 196.

| Metric | D | C | Historical V3 D | B |
| --- | --- | --- | --- | --- |
| Clinical selection score ↑ | 0.5084 | 0.3351 | 0.3342 | 0.4708 |
| Positive preservation ↑ | 33.04% | 13.91% | 28.26% | 28.70% |
| Explicit-negative preservation ↑ | 84.31% | 81.27% | 55.67% | 83.91% |
| positive → explicit negative ↓ | 13.04% | 26.96% | 12.17% | 16.09% |
| explicit negative → positive ↓ | 2.63% | 1.20% | 4.93% | 2.35% |
| positive → blank or uncertain ↓ | 53.91% | 59.13% | 59.57% | 55.22% |
| Shared-positive P@5 ↑ | 31.52% | 16.96% | 31.77% | 26.58% |
| Explicit-normal subgroup P@5 ↑ | 30.00% | 11.63% | 42.76% | 34.39% |
| BERTScore F1 ↑ | 0.9035 | 0.8899 | 0.8893 | 0.9048 |
| RadGraph ER F1 ↑ | 0.3131 | 0.2557 | 0.2396 | 0.3219 |
| RadGraph complete F1 ↑ | 0.2419 | 0.1550 | 0.1754 | 0.2485 |
| Most frequent top-1 report share | 22.09% | 54.04% | 4.93% | 29.39% |
| Distinct top-1 UIDs | 40 | 30 | 164 | 29 |

## Full-gallery VAL

| Metric | D |
| --- | --- |
| Clinical selection score | 0.5111 |
| Positive preservation | 33.48% |
| Explicit-negative preservation | 84.42% |
| Shared-positive P@5 | 32.28% |
| BERTScore F1 | 0.9036 |
| RadGraph ER F1 | 0.3148 |
| UID R@1 | 0.39% |
| UID R@5 | 4.14% |
| UID R@10 | 6.90% |
| Median paired rank | 182 |

## Historical comparison and trade-offs

Historical V3 D_semantic uses the same equal-view fusion and W. It mixes paired InfoNCE with teacher cross-entropy using weight 0.3011662863159199, teacher temperature 0.06128100156217449, and student temperature 0.07. AdamW uses learning rate 0.0001, decay 0.0001, batch size 64, and seed 42. Training reaches step 450 and teacher cosine selects step 200.

On eligible alternative reports, clinical D preserves more positives and negatives and reverses fewer explicit negatives to positive. Positive-to-negative reversals rise slightly, explicit-normal P@5 falls, and concentration increases. D leads on clinical agreement. B scores slightly higher on BERTScore and RadGraph.

These are development results. The 13 automatic labels can miss laterality, severity, and timing. Label agreement is related to the training objective, while BERTScore and RadGraph are computed after selection. Grouping used study UIDs as patient proxies and checked duplicate radiographs. Patient-level independence remains unverified.

Local full VAL comparison (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/comparison.csv`) · Local evaluation record (`outputs/dual_view_retrieval/runs/clinical_copy_20261120/plan_260b2b66527c/execution.json`)
