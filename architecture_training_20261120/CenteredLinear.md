# CenteredLinear

## Rationale and architecture

Test whether suppressing shared directions and frequently retrieved candidates reduces first-rank concentration. Average the frontal and lateral BiomedCLIP vectors equally and normalize, then apply a bias-free 512 × 512 W and normalize again. The image and text encoders use the same frozen BiomedCLIP.Trainable adapter parameters: 262,144.

## Hyperparameters and training

Use all 2,362 TRAIN studies, AdamW, batch size 64, search seed 42, confirmation seeds 43–45, and up to 1000 updates. Center both views and report embeddings using TRAIN means scaled by 0.65. Reweight each target distribution by the inverse candidate prior to the power 0.0 and renormalize. The clinical weight is λ=0.905236426601243.

The selected learning rate is 0.0028578120626463047, weight decay is 0.00014238203224004674, and checkpoint is step 450.

| Trial | Learning rate | Weight decay | Additional objective | Selected step | VAL Clinical agreement | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.0001080593215792354 | 0.00014238203224004674 | Fixed | 1000 | 0.4743 | 36.69% |
| 1 | 0.00015056253242260755 | 0.00014238203224004674 | Fixed | 1000 | 0.4724 | 42.21% |
| 2 | 0.00029125602368012074 | 0.00014238203224004674 | Fixed | 800 | 0.4726 | 42.01% |
| 3 | 0.0007221410071046632 | 0.00014238203224004674 | Fixed | 400 | 0.4650 | 53.45% |
| 4 | 0.0028578120626463047 | 0.00014238203224004674 | Fixed | 450 | 0.4893 | 49.51% |

Local trial table (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/grid.csv`) · Local selected checkpoint (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/CenteredLinear/grid/4/best.pt`)

## VAL results

With unadjusted scores (β=0), clinical agreement is 0.4893, the three-seed mean is 0.4847, RadGraph ER F1 is 0.3087, and the most frequent top-1 share is 49.51%. The preferred scoring setting is β=0, with mean confirmation score 0.4847 and RadGraph ER F1 0.3087.

Retain this method as a VAL comparison. Overall selection also requires meeting the clinical, RadGraph, and concentration thresholds.

Local VAL comparison settings (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/rank_9d7ec27ccbd1/final_candidates.csv`) · [Final report results](FINAL_REPORT_RESULTS.md)
