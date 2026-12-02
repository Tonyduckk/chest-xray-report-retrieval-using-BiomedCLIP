# ViewResidual

## Rationale and architecture

Learn view-specific corrections before combining the frontal and lateral representations. Keep the equal-view fusion path. Compute separate 512→64→512 GELU residuals for frontal and lateral vectors, average them, and add them to the fused vector. The parameter budget matches the post-fusion residual. The image and text encoders use the same frozen BiomedCLIP.Trainable adapter parameters: 131,072.

## Hyperparameters and training

Use all 2,362 TRAIN studies, AdamW, batch size 64, search seed 42, confirmation seeds 43–45, and up to 1000 updates. Clinical weight is λ=0.905236426601243.

The selected learning rate is 0.0007221410071046632, weight decay is 5.123065034532936e-05, and checkpoint is step 500.

| Trial | Learning rate | Weight decay | Additional objective | Selected step | VAL Clinical agreement | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| grid/0_0 | 0.0001080593215792354 | 5.123065034532936e-05 | Fixed | 0 | 0.3351 | 54.04% |
| grid/0_1 | 0.0001080593215792354 | 0.00014238203224004674 | Fixed | 0 | 0.3351 | 54.04% |
| grid/0_2 | 0.0001080593215792354 | 0.00018776589908254914 | Fixed | 0 | 0.3351 | 54.04% |
| grid/1_0 | 0.00015056253242260755 | 5.123065034532936e-05 | Fixed | 1000 | 0.4849 | 39.05% |
| grid/1_1 | 0.00015056253242260755 | 0.00014238203224004674 | Fixed | 1000 | 0.4849 | 39.05% |
| grid/1_2 | 0.00015056253242260755 | 0.00018776589908254914 | Fixed | 1000 | 0.4849 | 39.05% |
| grid/2_0 | 0.00029125602368012074 | 5.123065034532936e-05 | Fixed | 600 | 0.4869 | 32.74% |
| grid/2_1 | 0.00029125602368012074 | 0.00014238203224004674 | Fixed | 600 | 0.4869 | 32.74% |
| grid/2_2 | 0.00029125602368012074 | 0.00018776589908254914 | Fixed | 600 | 0.4869 | 32.74% |
| grid/3_0 | 0.0007221410071046632 | 5.123065034532936e-05 | Fixed | 500 | 0.4911 | 39.05% |
| grid/3_1 | 0.0007221410071046632 | 0.00014238203224004674 | Fixed | 500 | 0.4911 | 39.05% |
| grid/3_2 | 0.0007221410071046632 | 0.00018776589908254914 | Fixed | 500 | 0.4911 | 39.05% |
| grid/4_0 | 0.0028578120626463047 | 5.123065034532936e-05 | Fixed | 450 | 0.4714 | 42.60% |
| grid/4_1 | 0.0028578120626463047 | 0.00014238203224004674 | Fixed | 450 | 0.4723 | 43.00% |
| grid/4_2 | 0.0028578120626463047 | 0.00018776589908254914 | Fixed | 450 | 0.4742 | 42.60% |

Local trial table (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/grid.csv`) · Local selected checkpoint (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/ViewResidual/grid/3_0/best.pt`)

## VAL results

With unadjusted scores (β=0), clinical agreement is 0.4911, the three-seed mean is 0.4912, RadGraph ER F1 is 0.3068, and the most frequent top-1 share is 39.05%. The preferred scoring setting is β=0, with mean confirmation score 0.4912 and RadGraph ER F1 0.3068.

Retain this method as a VAL comparison. Overall selection also requires meeting the clinical, RadGraph, and concentration thresholds.

Local VAL comparison settings (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/rank_9d7ec27ccbd1/final_candidates.csv`) · [Final report results](FINAL_REPORT_RESULTS.md)
