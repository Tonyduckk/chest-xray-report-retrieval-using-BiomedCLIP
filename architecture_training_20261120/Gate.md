# Gate

## Rationale and architecture

Allow the model to adjust the weight of each view for each study. Concatenate the views and apply Linear(1024,1) followed by tanh to keep the frontal share within 0.15–0.85. Fuse by these weights, apply W, and normalize. The image and text encoders use the same frozen BiomedCLIP.Trainable adapter parameters: 263,169.

## Hyperparameters and training

Use all 2,362 TRAIN studies, AdamW, batch size 64, search seed 42, confirmation seeds 43–45, and up to 1000 updates. Clinical weight is λ=0.905236426601243.

The selected learning rate is 0.0007221410071046632, weight decay is 5.123065034532936e-05, and checkpoint is step 450.

| Trial | Learning rate | Weight decay | Additional objective | Selected step | VAL Clinical agreement | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| grid/0_0 | 0.0001080593215792354 | 5.123065034532936e-05 | Fixed | 800 | 0.4812 | 34.52% |
| grid/0_1 | 0.0001080593215792354 | 0.00014238203224004674 | Fixed | 800 | 0.4812 | 34.52% |
| grid/0_2 | 0.0001080593215792354 | 0.00018776589908254914 | Fixed | 800 | 0.4812 | 34.52% |
| grid/1_0 | 0.00015056253242260755 | 5.123065034532936e-05 | Fixed | 950 | 0.4870 | 26.23% |
| grid/1_1 | 0.00015056253242260755 | 0.00014238203224004674 | Fixed | 950 | 0.4870 | 26.23% |
| grid/1_2 | 0.00015056253242260755 | 0.00018776589908254914 | Fixed | 950 | 0.4870 | 26.23% |
| grid/2_0 | 0.00029125602368012074 | 5.123065034532936e-05 | Fixed | 850 | 0.4874 | 17.75% |
| grid/2_1 | 0.00029125602368012074 | 0.00014238203224004674 | Fixed | 850 | 0.4874 | 17.75% |
| grid/2_2 | 0.00029125602368012074 | 0.00018776589908254914 | Fixed | 850 | 0.4874 | 17.75% |
| grid/3_0 | 0.0007221410071046632 | 5.123065034532936e-05 | Fixed | 450 | 0.4960 | 20.12% |
| grid/3_1 | 0.0007221410071046632 | 0.00014238203224004674 | Fixed | 450 | 0.4960 | 20.12% |
| grid/3_2 | 0.0007221410071046632 | 0.00018776589908254914 | Fixed | 450 | 0.4960 | 20.12% |
| grid/4_0 | 0.0028578120626463047 | 5.123065034532936e-05 | Fixed | 450 | 0.4821 | 25.05% |
| grid/4_1 | 0.0028578120626463047 | 0.00014238203224004674 | Fixed | 450 | 0.4821 | 25.05% |
| grid/4_2 | 0.0028578120626463047 | 0.00018776589908254914 | Fixed | 450 | 0.4821 | 25.05% |

Local trial table (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/grid.csv`) · Local selected checkpoint (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/Gate/grid/3_0/best.pt`)

## VAL results

With unadjusted scores (β=0), clinical agreement is 0.4960, the three-seed mean is 0.4847, RadGraph ER F1 is 0.2915, and the most frequent top-1 share is 20.12%. The preferred scoring setting is β=0, with mean confirmation score 0.4847 and RadGraph ER F1 0.2915.

Retain this method as a VAL comparison. Overall selection also requires meeting the clinical, RadGraph, and concentration thresholds.

Local VAL comparison settings (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/rank_9d7ec27ccbd1/final_candidates.csv`) · [Final report results](FINAL_REPORT_RESULTS.md)
