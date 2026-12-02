# Linear

## Rationale and architecture

Use the linear head as the matched control for nonlinear projection and dynamic fusion. Average the frontal and lateral BiomedCLIP vectors equally and normalize, then apply a bias-free 512 × 512 W and normalize again. The image and text encoders use the same frozen BiomedCLIP.Trainable adapter parameters: 262,144.

## Hyperparameters and training

Use all 2,362 TRAIN studies, AdamW, batch size 64, search seed 42, confirmation seeds 43–45, and up to 1000 updates. Clinical weight is λ=0.905236426601243.

The selected learning rate is 0.00015056253242260755, weight decay is 5.123065034532936e-05, and checkpoint is step 950.

| Trial | Learning rate | Weight decay | Additional objective | Selected step | VAL Clinical agreement | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| grid/0_0 | 0.0001080593215792354 | 5.123065034532936e-05 | Fixed | 950 | 0.4878 | 26.23% |
| grid/0_1 | 0.0001080593215792354 | 0.00014238203224004674 | Fixed | 950 | 0.4878 | 26.23% |
| grid/0_2 | 0.0001080593215792354 | 0.00018776589908254914 | Fixed | 950 | 0.4878 | 26.23% |
| grid/1_0 | 0.00015056253242260755 | 5.123065034532936e-05 | Fixed | 950 | 0.5084 | 22.09% |
| grid/1_1 | 0.00015056253242260755 | 0.00014238203224004674 | Fixed | 950 | 0.5084 | 22.09% |
| grid/1_2 | 0.00015056253242260755 | 0.00018776589908254914 | Fixed | 950 | 0.5084 | 22.09% |
| grid/2_0 | 0.00029125602368012074 | 5.123065034532936e-05 | Fixed | 850 | 0.5011 | 18.54% |
| grid/2_1 | 0.00029125602368012074 | 0.00014238203224004674 | Fixed | 850 | 0.5011 | 18.54% |
| grid/2_2 | 0.00029125602368012074 | 0.00018776589908254914 | Fixed | 850 | 0.5011 | 18.54% |
| grid/3_0 | 0.0007221410071046632 | 5.123065034532936e-05 | Fixed | 150 | 0.4880 | 28.40% |
| grid/3_1 | 0.0007221410071046632 | 0.00014238203224004674 | Fixed | 150 | 0.4880 | 28.40% |
| grid/3_2 | 0.0007221410071046632 | 0.00018776589908254914 | Fixed | 150 | 0.4880 | 28.40% |
| grid/4_0 | 0.0028578120626463047 | 5.123065034532936e-05 | Fixed | 150 | 0.4994 | 31.76% |
| grid/4_1 | 0.0028578120626463047 | 0.00014238203224004674 | Fixed | 150 | 0.4994 | 31.76% |
| grid/4_2 | 0.0028578120626463047 | 0.00018776589908254914 | Fixed | 150 | 0.4994 | 31.76% |

Local trial table (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/grid.csv`) · Local selected checkpoint (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/Linear/grid/1_0/best.pt`)

## VAL results

With unadjusted scores (β=0), clinical agreement is 0.5084, the three-seed mean is 0.4917, RadGraph ER F1 is 0.3131, and the most frequent top-1 share is 22.09%. The preferred scoring setting is β=0, with mean confirmation score 0.4917 and RadGraph ER F1 0.3131.

Selected as Final Model D and evaluated on the locked TEST split.

Local VAL comparison settings (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/rank_9d7ec27ccbd1/final_candidates.csv`) · [Final report results](FINAL_REPORT_RESULTS.md)
