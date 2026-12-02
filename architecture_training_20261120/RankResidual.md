# RankResidual

## Rationale and architecture

Optimize expected clinical reward to give the top-ranked report more direct supervision. Project the fused views through the selected frozen W and normalize. Add a 512→64→512 GELU residual scaled by 0.5. A zero residual reproduces the original D. The image and text encoders use the same frozen BiomedCLIP.Trainable adapter parameters: 65,536.

## Hyperparameters and training

Use all 2,362 TRAIN studies, AdamW, batch size 64, search seed 42, confirmation seeds 43–45, and up to 600 updates. Compute clinical reward from explicit TRAIN label agreement and reversals. Use weighted softmax temperature 0.025 and a soft-target cross-entropy coefficient of 0.15. Train up to 600 updates, validate every 25 updates, and select the highest clinical score within the concentration limit.

The selected learning rate is 0.0001080593215792354, weight decay is 0.00014238203224004674, and checkpoint is step 0.

| Trial | Learning rate | Weight decay | Additional objective | Selected step | VAL Clinical agreement | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| g_000 | 0.0001080593215792354 | 0.00014238203224004674 | τ=0.025, CE=0.15 | 0 | 0.5084 | 22.09% |
| g_001 | 0.0001080593215792354 | 0.00014238203224004674 | τ=0.025, CE=0.4 | 0 | 0.5084 | 22.09% |
| g_010 | 0.0001080593215792354 | 0.00014238203224004674 | τ=0.05, CE=0.15 | 0 | 0.5084 | 22.09% |
| g_011 | 0.0001080593215792354 | 0.00014238203224004674 | τ=0.05, CE=0.4 | 0 | 0.5084 | 22.09% |
| g_100 | 0.00029125602368012074 | 0.00014238203224004674 | τ=0.025, CE=0.15 | 0 | 0.5084 | 22.09% |
| g_101 | 0.00029125602368012074 | 0.00014238203224004674 | τ=0.025, CE=0.4 | 0 | 0.5084 | 22.09% |
| g_110 | 0.00029125602368012074 | 0.00014238203224004674 | τ=0.05, CE=0.15 | 0 | 0.5084 | 22.09% |
| g_111 | 0.00029125602368012074 | 0.00014238203224004674 | τ=0.05, CE=0.4 | 0 | 0.5084 | 22.09% |
| g_200 | 0.0007221410071046632 | 0.00014238203224004674 | τ=0.025, CE=0.15 | 0 | 0.5084 | 22.09% |
| g_201 | 0.0007221410071046632 | 0.00014238203224004674 | τ=0.025, CE=0.4 | 0 | 0.5084 | 22.09% |
| g_210 | 0.0007221410071046632 | 0.00014238203224004674 | τ=0.05, CE=0.15 | 0 | 0.5084 | 22.09% |
| g_211 | 0.0007221410071046632 | 0.00014238203224004674 | τ=0.05, CE=0.4 | 0 | 0.5084 | 22.09% |
| g_300 | 0.0028578120626463047 | 0.00014238203224004674 | τ=0.025, CE=0.15 | 0 | 0.5084 | 22.09% |
| g_301 | 0.0028578120626463047 | 0.00014238203224004674 | τ=0.025, CE=0.4 | 0 | 0.5084 | 22.09% |
| g_310 | 0.0028578120626463047 | 0.00014238203224004674 | τ=0.05, CE=0.15 | 0 | 0.5084 | 22.09% |
| g_311 | 0.0028578120626463047 | 0.00014238203224004674 | τ=0.05, CE=0.4 | 0 | 0.5084 | 22.09% |

Local trial table (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/rank_9d7ec27ccbd1/grid.csv`) · Local selected checkpoint (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/rank_9d7ec27ccbd1/g_000/best.pt`)

## VAL results

With unadjusted scores (β=0), clinical agreement is 0.5084, the three-seed mean is 0.5084, RadGraph ER F1 is 0.3131, and the most frequent top-1 share is 22.09%. The preferred scoring setting is β=0, with mean confirmation score 0.5084 and RadGraph ER F1 0.3131.

The selected checkpoint was step 0, which reproduces the original clinical D. The residual yields no measured gain here.

Local VAL comparison settings (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/rank_9d7ec27ccbd1/final_candidates.csv`) · [Final report results](FINAL_REPORT_RESULTS.md)
