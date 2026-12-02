# Final chest X-ray report retrieval results

[Clinical training notebook](../Chest_Xray_Retrieval_Clinical_Training.ipynb) · Local frozen protocol (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/final/protocol.json`) · Local Final D weights (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/final/final_model.pt`)

## Architecture search and selection

All 116 search configurations retain the same frozen BiomedCLIP image and text encoders. Selected hyperparameters were confirmed with independent seeds. Before TEST, new candidates had to meet the prior clinical D's mean clinical score and RadGraph ER F1 and satisfy report-concentration limits. A residual initialized from D and selected at step zero reproduces the original ranking.

| Architecture | β=0 search score | β=0 confirmation mean | RadGraph ER | Most frequent top-1 share |
| --- | --- | --- | --- | --- |
| [Linear](Linear.md) | 0.5084 | 0.4917 | 0.3131 | 22.09% |
| [AnchoredResidual](AnchoredResidual.md) | 0.5084 | Reproduces original D (step 0) | 0.3131 | 22.09% |
| [AnchoredMildBalance](AnchoredMildBalance.md) | 0.5084 | Reproduces original D (step 0) | 0.3131 | 22.09% |
| [AnchoredSharper](AnchoredSharper.md) | 0.5084 | Reproduces original D (step 0) | 0.3131 | 22.09% |
| [RankResidual](RankResidual.md) | 0.5084 | Reproduces original D (step 0) | 0.3131 | 22.09% |
| [Residual](Residual.md) | 0.5041 | 0.4936 | 0.3169 | 44.18% |
| [ViewResidual](ViewResidual.md) | 0.4911 | 0.4912 | 0.3068 | 39.05% |
| [BalancedLinear](BalancedLinear.md) | 0.4916 | 0.4886 | 0.2820 | 27.02% |
| [Gate](Gate.md) | 0.4960 | 0.4847 | 0.2915 | 20.12% |
| [CenteredLinear](CenteredLinear.md) | 0.4893 | 0.4847 | 0.3087 | 49.51% |
| [CenteredResidual](CenteredResidual.md) | 0.4940 | 0.4799 | 0.3065 | 39.64% |
| [BalancedResidual](BalancedResidual.md) | 0.4778 | 0.4759 | 0.2700 | 13.61% |
| [CenteredBalancedResidual](CenteredBalancedResidual.md) | 0.4831 | 0.4624 | 0.2734 | 20.71% |

Final Model D retains the earlier clinical D's linear architecture and objective. The controlled architecture experiments and held-out TEST comparison support keeping this configuration.

## Held-out test results

Each method ranks the same gallery for 507 IU X-Ray TEST studies. The primary evaluation excludes reports from the same group and reports with identical normalized text. Clinical agreement averages the two preservation rates and subtracts the average of the two reversal rates. The denominators are 248 reference-positive events and 1,718 explicitly negative events.

| Model | Clinical agreement ↑ | Positive preservation ↑ | Explicit-negative preservation ↑ | Positive → explicit negative ↓ | Explicit negative → positive ↓ | Shared-positive P@5 ↑ | Explicit-normal P@5 ↑ | RadGraph ER F1 ↑ | BERTScore F1 ↑ | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Frozen frontal BiomedCLIP | 0.2708 | 14.11% | 70.55% | 27.82% | 2.68% | 15.61% | 74.97% | 0.2756 | 0.8948 | 22.88% |
| Frozen dual-view BiomedCLIP | 0.2470 | 10.08% | 64.90% | 24.60% | 0.99% | 9.39% | 22.77% | 0.2445 | 0.8879 | 21.70% |
| Clinical Model B | 0.4058 | 28.63% | 75.84% | 20.16% | 3.14% | 25.85% | 42.87% | 0.3073 | 0.9031 | 55.62% |
| Historical V3 semantic D | 0.2978 | 27.82% | 48.60% | 12.90% | 3.96% | 33.54% | 50.77% | 0.2191 | 0.8851 | 5.52% |
| Final Model D | 0.4532 | 32.26% | 78.70% | 16.94% | 3.38% | 32.80% | 34.87% | 0.3101 | 0.9016 | 39.25% |

| Control | Final D clinical score minus control | Paired 95% CI |
| --- | --- | --- |
| Frozen frontal BiomedCLIP | +0.1824 | [+0.1279, +0.2379] |
| Frozen dual-view BiomedCLIP | +0.2062 | [+0.1513, +0.2599] |
| Clinical Model B | +0.0474 | [+0.0075, +0.0878] |
| Historical V3 semantic D | +0.1554 | [+0.1074, +0.2015] |

Both frozen BiomedCLIP controls have positive differences in favor of Final D, with paired intervals above zero. The bootstrap resamples query groups while keeping the gallery fixed.

| Model | Full-gallery UID R@1 | Full-gallery UID R@5 | Full-gallery UID R@10 | Median paired rank |
| --- | --- | --- | --- | --- |
| Frozen frontal BiomedCLIP | 1.58% | 4.14% | 6.31% | 200 |
| Frozen dual-view BiomedCLIP | 0.79% | 1.97% | 3.55% | 212 |
| Clinical Model B | 0.39% | 3.35% | 4.73% | 198 |
| Historical V3 semantic D | 1.58% | 6.51% | 10.65% | 151 |
| Final Model D | 0.79% | 3.35% | 5.72% | 179 |

Local TEST metrics (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/final/comparison.csv`) · Local paired differences (`outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/final/paired_differences.csv`) · [A–D comparison figure](../presentation/ABCD_Test_Metrics.png)

## Relation to published work

CXR-RePaiR-R independently encodes a radiograph and candidate reports, ranks by vector similarity, and evaluates clinical content. This project uses that retrieval setup to study dual-view fusion and a linear adaptation of frozen BiomedCLIP trained on report compatibility. [CXR-RePaiR, §3.1 and §3.5](https://proceedings.mlr.press/v158/endo21a/endo21a.pdf) · [BiomedCLIP](https://pubmed.ncbi.nlm.nih.gov/42932457/)

The reported gains use the same IU TEST comparison against frozen BiomedCLIP and earlier project checkpoints. Endo et al. used different corpora. CLFIR reports exact-study retrieval on IU, and RadIR evaluates retrieval on MIMIC-IR. These studies give context for the task. [CLFIR](https://www.mdpi.com/2076-3417/16/1/470) · [RadIR](https://papers.miccai.org/miccai-2025/paper/1160_paper.pdf)

## Related work and project scope

Endo et al. (2021) used CLIP to rank existing radiology reports given a chest radiograph. This project uses the same retrieval formulation with frozen BiomedCLIP (Zhang et al., 2025), equal frontal–lateral fusion, and a linear projection trained on soft report-compatibility targets. The primary evaluation ranks alternative reports in a shared held-out IU X-Ray gallery after excluding reports from the same study group and reports with identical normalized text. [Endo et al.](https://proceedings.mlr.press/v158/endo21a.html) · [Zhang et al.](https://pubmed.ncbi.nlm.nih.gov/42932457/)

## Results paragraph for the final report

The selected model retained equal frontal–lateral fusion and a single bias-free 512 × 512 visual projection trained with clinical soft targets. The additional gate, nonlinear adapters and score corrections did not satisfy the combined validation criteria. We evaluated the locked models on 507 held-out IU chest radiograph studies with a shared report gallery, excluding reports with identical normalized text or the same data group from the primary evaluation. The final model scored 0.4532 on the 13-finding agreement measure, compared with 0.2708 for frozen frontal BiomedCLIP and 0.2470 for the frozen two-view model. The paired score difference from the matched two-view control was +0.2062 (95% CI +0.1513 to +0.2599). RadGraph ER F1 was 0.3101 compared with 0.2756 and 0.2445, respectively. The most frequent retrieved report accounted for 39.25% of top-ranked results. Exact study recall is reported separately.

The agreement measure is based on automatic report labels that also informed training. RadGraph and BERTScore provide complementary text comparisons, without expert assessment of the radiographs. Potential patient overlap was assessed using study-identity proxies and duplicate-image groups, so patient-level independence could not be independently verified. The test interval covers paired differences across the held-out query groups for this fixed gallery.
