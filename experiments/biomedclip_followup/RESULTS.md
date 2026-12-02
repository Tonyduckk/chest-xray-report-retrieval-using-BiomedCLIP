# BiomedCLIP dual-view retrieval follow-up experiments

On 2026-11-22, the comparison retained clinical Final D. It averages the frontal and lateral BiomedCLIP vectors, applies a learned 512 × 512 projection, and scores full report embeddings. The variants improved individual measures, but the two preselected challengers fell short of the combined replacement criteria.

## Individual improvements

- Increasing polarity-reversal costs improved clinical agreement over the matched retraining for all four seeds. The mean rose from 0.4883 to 0.5032. First-ranked results became more concentrated and mean RadGraph ER F1 fell from 0.3097 to 0.3002.
- Clipping the contribution of learned clinical projections produced the highest mean clinical agreement on VAL (0.5084) and 36.2% positive preservation. Mean RadGraph ER F1 was 0.2940 and the most frequent result accounted for 37.9% of first ranks. This ranking is exploratory across the full set of VAL comparisons.
- On the fixed original D weights, section-wise report encoding raised clinical agreement to 0.5269 and reduced positive-to-negative reversals from 13.04% to 8.26%. RadGraph ER fell from 0.3131 to 0.2458 and BERTScore from 0.9035 to 0.8889. Label-based agreement and other report-content measures can move in different directions.
- On fixed D, clipping clinical adjustments increased positive preservation from 33.04% to 34.35% and reduced the most frequent top-1 share from 22.09% to 21.30%. Clinical agreement rose by 0.0020 (paired 95% CI [−0.0150, +0.0191]), with small declines in RadGraph ER and BERTScore.

## Data, selection, and validation

The search divides the original 2,362 TRAIN studies into three folds. Study groups and equal normalized texts stay together. Stage one compares 38 configurations at 250, 550, and 950 updates for 342 fold-level evaluations. A further 28 configurations followed the trade-offs observed in TRAIN. Settings were locked before this round read VAL metrics. Some variants reuse the first stage's parameters and weights.

Full TRAIN yields 88 checkpoints or ranking configurations across 22 methods and four seeds. Reranking variants share training trajectories. Higher reversal costs and weaker clinical projection scores were the two nominated challengers. Selection maximized fold-level clinical agreement under limits for positive preservation, teacher cosine, and concentration. Final comparisons also used the paired clinical gain, four-seed mean, RadGraph, BERTScore, and concentration thresholds. Stage-one protocol (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/protocol.json`) · Follow-up protocol (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/tradeoff/protocol.json`)

All VAL comparisons use the same 507 queries and 507 candidates. The primary protocol and inner-fold selection exclude same-group and identical-text reports. Clinical agreement averages the positive and explicit-negative preservation rates and subtracts the mean reversal rate, pooling events by polarity. RadGraph ER measures entity text, state, and relation presence. BERTScore measures contextual similarity. Concentration is computed by UID and also recorded by normalized text. Full-gallery UID Recall@5 is stored separately.

The experiment keeps the full report and 13 automatic findings. Inference uses images and the gallery. Clinical projections are learned on TRAIN, and query references are available only to the scorer. Among VAL studies, 158 have at least one automatically labeled positive and 349 have none. Original D RadGraph ER is 0.2351 and 0.3485 for the two groups. The cohort uses study groups and image duplication checks as identity proxies. VAL has been reused, and 117 of its reference texts also appeared in TRAIN. This follow-up uses no new TEST results.

## VAL results for all settings

The historical D checkpoint scored 0.5084 in clinical agreement, with 33.0% positive and 84.3% explicit-negative preservation, 0.3131 RadGraph ER F1, 0.9035 BERTScore F1, and 22.1% top-1 concentration. The table reports four-seed means. The first row is the matched retraining control with the same batch order and TRAIN-only step selection.

| Training or ranking change | Clinical agreement mean ± SD | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share |
| --- | --- | --- | --- | --- | --- | --- |
| [Matched linear D retraining](cards/control.md) | 0.4883 ± 0.0061 | 31.0% | 84.3% | 0.3097 | 0.9039 | 38.1% |
| [Unequal frontal and lateral fusion](cards/view_weight.md) | 0.4781 ± 0.0030 | 32.1% | 83.8% | 0.3069 | 0.9038 | 39.6% |
| [View-specific projections](cards/view_specific.md) | 0.4725 ± 0.0117 | 32.4% | 81.5% | 0.3022 | 0.9025 | 26.2% |
| [Random view dropout during training](cards/view_dropout.md) | 0.4877 ± 0.0098 | 30.7% | 84.9% | 0.3111 | 0.9043 | 43.0% |
| [Aspect-ratio padding to retain the full radiograph](cards/whole_frame.md) | 0.4871 ± 0.0056 | 31.4% | 84.2% | 0.3126 | 0.9042 | 40.7% |
| [Global and mean patch embedding fusion](cards/patch_mean.md) | 0.4805 ± 0.0107 | 30.2% | 84.4% | 0.3109 | 0.9038 | 38.5% |
| [Section-wise and full-report embedding fusion](cards/sections.md) | 0.4307 ± 0.0102 | 29.7% | 79.6% | 0.3042 | 0.9024 | 42.4% |
| [Inverse-frequency weighting for rare findings](cards/rare_findings.md) | 0.4832 ± 0.0089 | 30.5% | 84.3% | 0.3108 | 0.9038 | 37.8% |
| [Clinical target temperature and reversal penalties](cards/polarity_cost.md) | 0.5032 ± 0.0112 | 35.0% | 83.6% | 0.3002 | 0.9025 | 41.6% |
| [Separating high-scoring contradictory reports](cards/hard_negative.md) | 0.4540 ± 0.0142 | 25.7% | 83.7% | 0.2850 | 0.8984 | 55.9% |
| [Exponential moving average of training weights](cards/weight_average.md) | 0.4891 ± 0.0034 | 31.0% | 84.6% | 0.3084 | 0.9034 | 34.5% |
| [LoRA on the final BiomedCLIP visual MLP](cards/visual_lora.md) | 0.4802 ± 0.0069 | 30.8% | 84.4% | 0.3041 | 0.9037 | 44.3% |
| [LoRA on the final BiomedCLIP text projection](cards/text_lora.md) | 0.4787 ± 0.0217 | 35.3% | 79.7% | 0.2804 | 0.8976 | 30.1% |
| [LoRA on both encoder tails](cards/both_lora.md) | 0.4681 ± 0.0279 | 33.7% | 79.4% | 0.2803 | 0.8978 | 27.8% |
| [Learned projections for 13 clinical findings](cards/clinical_axes.md) | 0.4313 ± 0.0066 | 32.3% | 71.6% | 0.2629 | 0.8961 | 13.3% |
| [Retrieval assisted by similar training studies](cards/neighbor.md) | 0.4745 ± 0.0110 | 29.9% | 86.1% | 0.3139 | 0.9061 | 52.4% |
| [Penalty for reports that score highly across training images](cards/hub_penalty.md) | 0.4740 ± 0.0090 | 30.2% | 83.4% | 0.3045 | 0.9028 | 33.0% |
| [Joint learning rate and weight decay search](cards/optimizer.md) | 0.4791 ± 0.0082 | 31.7% | 83.4% | 0.3091 | 0.9034 | 30.0% |
| [Reduced influence of learned clinical projections](cards/gentle_axes.md) | 0.4837 ± 0.0024 | 35.2% | 77.6% | 0.2868 | 0.8997 | 20.9% |
| [Clinical reranking within a semantic shortlist](cards/shortlist_axes.md) | 0.4814 ± 0.0025 | 35.4% | 77.4% | 0.2868 | 0.8997 | 20.8% |
| [Clipped clinical score adjustment](cards/bounded_axes.md) | 0.5084 ± 0.0100 | 36.2% | 82.3% | 0.2940 | 0.9012 | 37.9% |
| [Average of three independently trained linear projections](cards/seed_soup.md) | 0.4987 ± 0.0076 | 35.0% | 82.9% | 0.2954 | 0.9013 | 35.5% |

## Paired comparison on the fixed original D checkpoint

After reviewing the comparison above, apply ten portable changes selected in TRAIN to the same original W, queries, and gallery. The exploratory intervals use 6,000 paired group resamples with fixed weights, gallery, and labels. They are unadjusted for the ten comparisons.

| Change | Clinical agreement | Positive preservation | Explicit-negative preservation | RadGraph ER F1 | BERTScore F1 | Most frequent top-1 share | Clinical difference and 95% CI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original D | 0.5084 | 33.0% | 84.3% | 0.3131 | 0.9035 | 22.1% | +0.0000 [+0.0000, +0.0000] |
| Unequal frontal and lateral fusion | 0.4751 | 29.6% | 83.7% | 0.3188 | 0.9043 | 30.6% | -0.0333 [-0.0611, -0.0080] |
| Aspect-ratio padding to retain the full radiograph | 0.4921 | 30.9% | 84.5% | 0.3136 | 0.9038 | 33.9% | -0.0162 [-0.0479, +0.0135] |
| Global and mean patch embedding fusion | 0.4670 | 28.7% | 85.8% | 0.3158 | 0.9057 | 56.8% | -0.0414 [-0.0822, -0.0042] |
| Section-wise and full-report embedding fusion | 0.5269 | 34.8% | 82.2% | 0.2458 | 0.8889 | 25.2% | +0.0186 [-0.0079, +0.0464] |
| Retrieval assisted by similar training studies | 0.4833 | 29.6% | 86.1% | 0.3168 | 0.9057 | 43.0% | -0.0250 [-0.0567, +0.0073] |
| Penalty for reports that score highly across training images | 0.4846 | 30.4% | 83.0% | 0.3069 | 0.9022 | 18.9% | -0.0238 [-0.0461, -0.0048] |
| Learned projections for 13 clinical findings | 0.4332 | 32.6% | 71.1% | 0.2637 | 0.8953 | 10.7% | -0.0751 [-0.1084, -0.0442] |
| Reduced influence of learned clinical projections | 0.4809 | 34.8% | 78.0% | 0.2904 | 0.8993 | 20.3% | -0.0275 [-0.0562, -0.0003] |
| Clinical reranking within a semantic shortlist | 0.4857 | 35.7% | 77.8% | 0.2888 | 0.8992 | 18.5% | -0.0227 [-0.0505, +0.0040] |
| Clipped clinical score adjustment | 0.5104 | 34.3% | 83.0% | 0.3048 | 0.9019 | 21.3% | +0.0020 [-0.0150, +0.0191] |

## Findings

On 507 validation studies, stronger penalties for contradictory findings improved mean clinical agreement from 0.4883 to 0.5032 across four matched training seeds. Mean RadGraph ER F1 fell from 0.3097 to 0.3002. Applying section-wise report encoding to the original checkpoint gave the largest exploratory increase in 13-finding agreement (0.5084 to 0.5269), while RadGraph ER F1 fell from 0.3131 to 0.2458. We therefore retained the original dual-view linear BiomedCLIP model. These comparisons use automatic report measures on a previously used validation set.

The experiments cover preprocessing, view and report representations, training objectives, optimization, encoder-tail adaptation, and reranking. End-to-end training, other parameter settings, external paired chest radiographs, new clinician labels, and independent external validation remain open.

Local four-seed results (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/all_seeds.csv`) · Local fixed-weight results (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/fixed_W/results.csv`) · Local challenger decisions and paired intervals (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/decision.json`) · Local inference checks (`outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/raw_image_checks.json`)

The encoder-tail and weight-averaging variants draw on LoRA and model soups. [BiomedCLIP](https://arxiv.org/abs/2303.00915) · [LoRA](https://arxiv.org/abs/2106.09685) · [Model soups](https://arxiv.org/abs/2203.05422)
