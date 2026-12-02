# Case-specific retrieval with frozen BiomedCLIP

2026-12-01

## Findings

**Keep Final D at rank 1 and diversify ranks 2–5.** On 507 historical TEST studies, finding-guided diversity increased top-five positive coverage from **50.81% to 58.87%**, covering 146 of 248 reference-positive events instead of 126. The first-ranked report was identical for every query. Explicit reversals across the five results also rose from **4.69% to 5.14%**.

Reranking the first report by predicted findings increased positive preservation from **32.26% to 36.69%**, raised explicit negative-to-positive reversals from **3.38% to 4.54%**, and reduced RadGraph ER from **0.3101 to 0.3052**. The paired interval for the clinical agreement gain crosses zero. Final D retains the first rank.

## Shortlist headroom

Final D preserves 33.04% of reference-positive events at rank 1 on 507 VAL studies. An oracle that reads the reference would reach 47.83% with the existing top five, 55.65% with the top ten, and 68.26% with the top 20. Requiring no extra explicit reversals reduces the top-five and top-20 ceilings to 46.09% and 66.96%, respectively. These are retrospective ceilings using query references. [Shortlist oracle results](diagnostics/val_shortlist_oracle.json)

## Methods

| Method | Evidence | Change |
| --- | --- | --- |
| Clinical finding reranking | A predictor trained on frozen image vectors and the candidates' 13 automatic labels | Reward agreement with the query image among D's top 20 eligible reports |
| Candidate specificity calibration | Each candidate's similarity distribution across TRAIN images | Adjust the top ten scores for candidates that score highly for many queries |
| Diverse top five | Final D cosine and pairwise text similarity | Keep the first report and select four more among the top 50 while reducing duplicate text and overlap |
| Finding-guided top five | Predicted positives, candidate states, and text embeddings | Keep the first report and reward uncovered predicted findings when selecting four more among the top 50 |
| Training objective variants | Original clinical soft targets, positive preservation reward, and batch repetition penalty | Continue training the original W and compare with an equal-step original-loss control |

All methods retain frozen BiomedCLIP image and text encoders. A small linear head predicts findings from frozen image vectors. Candidate labels are indexed in advance and inference uses the query image and gallery. Three grouped TRAIN folds select settings before VAL. The study compares 115 ranking configurations and eight continuation configurations at 125, 350, and 750 updates. Locked continuation settings train with four seeds. Historical TEST ranking uses the same frozen settings. Local ranking selection (`outputs/dual_view_retrieval/runs/finding_aware_20261130/ranking/selection.json`) · Local training selection (`outputs/dual_view_retrieval/runs/finding_aware_20261130/adapt/selection.json`) · Local TEST protocol (`outputs/dual_view_retrieval/runs/finding_aware_20261130/test_protocol.json`)

## Historical TEST comparison

Top-1 content metrics exclude same-group and identical-text candidates. Top-five positive coverage gives credit if at least one of the five reports preserves a reference-positive event. The list reversal rate divides explicit reversals by five times the number of known reference events. Top-1 concentration measures how many queries share the most frequent first-ranked report.

| Method | Top-1 clinical agreement ↑ | Top-1 positive preservation ↑ | Top-1 negative → positive ↓ | Top-five positive coverage ↑ | Top-five reversal rate ↓ | Most frequent top-1 share ↓ | RadGraph ER ↑ | BERTScore ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Final Model D | 0.4532 | 32.26% | 3.38% | 50.81% | 4.69% | 39.25% | 0.3101 | 0.9016 |
| Clinical finding reranking | 0.4651 | 36.69% | 4.54% | 53.23% | 4.61% | 38.07% | 0.3052 | 0.9005 |
| Candidate specificity calibration | 0.4588 | 34.68% | 3.38% | 53.23% | 4.77% | 32.94% | 0.2968 | 0.8987 |
| Diverse top five | 0.4532 | 32.26% | 3.38% | 56.45% | 4.93% | 39.25% | 0.3101 | 0.9016 |
| Finding-guided top five | 0.4532 | 32.26% | 3.38% | 58.87% | 5.14% | 39.25% | 0.3101 | 0.9016 |

Paired 95% bootstrap intervals resample study groups with fixed weights and gallery. The intervals are unadjusted for multiple comparisons.

- **Finding-guided top five** gains **8.06 percentage points** of positive coverage (CI **[+4.74, +11.60]**), with **0.45 points** more explicit reversals (CI **[+0.26, +0.65]**). Text diversity alone gains 5.65 coverage points and adds 0.24 reversal points.
- **Clinical finding reranking** gains **4.44 percentage points** of first-ranked positive preservation (CI **[+0.42, +8.49]**). First-ranked clinical agreement rises by 0.0119 (CI **[−0.0155, +0.0411]**). VAL also gains positive preservation and has more negative-to-positive reversals.
- **Candidate specificity calibration** reduces the most frequent first-ranked share from 39.25% to 32.94% and increases distinct first-ranked reports from 40 to 53. RadGraph ER falls from 0.3101 to 0.2968, and VAL clinical agreement falls from 0.5084 to 0.4771.

In the continuation experiment, the positive reward scores 0.4906 across four seeds on VAL, versus 0.4901 for a 350-update original-loss control and 0.5084 for Final D. The most frequent top-1 share is 42.21% versus 22.09% for Final D. A repetition penalty reduces concentration with 750 updates from 29.78% to 25.00%, while clinical agreement falls from 0.4948 to 0.4777.

## Interpretation

For a multi-report display, retaining the first result and diversifying the other four increases coverage with a measured increase in reversals. For single-report retrieval, Final D balances clinical agreement, structural matching, and polarity errors in this comparison. List-level coverage can credit one report for a finding while another report in the list contradicts it. These automatic metrics use the historical IU X-Ray cohort. Laterality, severity, and clinical usefulness need separate evaluation.

Local VAL results (`outputs/dual_view_retrieval/runs/finding_aware_20261130/val_all.csv`) · Local TEST results (`outputs/dual_view_retrieval/runs/finding_aware_20261130/test_results.csv`) · Local paired intervals (`outputs/dual_view_retrieval/runs/finding_aware_20261130/test_paired.json`) · Local per-query rankings (`outputs/dual_view_retrieval/runs/finding_aware_20261130/test_rankings.csv`)

## Reproduction

Run these commands from the repository root with the project Conda environment active and the required local artifacts available.

```text
python experiments/finding_aware_retrieval/adapt.py
python experiments/finding_aware_retrieval/rerank.py
python experiments/finding_aware_retrieval/validate.py
python experiments/finding_aware_retrieval/confirm_test.py
```
