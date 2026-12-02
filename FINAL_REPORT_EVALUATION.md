# Historical validation of the semantic Model D

This record covers the fixed validation evaluation of the step-200 semantic D checkpoint on 2026-11-10.

## What this evaluation establishes

The four matched methods provide an exploratory comparison of lightweight semantic adaptation and show how retrieval goals can differ across metrics.

Semantic D improved automatic finding relevance compared with frozen dual-view retrieval. Frozen frontal retrieval remained stronger on several other metrics, and top-ranked reports still omitted or reversed many findings. These descriptive results do not include a significance test or clinician review.

## Fixed evaluation protocol

- All methods ranked the same 507 VAL reports for the same 507 queries, including each query's original report. The same fixed random order broke ties.
- Compare a random ranker, frozen frontal BiomedCLIP, frozen dual-view equal averaging, and semantic D with a learned W. The image and text encoders are shared.
- The model trained on all 2,362 TRAIN studies. VAL teacher cosine selected update 200. The tables below describe that same validation set after selection.
- Study UIDs served as proxies for grouping, so patient-level independence remains unverified.
- The full Findings and Impression sections were retained, including any non-chest material. The report-content metrics use the reference after rankings are fixed.

### Semantic and clinical report metrics

P@5 is shown as a percentage. BERTScore and RadGraph are reported as raw scores on their 0–1 scales.

| Method | Finding P@5 ↑ | BERTScore F1 ↑ | RadGraph ER F1 ↑ | RadGraph complete F1 ↑ |
|---|---:|---:|---:|---:|
| Random | 8.73% | 0.8893 | 0.2400 | 0.1764 |
| Frozen_frontal | 14.05% | **0.9011** | **0.2912** | **0.2060** |
| Frozen_dual | 17.59% | 0.8903 | 0.2585 | 0.1581 |
| D_semantic | **33.42%** | 0.8926 | 0.2599 | 0.1973 |

Semantic D reached finding P@1/5/10 of 40.51% / 33.42% / 31.39%. These metrics cover 158 queries with at least one explicitly positive reference finding, or 31.16% of the 507 queries. The separately scored explicit-normal group contains 196 queries (38.66%) with No Finding=1 and no positive finding among the 13 labels.

### Normal cases and polarity changes

Positive preservation and positive-to-negative reversal use 230 reference-positive query–finding events as the denominator. Negative-to-positive reversal uses 1,746 explicitly negative events. Each is an event rate.

| Method | Explicit-normal P@5 ↑ | Positive preservation ↑ | Positive → explicit negative ↓ | Explicit negative → positive ↓ |
|---|---:|---:|---:|---:|
| Random | 37.24% | 7.39% | 24.78% | 3.15% |
| Frozen_frontal | **68.16%** | 10.00% | 27.83% | 1.26% |
| Frozen_dual | 11.63% | 14.35% | 26.52% | **1.20%** |
| D_semantic | 42.96% | **34.78%** | **10.87%** | 4.87% |

Of 230 reference-positive events, semantic D preserved **80**, explicitly negated **25**, and left **125** blank or uncertain. Frozen dual-view retrieval preserved 33 and explicitly negated 61. Most reference-positive events were still unpreserved by semantic D at rank 1.

Semantic D reversed **85 of 1,746 explicit negatives (4.87%)** to positive, compared with 21/1,746 (1.20%) for frozen dual, 22/1,746 (1.26%) for frozen frontal, and 55/1,746 (3.15%) for random. These discrepancies are based on automatic labels.

### Secondary exact-study retrieval metrics

| Method | UID R@1 ↑ | UID R@5 ↑ | UID R@10 ↑ | Median paired rank ↓ |
|---|---:|---:|---:|---:|
| Random | 0.20% | 1.18% | 1.97% | 256 |
| Frozen_frontal | 0.59% | 3.94% | 5.13% | 197 |
| Frozen_dual | 0.39% | 1.58% | 3.75% | 204 |
| D_semantic | **2.56%** | **7.50%** | **11.24%** | **130** |

UID metrics measure whether the exact paired report is recovered. Relevant reports from other studies can improve content-based metrics.

## Interpretation

1. **Some metrics improved over frozen dual-view retrieval.** Finding P@5 rose from 17.59% to 33.42% (+15.82 percentage points using unrounded values), positive preservation from 14.35% to 34.78%, and positive-to-negative reversal fell from 26.52% to 10.87%.
2. **The gains vary by metric.** Semantic D exceeded frozen dual-view BERTScore by about 0.0022 and random by about 0.0033. Frozen frontal had higher BERTScore, both RadGraph scores, and explicit-normal P@5. RadGraph ER was nearly tied with frozen dual-view retrieval, and RadGraph complete rose.
3. **More positive matches can coexist with more reversals.** Sharing one positive finding is compatible with disagreement on other findings. Repeated normal phrasing could also affect aggregate text scores. These explanations would require case-level or clinician review to confirm.
4. **This comparison measures the combined adaptation.** Adding W and semantic supervision together improves some measures. A matched W trained on paired loss alone would be needed to estimate the effect of the teacher target separately.

## Evaluation limits

**The relevance rule is broad.** Finding P@K includes the 158 references with at least one explicit positive and rewards sharing any positive finding among the 13, including Support Devices. The 196 explicitly normal queries are evaluated separately. Laterality, severity, temporal changes, and clinician-rated relevance require additional evaluation.

**BERTScore depends on the setup.** This evaluation used FacebookAI/roberta-base layer 10, idf=False, rescale_with_baseline=False, use_fast_tokenizer=False, and revision e2da8e2f811d1448a5b465c236feacd80ffbac7b. Scores depend on token truncation, model settings, and the cohort. BERTScore and teacher cosine measure report text, while the radiographs provide separate evidence.

**All three content metrics rely on automatic text processing.** CheXbert can make label errors and distinguishes blank or uncertain from explicit negative. The official RadGraph-XL graph cache and radgraph 0.1.18 scorer match entity text, status, and relation presence for ER. The complete score additionally matches relation type and target text. Both remain sensitive to extraction and matching errors.

**This is a development-set result.** Selection used the same small validation cohort, the gallery contains the paired reports, and patient independence is unverified. This run did not assess TEST, an external cohort, or clinician ratings. The new-image demo uses a different gallery of 2,362 TRAIN reports.

## Summary for the report

### Evaluation

We evaluated the selected D_semantic checkpoint against frozen frontal BiomedCLIP, frozen dual-view mean fusion, and a fixed random-ranking baseline. All methods used the same 507 validation queries and 507 validation reports, including each query's paired reference. Finding P@K marked a report as relevant when it shared at least one explicitly positive CheXbert finding with the reference across 13 finding heads. This metric was averaged over 158 positive-reference queries (31.16% coverage); 196 explicitly normal queries were evaluated separately. We additionally measured Top-1 BERTScore, RadGraph ER and complete F1, positive-finding preservation, and explicit polarity transitions. Paired-UID recall was secondary. These are automated agreement proxies rather than physician-rated usefulness.

### Results

D_semantic increased finding P@5 from 17.59% for frozen dual-view fusion to 33.42%, while improving positive-finding preservation from 14.35% to 34.78%. However, its BERTScore of 0.8926 and RadGraph ER F1 of 0.2599 did not exceed the frozen frontal baseline (0.9011 and 0.2912). Of 230 reference-positive label events, 80 remained positive, 25 became explicitly negative, and 125 became blank or uncertain. Conversely, 85 of 1,746 reference-negative events became positive, a higher rate than all three baselines. These mixed results indicate improved finding overlap without establishing uniformly better semantic or clinical agreement.

| Method | Finding P@5 (%) | BERTScore F1 | RadGraph ER F1 | RadGraph complete F1 |
|---|---:|---:|---:|---:|
| Random | 8.73 | 0.8893 | 0.2400 | 0.1764 |
| Frozen frontal | 14.05 | 0.9011 | 0.2912 | 0.2060 |
| Frozen dual | 17.59 | 0.8903 | 0.2585 | 0.1581 |
| D_semantic | 33.42 | 0.8926 | 0.2599 | 0.1973 |

### Limitations and conclusion

The validation set was previously used for checkpoint selection; no independent test evaluation or statistical significance analysis was performed. Study UIDs served as grouping proxies, so patient-level independence was not independently verified. Shared-positive-label relevance is permissive and does not assess all findings, laterality, severity, or temporal changes. Raw BERTScore settings and RadGraph variants prevent direct comparison with differently configured published results. Automatic labelers and graph extractors introduce further uncertainty. The present comparisons also do not isolate the contribution of the semantic loss from that of training the projection. Our results support a course-project retrieval prototype and an analysis of metric trade-offs, rather than demonstrated clinical utility.

## Saved evaluation sources

The items below are paths in the local evaluation bundle.

- comparison.csv (`outputs/dual_view_retrieval/runs/semantic_fusion_v3/D_semantic_01_00/evaluation_v2/comparison.csv`) contains the four methods' metrics.
- metric_protocol.json (`outputs/dual_view_retrieval/runs/semantic_fusion_v3/D_semantic_01_00/evaluation_v2/metric_protocol.json`) records the queries, relevance rule, denominators, and input identities.
- bertscore_protocol.json (`outputs/dual_view_retrieval/runs/semantic_fusion_v3/D_semantic_01_00/evaluation_v2/val/bertscore_protocol.json`) records BERTScore settings.
- radgraph_protocol.json (`outputs/dual_view_retrieval/runs/semantic_fusion_v3/D_semantic_01_00/evaluation_v2/radgraph_protocol.json`) describes the graph cache, scorer, and limits.
- complete.json (`outputs/dual_view_retrieval/runs/semantic_fusion_v3/D_semantic_01_00/evaluation_v2/complete.json`) and execution_note.json (`outputs/dual_view_retrieval/runs/semantic_fusion_v3/D_semantic_01_00/evaluation_v2/execution_note.json`) record completion of one VAL evaluation.
