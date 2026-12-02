# Historical model summary: V3 semantic D

The archived V3 D_semantic run selected update 200. Its checkpoint is stored locally at `outputs/dual_view_retrieval/runs/semantic_fusion_v3/D_semantic_01_00/best.pt`. See [Final D results](architecture_training_20261120/FINAL_REPORT_RESULTS.md) for the model used in the main notebook.

## Architecture and training

Frontal and lateral views from one study → shared frozen BiomedCLIP encoder → normalize each view → equal-weight average and normalization → bias-free 512 × 512 W → normalize → cosine scoring against frozen BiomedCLIP report embeddings.

Training updates W's 262,144 parameters. The loss is (1−λ) × paired InfoNCE + λ × semantic soft-target cross-entropy, with λ=0.3011662863159199, student temperature 0.07, and teacher temperature 0.06128100156217449. The frozen S-PubMedBert encoder supplies training targets and VAL selection scores. Inference needs only the image query and gallery.

Training used all 2,362 TRAIN studies, AdamW with a learning rate and weight decay of 1e-4, and batch size 64. Training stopped after 450 updates and VAL teacher cosine selected update 200.

## Fixed validation evaluation on 2026-11-10

The saved evaluation reads the image and text features, BERTScore pairs, and RadGraph graphs to score four methods on the same 507 VAL queries and 507 candidate reports. Reference reports and their labels are used after ranking. Five array tests, syntax and notebook checks, and artifact hash checks passed.

| Metric | D_semantic | Frozen dual view | Frozen frontal | Random |
|---|---:|---:|---:|---:|
| Automatic finding P@1 | 40.51% | 20.89% | 12.66% | 8.86% |
| Automatic finding P@5 | 33.42% | 17.59% | 14.05% | 8.73% |
| Automatic finding P@10 | 31.39% | 14.62% | 11.77% | 8.80% |
| Positive preservation ↑ | 34.78% | 14.35% | 10.00% | 7.39% |
| Positive → explicit negative ↓ | 10.87% | 26.52% | 27.83% | 24.78% |
| Positive → blank or uncertain ↓ | 54.35% | 59.13% | 62.17% | 67.83% |
| Explicit negative → positive ↓ | 4.87% | 1.20% | 1.26% | 3.15% |
| Explicit-normal P@5 | 42.96% | 11.63% | 68.16% | 37.24% |
| BERTScore F1 (raw) | 0.8926 | 0.8903 | 0.9011 | 0.8893 |
| RadGraph ER F1 (partial) | 0.2599 | 0.2585 | 0.2912 | 0.2400 |
| RadGraph complete F1 | 0.1973 | 0.1581 | 0.2060 | 0.1764 |
| UID Recall@1 | 2.56% | 0.39% | 0.59% | 0.20% |
| UID Recall@5 | 7.50% | 1.58% | 3.94% | 1.18% |
| UID Recall@10 | 11.24% | 3.75% | 5.13% | 1.97% |
| Median paired rank ↓ | 130 | 204 | 197 | 256 |

Finding P@K covers 158 queries with at least one explicit positive finding (31.16%). A candidate is relevant if it shares any of the 13 positive findings, including Support Devices. The separate explicit-normal subgroup contains 196 queries (38.66%) with No Finding=1 and no positive findings.

Of 230 reference-positive events at rank 1, semantic D preserved 80, reversed 25 to explicit negative, and returned blank or uncertain for 125. Of 1,746 explicitly negative events, 85 reversed to positive. BERTScore and RadGraph average across all 507 queries.

BERTScore uses RoBERTa-base layer 10 with idf=False and rescale_with_baseline=False. Its 0.8926 measures text similarity. RadGraph uses cached official RadGraph-XL graphs and the 0.1.18 scorer. The complete score checks relation types and target tokens in addition to the partial ER criteria.

## Interpretation

The trained adapter preserved more positive findings and reversed fewer positives to explicit negative than the frozen dual-view baseline. It also reversed more negatives to positive. Frozen frontal retrieval led on explicit-normal P@5, BERTScore, and both RadGraph scores. Semantic D's BERTScore was about 0.0033 above random.

The semantic objective uses report embeddings and a paired loss. Negation and clinical relations receive no explicit supervision in this version. Repeated templates, retained non-chest report content, and the limited projection could affect results. The comparison changed W and the loss together, so the individual effect of semantic supervision remains unmeasured.

These are descriptive results on a validation set used for earlier selection. Patient-level independence is unverified, and the gallery includes matched and repeated reports. The new-image demo uses a gallery of 2,362 TRAIN reports.

The local comparison.csv (`outputs/dual_view_retrieval/runs/semantic_fusion_v3/D_semantic_01_00/evaluation_v2/comparison.csv`) and complete.json record this evaluation. See the [expanded evaluation notes](FINAL_REPORT_EVALUATION.md) for details.

Historical teacher cosine Top-1 was 0.9472647905. The earlier five-label known-only micro-F1 and macro-F1 were 0.4494382022 and 0.3792840493, respectively.

## Optional notebook search

The main notebook includes the split, A/B/C/D configurations, training loop, hyperparameter search, repeats, VAL evaluation, and held-out TEST comparison. Optional B and D searches sample NumPy ranges and save each trial and the current best. The default grid has eight trials per trainable model.

The optional search selects using the average of positive and explicit-negative preservation. The historical D in this document was selected using teacher cosine. See the [hyperparameter search guide](HP_SEARCH_GUIDE.md) for the optional workflow.
