# Exploratory BiomedCLIP retrieval experiments

The target was one locked model reaching at least **50%** top-1 clinical agreement and **35%** RadGraph ER F1 on the original 507 IU X-Ray TEST studies. All variants retain BiomedCLIP for image and report encoding. TRAIN folds and VAL guide selection before evaluation on historical TEST. The main notebook uses Final D.

## Methods and VAL results

| Method | Clinical agreement ↑ | RadGraph ER F1 ↑ | Positive preservation ↑ | Most frequent top-1 share ↓ |
|---|---:|---:|---:|---:|
| Final Model D | 50.84% | 31.31% | 33.04% | 22.09% |
| Frozen region–sentence matching | **51.02%** | 31.39% | 32.61% | 27.42% |
| Trained region–sentence matching (three-seed mean) | 44.84% | 28.17% | 30.00% | 10.39% |
| Global RadGraph element prediction | 47.84% | 33.02% | 30.43% | 34.32% |
| Global graph and finding prediction | 50.65% | 34.52% | **33.48%** | 43.39% |
| Regional graph elements (three-seed mean) | 49.27% | 34.59% | 30.14% | 61.60% |
| Per-study graph weighting | 48.59% | 34.34% | 30.87% | 46.15% |
| Similar-study report voting | 46.17% | 34.49% | 24.35% | 20.32% |
| Similar-study report voting + D | 48.06% | **35.10%** | 25.22% | 66.27% |

- **Region–sentence matching** pools 16 regions per view and encodes reports by sentence. Match sentences to the most similar region or pool similarities smoothly. The trained projections and training steps were selected within TRAIN. All three trained seeds performed below the frozen version. [FILIP](https://arxiv.org/abs/2111.07783) · [LIMITR](https://arxiv.org/abs/2303.11755) · [Training code](regional.py) · Local VAL results (`outputs/dual_view_retrieval/runs/local_evidence_20261201/region/val.csv`)
- **Graph element prediction** fits element probabilities from the two image vectors. Elements contain an entity phrase, assertion status, and a relation-presence flag. Expected graph overlap scores each candidate, and the joint variant adds predictions for 13 findings. Three TRAIN folds compared 432 settings and selected two inference configurations. [Code](atom_experiment.py) · Local selection (`outputs/dual_view_retrieval/runs/local_evidence_20261201/atoms/selection.json`) · Local VAL results (`outputs/dual_view_retrieval/runs/local_evidence_20261201/atoms/val.csv`)
- **Regional graph prediction and adaptive weighting** test region features for graph element probabilities and adjust scoring using the predicted probability of any positive finding. Regional prediction approaches 35% mean RadGraph ER F1 across three seeds, with concentrated first ranks. Adaptive weighting does not improve both primary metrics. [Regional prediction](spatial_atoms.py) · [Adaptive weighting](adaptive_atoms.py)
- **Similar-study voting** uses neighbors among training images. Their reports vote for candidates by RadGraph and clinical compatibility. Three TRAIN folds compared 144 settings. Voting alone spreads first ranks. Adding Final D reaches the VAL RadGraph target with lower clinical agreement and positive preservation. Exclude the 359 TRAIN studies with text shared with VAL, leaving 2,003 studies in the neighbor bank. [Code](neighbor_reports.py) · Local VAL results (`outputs/dual_view_retrieval/runs/local_evidence_20261201/neighbor_reports_clean/val.csv`)

## Fixed historical TEST comparison

Select the global graph element and finding predictor by VAL clinical agreement, graph overlap, and concentration. It concatenates both image embeddings and reranks 140 eligible Final D candidates with `D cosine + 0.4 × expected RadGraph ER + 0.085 × clinical evidence`. Locked weights, graph predictors, and finding predictors are used for TEST.

| Metric | Final Model D | Graph and finding prediction | Change (percentage points) |
|---|---:|---:|---:|
| Clinical agreement ↑ | 45.32% | **46.98%** | +1.66 |
| RadGraph ER F1 ↑ | 31.01% | **33.81%** | +2.79 |
| Positive preservation ↑ | **32.26%** | 30.65% | −1.61 |
| Explicit-negative preservation ↑ | 78.70% | **81.32%** | +2.62 |
| Positive → explicit negative ↓ | 16.94% | **15.32%** | −1.61 |
| Explicit negative → positive ↓ | 3.38% | **2.68%** | −0.70 |
| Most frequent top-1 share ↓ | **39.25%** | 45.36% | +6.11 |
| Full-gallery UID Recall@5 ↑ | 3.35% | 3.75% | +0.39 |

Clinical agreement and ER F1 are **3.02** and **1.19** percentage points below target. The paired bootstrap 95% intervals for changes over Final D are [−1.83, +5.37] and [+1.94, +3.68] percentage points. The clinical agreement gain comes from negative matching. Among 248 positives, preservation falls from 80 to 76 and explicit negation falls from 42 to 38. The two most frequent normal-summary results account for 281 cases under D and 321 under the variant, which may partly explain the RadGraph increase. On 59 multi-positive cases, preserved events fall from 55 to 51 and explicit reversals rise from 15 to 19.

[Confirmation code](confirm.py) · Local TEST protocol (`outputs/dual_view_retrieval/runs/local_evidence_20261201/test/protocol.json`) · Local results (`outputs/dual_view_retrieval/runs/local_evidence_20261201/test/comparison.csv`) · Local paired intervals (`outputs/dual_view_retrieval/runs/local_evidence_20261201/test/paired_95ci.csv`)

## Data audit

Content metrics exclude candidates from the same group and those with identical normalized text. In a separate cross-split audit, 117 VAL and 118 TEST queries share normalized text with a TRAIN report. TRAIN and the evaluation splits have disjoint study groups. The study UID remains a patient proxy. These results compare automatic report metrics on the same cohort, with patient-level independence and external generalization unverified.

The original paired manifest excludes 450 single-view studies. Of these, 84 have text matching VAL or TEST. The remaining 366 include 226 frontal and 140 lateral studies. None of the 466 source images for the 450 studies share decoded RGB pixels with the 2,085 VAL and TEST projections. Twelve of the 366 share text with original TRAIN reports and are grouped together for folds. The audit uses study identifiers and exact pixel matching.

Extract global, regional, and report-sentence features for the 366 studies with frozen BiomedCLIP and retain missing-view masks. A reproducibility sample against the previous TRAIN cache has minimum cosine similarity above 0.9999998. The initial results use the original paired cohort. [Extraction code](single_view_data.py) · Local audit (`outputs/dual_view_retrieval/runs/local_evidence_20261201/single_view/complete.json`)

## Single-view controls and fixed TEST

Extract CheXbert and RadGraph annotations for the extra 366 TRAIN reports. A direct match-quality model learns clinical preservation and graph overlap for report pairs from their BiomedCLIP inputs. Fit on 2,003 paired studies after filtering VAL text matches, with or without the 366 single-view studies. The image kernel normalizes over available views. Both models share the VAL gallery and ranking settings.

| VAL method | Clinical agreement ↑ | RadGraph ER F1 ↑ | Positive preservation ↑ | Most frequent top-1 share ↓ |
|---|---:|---:|---:|---:|
| Final Model D | 50.84% | 31.31% | 33.04% | 22.09% |
| Direct match quality | 52.02% | 31.46% | 41.74% | 12.43% |
| Direct match quality + D, with single views | 53.07% | 32.40% | 40.43% | 26.63% |
| Joint ranking with paired views | 48.64% | 34.65% | 32.61% | 9.27% |
| Joint ranking with single views | 49.95% | 34.83% | 33.04% | 9.07% |
| Joint ranking + clinical filter, with single views | 50.77% | 33.91% | 39.57% | 8.68% |
| View masking with paired views (three-seed mean) | 51.10% | 34.39% | 32.46% | 55.36% |
| View masking with single views (three-seed mean) | 50.74% | 33.93% | 34.06% | 44.71% |
| Learned ranker (three-seed ensemble) | 50.40% | 31.01% | 44.78% | 25.64% |
| Per-study strategy selection | **50.02%** | **35.32%** | 34.35% | 14.40% |

Per-study strategy selection picks from four branches emphasizing clinical findings, joint score, clinical filtering, or graph agreement. Its selector trains on out-of-fold candidates from three TRAIN folds. Once the two VAL thresholds were reached, replay the saved VAL ranks and lock the settings before evaluation on the 507 historical TEST queries.

| Historical TEST | Clinical agreement ↑ | RadGraph ER F1 ↑ | Positive preservation ↑ | Most frequent top-1 share ↓ |
|---|---:|---:|---:|---:|
| Final Model D | 45.32% | 31.01% | 32.26% | 39.25% |
| Graph and finding prediction | 46.98% | **33.81%** | 30.65% | 45.36% |
| Per-study strategy selection | **48.17%** | 33.56% | **34.68%** | **29.39%** |

The selector remains **1.83** and **1.44** percentage points below the two TEST targets. Paired changes over Final D are +2.85 and +2.54 points, with 95% intervals [−1.26, +6.97] and [+1.57, +3.56]. Positive-to-negative reversal falls from 16.94% to 13.31%, and the number of distinct top results rises from 40 to 73. Full-gallery Recall@5 and BERTScore were not recomputed for this method. Final D remains the main notebook model.

Local single-view control (`outputs/dual_view_retrieval/runs/local_evidence_20261201/augment_utility/val.csv`) · [Selector code](specialist_router.py) · Local historical TEST results (`outputs/dual_view_retrieval/runs/local_evidence_20261201/specialist_router/test/comparison.csv`)

## Graph semantics, image similarity, and per-study selection

Build a semantic report kernel from BiomedCLIP entity phrases aggregated by positive, negative, uncertain, and relation states. Select it and the matched exact-element control using three TRAIN folds. A separate image metric uses both views to learn patient-study distance, with higher weight for rare positives and explicit positive reversals. Neighbor reports then vote for candidates. The candidate selector predicts preservation and reversals for the four branches.

| VAL method | Clinical agreement ↑ | RadGraph ER F1 ↑ | Positive preservation ↑ | Most frequent top-1 share ↓ |
|---|---:|---:|---:|---:|
| Final Model D | 50.84% | 31.31% | 33.04% | 22.09% |
| Exact-element control | 46.07% | 34.35% | 30.87% | 11.83% |
| Assertion-aware semantic graph kernel | 47.17% | 34.05% | 31.74% | 8.09% |
| Frozen-image neighbors | 47.98% | 35.29% | 24.78% | 26.43% |
| Learned image similarity | **50.33%** | **35.90%** | 34.78% | 24.26% |
| Predict preservation and reversals (three-seed ensemble) | 48.26% | 35.89% | 30.43% | 14.79% |
| Learned image similarity with paired view masking | 49.36% | 35.46% | 33.91% | 27.42% |
| Learned image similarity with single-view training | 49.61% | 35.73% | 33.48% | 26.04% |
| Learned image similarity with single-view training and bank | 49.32% | 35.70% | 33.48% | 27.02% |

An oracle with access to the reference can select from the four proposed candidates with 58.55% clinical agreement and 40.55% RadGraph ER F1 on VAL. The gap from the learned selector is larger for automatically labeled positive cases. The oracle measures available headroom within the fixed candidates.

The learned image metric uses 2,003 fixed TRAIN studies, 192-D PCA, a 96-D projection, and 115 training neighbors. Select using three TRAIN folds and replay all locked VAL ranks before scoring the same configuration on historical TEST.

| Historical TEST | Clinical agreement ↑ | RadGraph ER F1 ↑ | Positive preservation ↑ | Positive → explicit negative ↓ | Most frequent top-1 share ↓ |
|---|---:|---:|---:|---:|---:|
| Final Model D | 45.32% | 31.01% | 32.26% | 16.94% | 39.25% |
| Per-study strategy selection | 48.17% | 33.56% | 34.68% | 13.31% | **29.39%** |
| Learned image similarity | **48.27%** | **34.15%** | 29.84% | **10.48%** | 45.17% |

The learned metric falls 1.73 and 0.85 points short of the two TEST targets. Paired 95% intervals against Final D are [−0.92, +6.99] and [+2.07, +4.26] percentage points. Across 248 positives, explicit reversals fall from 42 to 26 and preserved positives fall from 80 to 74. First-ranked results are more concentrated.

[Entity-semantic kernel](typed_graph_kernel.py) · [Learned image metric](supervised_neighbors.py) · [Candidate selector](finding_router.py) · Local locked TEST results (`outputs/dual_view_retrieval/runs/supervised_neighbors_20261201/test/comparison.csv`)

Randomly masking one view lets the image metric also train on real single-view studies. Among the three conditions, using single views during training alone gives the strongest joint VAL result. All three conditions fall short of meeting both targets at once. The benefit depends on the training masking rate. Local single-view and bank results (`outputs/dual_view_retrieval/runs/masked_neighbors_20261201/val.csv`)

Compare shared image distance with separate clinical and graph distances. Each uses neighbor averaging, kernel regression, or their blend. Shared kernel regression reaches **50.13% / 35.95%** on VAL, and the separate metrics reach 49.36% / 35.71%. Locked shared regression reaches **45.72% / 34.51%** on historical TEST, with RadGraph improvement of +3.49 points (95% CI [+2.47, +4.57]). It preserves 23.79% of positives and returns one report first for 57.40% of queries. The two locked distance experiments share 2,003 preselected TRAIN cases. They share no study groups with TEST, and 50 TEST queries have normalized text matching TRAIN.

Local image metric controls (`outputs/dual_view_retrieval/runs/local_evidence_20261201/dual_metric_neighbors/val.csv`) · Local locked kernel regression TEST (`outputs/dual_view_retrieval/runs/local_evidence_20261201/dual_metric_neighbors/test/comparison.csv`)

## Local image prompts and probability calibration

Use frozen BiomedCLIP text features for positive and negative prompts for 13 findings. The regional version learns a small visual adapter and compares prompts with regional and whole-image features, with a global-only control. Both use audited single-view studies and select within three TRAIN folds. Their fixed three-seed ensembles share the same neighbor graph score.

Calibrate positive and negative probabilities separately and learn a blend of local prompts and image neighbors from out-of-fold TRAIN predictions. Two other controls use regional feature means and standard deviations, or learn image prototypes from studies that support and contradict each candidate report.

| VAL method | Clinical agreement ↑ | RadGraph ER F1 ↑ | Positive preservation ↑ | Most frequent top-1 share ↓ |
|---|---:|---:|---:|---:|
| Final Model D | 50.84% | 31.31% | 33.04% | 22.09% |
| Learned image similarity | 50.33% | 35.90% | 34.78% | 24.26% |
| Global finding prediction (three-seed ensemble) | 48.47% | 36.11% | 29.13% | 27.81% |
| Global and local prompts (three-seed ensemble) | 49.48% | 36.38% | 30.87% | 29.19% |
| Calibrated finding probability fusion | 49.67% | 36.34% | 31.74% | 28.40% |
| Logistic stacking | 48.86% | 36.45% | 28.70% | 31.16% |
| Global statistics probe | 52.84% | 33.76% | 35.65% | 47.53% |
| Global and regional statistics probe | 53.23% | 34.02% | 36.52% | 48.13% |
| Report support prototypes | 38.94% | 27.35% | 26.52% | 2.37% |
| Report support and contradiction prototypes | 36.56% | 27.01% | 21.74% | 3.16% |

One local prompt seed meets both VAL targets, while the declared three-seed ensemble stays below 50% clinical agreement. Calibration raises positive micro AP from 32.30% to 34.06%, and the top-1 agreement remains below target. The regional statistics probe improves positive preservation but falls short of the graph target. Report prototypes diversify the first rank while lowering both main metrics. These comparisons use VAL only.

[Local prompt training](prompt_finding.py) · Local calibration results (`outputs/dual_view_retrieval/runs/local_evidence_20261201/finding_probability_fusion/val.csv`) · Local regional statistics (`outputs/dual_view_retrieval/runs/local_evidence_20261201/region_moments/val_retrieval.csv`) · Local report prototype results (`outputs/dual_view_retrieval/runs/report_prototypes_20261201/val.csv`)

Add rank-8 LoRA updates to query and value attention matrices in the last visual block. Training predicts the polarity of 13 findings and 180 common graph elements. The control freezes the visual tail and trains only the heads. Each condition uses three TRAIN folds and a prescribed three-seed ensemble.

| Visual tail on VAL | Clinical agreement ↑ | RadGraph ER F1 ↑ | Positive preservation ↑ | Positive → explicit negative ↓ |
|---|---:|---:|---:|---:|
| Frozen visual tail | 49.57% | 36.20% | 31.30% | 9.13% |
| Final attention LoRA | 49.72% | 36.14% | 31.74% | 8.70% |

Visual-tail adaptation raises positive micro AP from 32.04% to 32.53%. Compared with the frozen-tail control, clinical agreement rises by 0.15 percentage points and RadGraph ER F1 falls by about 0.05. VAL falls short of both targets together, so this round was evaluated on VAL only. [Training and control](clinical_visual_tail.py) · Local seed results (`outputs/dual_view_retrieval/runs/local_evidence_20261201/visual_tail_clinical/val.csv`)

## Finding-specific image metrics and pairwise comparison

Learn a distance for each finding using explicitly positive and negative TRAIN studies and the original paired BiomedCLIP features. Estimate those polarity probabilities from the learned metric. Shared training neighbors still supply mention probabilities and report graph scores. Select in three TRAIN folds and average probabilities from three declared seeds on VAL.

A separate candidate comparison learns preferences from six retrieval signals on out-of-fold TRAIN predictions. Another control learns image and report residual projections from graph alignment and contradictory negative examples.

| VAL method | Clinical agreement ↑ | RadGraph ER F1 ↑ | Positive preservation ↑ | Most frequent top-1 share ↓ |
|---|---:|---:|---:|---:|
| Final Model D | 50.84% | 31.31% | 33.04% | 22.09% |
| Learned image similarity | 50.33% | 35.90% | 34.78% | 24.26% |
| Finding-specific image distance | 49.16% | 36.03% | 32.17% | 27.02% |
| Pairwise candidate comparison | 47.98% | 36.02% | 28.70% | 15.58% |
| Pairwise voting with weighted disagreements | 47.90% | 35.99% | 28.70% | 17.16% |
| Pairwise voting + clinical filter | 51.48% | 34.44% | 36.96% | 15.78% |
| Weighted disagreements + clinical filter | 51.95% | 34.46% | 36.96% | 17.16% |
| Image and report residuals with contradiction supervision | 47.13% | 28.21% | 36.09% | 19.33% |

The finding-specific distance has positive micro AP of 29.26% compared with 29.84% for shared study similarity. It reduces negative-to-positive reversals, with lower positive preservation and clinical agreement. Pairwise comparison diversifies the first rank. Adding a clinical filter improves agreement and brings RadGraph ER F1 below 35%.

[Finding-specific distance](finding_conditional_neighbors.py) · [Candidate comparison](candidate_tournament.py) · [Image and report residual projections](joint_residual_metric.py)

For ranking-supervised study voting, rotate TRAIN report groups through query, voter, and candidate roles. Soft image-neighbor votes produce a ranking trained with graph and clinical compatibility of reference–candidate pairs. VAL scores are **49.71% clinical agreement and 34.63% RadGraph ER F1**. Relative to the original learned neighbors, positives preserved rise from 34.78% to 36.96%, positive-to-negative reversals fall from 8.70% to 6.09%, and explicit-negative preservation falls from 78.87% to 75.03%. Both primary scores are lower. [Training code](report_vote_training.py) · Local VAL results (`outputs/dual_view_retrieval/runs/local_evidence_20261201/report_vote_training/val.csv`)

## Auxiliary supervision from report indexing labels

Use TRAIN `Problems` indexing labels as auxiliary supervision for the image similarity model, together with finding and RadGraph targets. The matched control uses report targets alone. Both settings select independent hyperparameters and steps within three TRAIN folds and use declared three-seed ensembles.

| VAL method | Clinical agreement ↑ | RadGraph ER F1 ↑ | Positive preservation ↑ |
|---|---:|---:|---:|
| Matched control · report supervision only | **50.25%** | 35.17% | **36.52%** |
| Additional TRAIN `Problems` supervision | 49.20% | **35.27%** | 34.35% |

The report-only ensemble meets both VAL targets. Replay its saved VAL rankings, then evaluate on historical TEST, where it reaches **45.58% / 33.82%**. Relative to Final D, positive-to-negative reversal falls from 16.94% to 11.29%, positive preservation from 32.26% to 27.42%, and highest top-1 share from 39.25% to 32.35%. Paired 95% intervals are [−3.79, +4.47] points for clinical agreement and [+1.72, +3.93] for RadGraph ER. The earlier learned image metric remains closest to the two historical TEST targets together.

[Auxiliary training](index_supervised_neighbors.py) · Local VAL comparison (`outputs/dual_view_retrieval/runs/local_evidence_20261201/index_supervised_neighbors/val.csv`) · Local locked TEST (`outputs/dual_view_retrieval/runs/local_evidence_20261201/index_supervised_neighbors/test/comparison.csv`)

## Native crops, shared views, and graph phrases

Encode four overlapping native-resolution crops and a padded aspect-preserving full image for each radiograph. Add the padded full image, four-crop mean, and left–right and top–bottom differences in successive conditions. All use the same similarity target, TRAIN grouping, seeds, and scoring space. The native extraction reproduces historical center-cropped features for verification.

The shared view model fits a common subspace using image views, TRAIN report representations, 13 finding states, and graph elements. The region–phrase model estimates image support for RadGraph phrases with assertion status and compares variants with and without an explicit anatomical region constraint.

| VAL method | Clinical agreement ↑ | RadGraph ER F1 ↑ | Positive preservation ↑ | Most frequent top-1 share ↓ |
|---|---:|---:|---:|---:|
| Final Model D | 50.84% | 31.31% | 33.04% | 22.09% |
| Center-crop control | 48.93% | 35.75% | 34.35% | 35.90% |
| Add aspect-preserving full view | 48.38% | 35.77% | 33.91% | 35.31% |
| Add four-crop mean | 48.97% | 35.85% | 35.65% | 32.15% |
| Native region differences | **52.54%** | 35.25% | **37.39%** | **20.91%** |
| Shared space learned from images | 49.56% | 36.16% | 34.35% | 36.29% |
| Shared image–report space with original features | 49.81% | **36.22%** | 34.35% | 35.31% |
| Shared space learned from images and reports | 50.29% | 36.16% | 34.35% | 32.35% |
| Local phrases without anatomic scope | 50.68% | 35.83% | 27.83% | 59.17% |
| Local phrases with anatomic scope | 50.43% | 35.29% | 29.57% | 81.85% |

Native region differences improve clinical agreement by 3.61 points and positive preservation by 3.04 points versus center cropping. RadGraph ER falls by 0.51 points. Padded global views and mean crops fall below the clinical target. Both graph phrase models favor commonly returned reports.

[Native crops](native_multiscale_metric.py) · [Shared view space](shared_view_metric.py) · [Region–phrase model](localized_phrases.py)

Lock all three candidates on VAL and replay their saved first-ranked reports. Evaluate on the same 507 historical TEST queries with the same gallery and top-1 eligibility rule. TEST scores are used for the final comparison.

| Historical TEST method | Clinical agreement ↑ | RadGraph ER F1 ↑ | Positive preservation ↑ | Most frequent top-1 share ↓ |
|---|---:|---:|---:|---:|
| Final Model D | 45.32% | 31.01% | **32.26%** | **39.25%** |
| Learned image similarity | **48.27%** | 34.15% | 29.84% | 45.17% |
| Native region differences | 46.96% | 34.25% | 28.63% | 47.34% |
| Shared clinical view representation | 47.47% | **34.86%** | 25.81% | 41.22% |
| Local phrase matching | 44.76% | 34.71% | 19.35% | 79.88% |

The shared-view model falls 0.14 points short of 35% historical TEST RadGraph ER. It improves by 3.84 points over Final D (paired 95% CI [+2.73, +5.00]). The paired change in clinical agreement is +2.15 points (95% CI [−2.62, +7.05]). The positive preservation gain from native crops on VAL does not carry over to TEST, and the phrase model has a highly concentrated first rank. The learned image metric remains closest to the two target scores together.

Local shared-view TEST (`outputs/dual_view_retrieval/runs/local_evidence_20261201/shared_view_metric/test/comparison.csv`) · Local native-crop TEST (`outputs/dual_view_retrieval/runs/local_evidence_20261201/native_multiscale_metric/test/comparison.csv`) · Local phrase-matching TEST (`outputs/dual_view_retrieval/runs/localized_phrases_20261201/test/comparison.csv`)

## Comparison charts

Each chart row corresponds to an observed experiment or control. The local result files record individual settings and seeds. For the published method with a different dataset and protocol, see the [CXR-RePaiR-R comparison](../../architecture_training_20261120/FINAL_D_VS_CXR_REPAIR_R.md).

- [Historical TEST models](comparison/test_models.png)
- [Recent VAL experiments](comparison/val_recent_models.png)
- [VAL local evidence and visual-tail adaptation](comparison/val_local_evidence_models.png)
- [VAL study metrics and candidate comparisons](comparison/val_vote_models.png)
- [VAL native crops, shared views, and regional phrases](comparison/val_view_models.png)
- [VAL fusion, graph supervision, and findings](comparison/val_prior_models.png)
- [VAL BiomedCLIP adaptations and fixed-weight controls](comparison/val_biomedclip_models.png)
- [VAL earlier heads](comparison/val_old_architectures.png)
- [Historical evaluation protocols](comparison/archive_models.png)
- [Aggregate values and source paths](comparison/model_scores.csv)
