# Implementation guide for BiomedCLIP chest X-ray report retrieval

2026-12-01 · Final D, exploratory variants, and matched controls

## Final Model D

![Final D training and retrieval](method_diagrams/01_final_d.png)

**Inference.** The two views from a study pass independently through the same frozen BiomedCLIP image encoder. Normalize the two 512-dimensional vectors, average them equally, and normalize the average. Apply bias-free \(W\) with shape 512 × 512, then normalize again. The frozen text encoder embeds each candidate's Findings and Impression. The dot product of the unit image and report vectors is their cosine similarity. Return the highest-scoring reports from the gallery.

**Training.** Form a semantic distribution by comparing the reference with eligible candidate reports. Form a second distribution that also rewards matches and penalizes reversals on 13 CheXbert findings. Mix them into a soft target. Cross-entropy fits the softmax of the image–candidate scores to that target. Backpropagation updates \(W\). [Original training record](../../clinical_training_20261120/D.md) · [Final D loader](../../retrieval/final_model.py)

**Cohort and scoring.** Original TRAIN contains 2,362 paired studies. Several follow-ups use 2,003 fitting cases after excluding texts shared with VAL. Single-view variants add 366 audited TRAIN cases and record the available views. The 507-query VAL and historical TEST comparisons score the first eligible report after excluding same-group and identical-text candidates. CheXbert labels each finding as unmentioned, positive, explicitly negative, or uncertain. Clinical agreement averages the two preservation rates and subtracts the mean of both explicit reversal rates. RadGraph ER F1 checks entity text, state, and relation presence. Reference labels and graphs support training and evaluation, while candidates can be indexed before inference. [Data and gallery](data.py) · [Historical TEST scoring](../fusion_residual/test_eval.py)

PCA compresses a feature vector to directions of greatest variance in TRAIN. Whitening approximately equalizes feature variance across directions. Ridge regression fits coefficients with a magnitude penalty. Kernel ridge regression applies the same principle to similarities among training samples.

## Four tested alternatives

![Four retrieval variants](method_diagrams/02_key_models.png)

### Learn a similarity metric between studies

Concatenate the views into 1,024 dimensions, apply PCA fitted on TRAIN to get 192, and learn a \(192\rightarrow96\) projection. Each pair of training studies receives a higher soft target if their reports overlap structurally, preserve positives, and have fewer contradictions. Cross-entropy on image cosine scores updates the projection.

At inference, find the 115 nearest TRAIN studies. Apply softmax with temperature 0.085 to obtain vote weights. Each candidate gets a weighted mean of graph agreement and clinical compatibility with the neighbor reports. The locked score is **0.25 × graph vote + 0.065 × clinical vote**. For example, several nearby reports mentioning pleural effusion can support a candidate with the same finding. Historical TEST scores are **48.27% / 34.15%**. [Training and voting code](supervised_neighbors.py)

### Native-image region differences

Encode the default crop, a padded aspect-ratio-preserving full image, and four overlapping native-resolution crops per view. Each crop spans about two thirds of the padded square width and is resized to 224 before encoding. The representation combines the mean of the four crops with feature differences between left and right and between top and bottom.

Apply 192-D PCA to center-crop features and 112-D PCA to padded and regional features. Normalize and scale them by 0.80 and 0.60 before concatenating to 304 dimensions and learning a 96-D image metric. Average three seeds and use neighbor voting with a small Final D term. VAL is **52.54% / 35.25%** and historical TEST is **46.96% / 34.25%**. [Crop code](native_crops.py) · [Training code](native_multiscale_metric.py)

### Shared clinical representation for both views

Center and whiten the TRAIN frontal, lateral, and report features and numeric clinical and graph features with regularization. Apply SVD to their concatenation to obtain 90 shared directions. Report signals help choose which image directions are shared. At inference, project the two images, average, and normalize. A comparison concatenates the original image PCA vector, while the locked version uses the 90-dimensional shared feature alone.

Learn a separate 96-dimensional image distance projection and retrieve using study votes. Historical TEST scores are **47.47% / 34.86%**, with **25.81%** positive preservation. [Shared space and controls](shared_view_metric.py)

### Local graph phrase matching

Pool 16 regions per view and encode candidate RadGraph phrases with assertion states and relations. Apply TRAIN-fitted PCA to 96 dimensions and learned projections to 64. Use the best supporting region with global match evidence to predict element presence. Train on graph element labels from the full TRAIN reports with weighted binary cross-entropy.

The anatomic variant matches located_at findings and anatomy in the same region. The locked test uses the unrestricted variant with stronger joint VAL performance. Its score is **0.35 × D score + expected graph overlap + 0.16 × expected clinical compatibility**. Historical TEST is **44.76% / 34.71%**, and **79.88%** of queries return one first-ranked report. [Training code](localized_phrases.py) · [Locked inference](replay_localized_phrases.py)

## Direct image and text evidence

![Global, regional, and graph evidence](method_diagrams/03_image_evidence.png)

The detailed training diagrams include local IU X-Ray examples. Generate them with [draw_training_diagrams.py](draw_training_diagrams.py) after preparing the dataset manifest.


| Experiment | Implementation |
|---|---|
| Region–sentence matching | Pool 16 final-token regions per view and encode report sentences. Score every sentence against all 32 regions and aggregate by max or smooth pooling. The frozen comparison uses the original vectors. The learned version adds low-rank residual projections trained with semantic, polarity, and RadGraph targets on high-ranked and compatible TRAIN candidates. Add the score to Final D. [Model](model.py) · [Training and controls](regional.py) |
| Global graph element prediction | Fit a multi-output ridge regressor on fused or concatenated view vectors. Predict element presence and graph size. Each element is keyed by phrase, status, and relation presence. Estimate the intersection with the candidate graph and normalize by predicted and candidate graph size. Some settings subtract the TRAIN element prior. [Code](graph_atoms.py) |
| Graph elements and findings | Add predicted support for 13 findings to the graph element score. Reward aligned candidate polarity and penalize reversals. The locked test reranks Final D's top 140 eligible reports using D + 0.4 × graph + 0.085 × clinical evidence. [Code](atom_experiment.py) |
| Regional graph element prediction | Predict graph elements from global and regional heads. Smooth max pooling over regions emphasizes supporting evidence. Weighted BCE uses the training report's fixed-vocabulary element labels, while the phrase model uses explicit BiomedCLIP text embeddings. [Code](spatial_atoms.py) |
| Per-study graph weighting | Fit logistic regression on dual-view features to predict whether the report has a positive finding. Higher probabilities emphasize case-specific support over the generic graph prior. Element predictions supply expected ER and prior-adjusted scores. [Code](adaptive_atoms.py) |
| View-masked prediction head | Apply a shared projection with small view-specific scale and bias terms, then average the available views. Train graph predictions by BCE and 13 four-state findings by classification loss weighted by 0.4. Compare view masking on paired studies with adding 366 single-view studies. [Code](masked_heads.py) |
| Global and local image prompts | Predict four states per finding. The local model matches region vectors with positive and negative textual prompts. A low-rank adapter and small head train with weighted cross-entropy and a binary loss on explicit polarity. Combine expected clinical agreement with neighbor graph votes. [Code](prompt_finding.py) |
| Calibrated finding probability fusion | Learn a separate mixture of neighbor and prompt predictions for the positive and negative state of each finding on out-of-fold TRAIN data. A logistic stacking control uses both models' log odds. Combine candidate preservation and reversal estimates with graph votes. [Code](finding_probability_fusion.py) |
| Global and regional statistics | Form kernels from full-image features and regional means and standard deviations, including statistics by quadrant. Multi-output ridge regression predicts positive and negative states for the same neighbor ranking. The regional version reaches 53.23% clinical agreement and 34.02% RadGraph ER on VAL. [Code](region_moments.py) |
| Frozen visual tail and attention LoRA | Train finding and graph heads with the visual tail frozen or add rank-8 updates to the query and value matrices in the last visual block. The loss covers 13 finding states, explicit polarity, 180 graph elements, and preservation of the original embedding. Rank using finding predictions and neighbor graph evidence. [Code](clinical_visual_tail.py) |
| Residual mappings and shared whitening | Add near-identity residual projections to the image side or both modalities. Compare image-only training, dual projection, graph supervision, contradictory hard negatives, and shared whitening learned from TRAIN. Rank by the resulting image–report scores. [Code](joint_residual_metric.py) |

## Reasoning from similar studies

![Image-to-study matching and report voting](method_diagrams/04_neighbor_vote.png)

| Experiment | Implementation |
|---|---|
| Frozen neighbors with optional Final D score | Find neighbors by cosine in the original dual-view space, with or without covariance whitening. Their reports vote for candidates. Compare subtracting a TRAIN graph prior and adding the Final D cosine score. [Code](neighbor_reports.py) |
| Learned study similarity | Keep the voting setup and train a 192→96 image projection using graph and clinical matches between reference reports. Balance TRAIN batches with and without positives. Select a separate frozen-neighbor comparison. [Code](supervised_neighbors.py) |
| Random masking and single-view data | Use one projection per view and combine available views with a mask. Randomly drop a view in TRAIN and fit contrastive soft targets plus a full-view preservation loss. Compare paired-only data, extra single views in training, and extra single views in both training and the neighbor bank. [Code](masked_neighbors.py) |
| Shared or separate clinical and graph image metrics | Train one common distance or separate metrics for structure and polarity. Compare neighbor averaging, kernel ridge regression, and blending. Kernel regression uses TRAIN–TRAIN and query–TRAIN kernels to predict graph utility and finding probabilities. The shared kernel reaches 45.72% / 34.51% on historical TEST. [Code](dual_metric_neighbors.py) |
| Finding-specific image distances | Add low-rank per-finding metrics to a shared projection and train on explicit positive and negative examples. Combine the base neighbor model's mention probability with new conditional polarity estimates. Graph votes still use the original neighbors. [Code](finding_conditional_neighbors.py) |
| Report-trained study voting | Initialize from the learned study metric and train a residual. Rotate separate report groups through queries, voters, and candidates. Soft ranking cross-entropy and expected loss backpropagate through softmax vote weights to the image projection. [Code](report_vote_training.py) |
| Problems metadata supervision | Add an auxiliary head that predicts the known TRAIN Problems labels from images, alongside the clinical and graph contrastive loss. Inference uses the image distance and votes. The matched three-seed control reached 45.58% / 33.82% on TEST. [Code](index_supervised_neighbors.py) |
| Candidate support and contradiction prototypes | Build visual prototypes from compatible TRAIN studies and optionally from graph-similar but contradictory studies. Score how strongly the query image supports each candidate and optionally add the Final D score. Rankings diversify, while both primary VAL metrics decline. [Code](report_prototypes.py) |
| Shared view space and native crops | Keep the same study-voting strategy while changing either the feature coordinate system or the image regions supplied to BiomedCLIP. [Crops](native_multiscale_metric.py) · [Shared view features](shared_view_metric.py) |

## Candidate quality prediction and reranking

![Candidate regression, reranking, and selection](method_diagrams/05_rank_and_choose.png)

| Experiment | Implementation |
|---|---|
| Direct match quality | Fit a two-sided kernel ridge model to the TRAIN image–candidate matrix using exact ER and net positive and negative preservation targets. The image kernel uses dual-view features and the report kernel uses text, graph, and finding features. Use predicted quality alone or with Final D. [Code](pair_utility.py) |
| Assertion-aware semantic graph kernel | Encode deduplicated phrases with BiomedCLIP and aggregate separately for positive, negative, uncertain, anatomic, and relational labels. Mix exact and semantic overlap in the report kernel. The control uses exact elements. Training targets remain exact ER and clinical agreement. [Phrase cache](entity_cache.py) · [Training code](typed_graph_kernel.py) |
| Joint ranking with clinical constraints | Combine query-normalized direct clinical and graph estimates with global graph-element predictions. The constrained setting restricts candidates to reports close to the best predicted clinical match. Compare paired data with adding 366 single-view studies using available-view kernels. [Joint ranking](joint_utility.py) · [Data comparison](augment_utility.py) |
| Candidate calibration and clinical filter | Estimate each report's usual Final D or graph score across TRAIN images and measure support above this background. A clinical filter uses the predicted agreement of Final D's first report as a reference. [Code](utility_calibration.py) |
| Report-type graph prior | Cluster TRAIN graphs and signed labels. Predict report-type probabilities from images and weight the average graph agreement of each type. Add case-specific graph element evidence. [Code](conditional_graph_prior.py) |
| Learned ranker | Train a small MLP on out-of-fold TRAIN graph estimates, predicted preservation, and D scores. Predict the soft ranking targets from the reference reports and penalize probability concentration on one report across queries. Average logits across three seeds. [Code](learned_ranker.py) |
| Per-study strategy selection | Four branches nominate reports using direct quality plus D, joint ranking, clinical filtering, or expected graph match. Multi-output ridge regression uses image features, branch scores, and label counts from out-of-fold TRAIN predictions to estimate each branch's quality. Select the highest estimate. Historical TEST is 48.17% / 33.56%, with a 29.39% most frequent top-1 share. [Code](specialist_router.py) |
| Select by predicted preservation and reversals | Use the same four candidates. A small network predicts ER, positive and negative preservation, and both reversal rates from the images, reports, and branch scores. Fit TRAIN soft ranking and per-candidate relative regression targets. Rank by the combined estimates. [Code](finding_router.py) |
| Pairwise candidate comparison | Deduplicate the top two reports from each of six sources, including D, graph elements, neighbors, joint findings, frontal, and lateral scoring. Train logistic regression on pairwise score differences, local matching, and labels with reference ER and clinical agreement as supervision. Rank by mean win probability. Variants upweight disagreements among reports with shared labels or apply a clinical filter. [Code](candidate_tournament.py) |

## Earlier matched comparisons

A and C are the frozen frontal and dual-view controls. B and D train a linear projection on frontal and fused embeddings, respectively. The earlier fusion and residual experiments change the weights before W or add a branch after it. RadGraph supervision changes the training objective. Finding-aware calibration adjusts scores after retrieval, while the top-five variants preserve rank 1 and diversify ranks 2–5. [Fusion and residuals](../fusion_residual/RESULTS.md) · [RadGraph supervision](../radgraph_guided/experiment.py) · [Finding-aware ranking](../finding_aware_retrieval/RESULTS.md)

## Results by implementation

| Model on historical TEST | Clinical agreement | RadGraph ER F1 | Positive preservation |
|---|---:|---:|---:|
| Final Model D | 45.32% | 31.01% | 32.26% |
| Learned image similarity | **48.27%** | 34.15% | 29.84% |
| Native region differences | 46.96% | 34.25% | 28.63% |
| Shared clinical view representation | 47.47% | **34.86%** | 25.81% |
| Local phrase matching | 44.76% | 34.71% | 19.35% |

Native region differences fell from 52.54% VAL clinical agreement to 46.96% on TEST. The shared view representation has the highest historical TEST ER F1 in this group and preserves positives 6.45 percentage points less often than Final D. The phrase model returns the same report first for 79.88% of TEST queries. Read graph and clinical scores alongside positive preservation and concentration. [Detailed results](RESULTS.md) · [Model scores](comparison/model_scores.csv) · [Historical TEST chart](comparison/test_models.png)
