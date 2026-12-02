# Experiment protocol and main notebook guide

This guide describes the reproducible workflow and the optional hyperparameter search added to the main notebook in November 2026.

## Evaluation checklist

Use an explicit objective, validate model choices on VAL, audit duplicates and study identity, repeat training with independent seeds, and reserve TEST for the final comparison.

Report-level evidence should show whether retrieving a different report preserves findings and their negation. Exact-study retrieval provides a secondary measure.



## How the notebook implements these checks

### 1. Explicit contrastive objective

The notebook shows image and report vectors, temperature, logits, positive masks, multi-positive contrastive loss, semantic teacher targets, combined loss, and loss.backward(). Both encoders and the teacher stay frozen as the optimizer updates the 512 × 512 W.

### 2. Validation-selected comparisons

Select hyperparameters and checkpoints on VAL. Use the same cohort, split, gallery, and metric definitions within each matched comparison.

Historical B used paired loss and UID R@5 for checkpoint selection. Historical semantic D used a mixed loss and teacher cosine. The optional B/D search controls the loss form, optimizer, budget, and sampled grid while allowing each model to select its own parameters. The comparison therefore includes view and hyperparameter effects.

The optional search defaults to clinical_agreement, the average of positive and explicit-negative preservation with zero credit for blank or uncertain labels. Choose the selection rule before the search. The separate clinical Final D run uses a reversal-penalized score. See the [final evaluation](architecture_training_20261120/FINAL_REPORT_RESULTS.md).

### 3. Study and patient identity audit

Keep all studies from the same patient in one split. Equal report text can occur for multiple patients.

The distributed CSVs lack an independently verified patient map. The saved cohort uses study UIDs as patient proxies. If you provide a uid,patient_id mapping, the notebook checks its coverage, conflicts, and split overlap. The mapping's provenance determines what those checks establish.

Reconstruct connected groups from patient keys and saved pixel hashes for either view. Verify that neither group IDs nor matching pixel hashes cross splits and that the GroupShuffleSplit reconstruction matches the manifest. A new patient split requires its own feature caches and trained models.

### 4. Report-aware positives

UID-only InfoNCE labels only the reference UID as a positive. That can treat an otherwise identical report in the batch as a negative.

The optional report-aware definition groups reports with identical text after normalizing case and whitespace. Negation, laterality, severity, and numbers are preserved. The loss rewards the total probability assigned to the matching group.

This optional positive definition measures exact normalized text agreement. The clinical target used to train Final D also incorporates semantic similarity and explicit finding compatibility.

Sample learning rate, weight decay, and semantic weight with NumPy. The explicit i/j/k loops search eight combinations per model by default. Both B and D use all TRAIN studies and search seed 1. Confirmation of the selected settings under both positive definitions adds 12 full-TRAIN runs. Training switches are off by default.

### 5. Repeat training under fixed settings

After search, confirm each selected configuration with seeds 42, 43, and 44. The split and chosen hyperparameters stay fixed and each training resets W and AdamW. Both positive definitions use the same chosen parameters for a given model. Search seed 1 is separate.

Report the actual number of completed runs, their mean, and sample standard deviation. Frozen A and C are single baselines. Three seeds describe limited within-cohort optimization variability.

### 6. Clinical agreement and negation

The notebook reports shared-positive P@K, BERTScore, RadGraph, positive preservation, both explicit reversal directions, unknown states, explicit-normal queries, and representative report pairs. These measurements complement UID Recall.

In the historical semantic D evaluation, 80 of 230 reference-positive events were preserved, 25 were explicitly negated, and 125 were blank or uncertain. In the opposite direction 85 of 1,746 explicit negatives became positive. Finding P@5 improved over frozen dual-view retrieval, while frozen frontal performed better on BERTScore and RadGraph.

The automatic finding labels cover 13 categories. They can miss laterality, severity, and temporal changes. RadGraph depends on extraction and token matching. The main comparison emphasizes preservation and reversals.

### 7. Held-out testing

A/B/C/D development comparisons use VAL. Freeze the final settings before scoring TEST.

The optional TEST protocol binds the declared configurations, seeds, checkpoints, and evaluation settings after confirmations and VAL report scores are complete. The default notebook view reads saved results.

The optional evaluator reports a pending RadGraph value when matching TEST graph annotations are unavailable. The separate locked Final D run has a completed TEST comparison.

## Main notebook sections

[Chest_Xray_Retrieval.ipynb](Chest_Xray_Retrieval.ipynb) contains 87 cells, including 41 code cells. Each code block has a short description.

| Section | Contents |
|---|---|
| Opening | Model definitions and evaluation checklist |
| 1–4 | Imports, controls, raw CSVs, report construction, and shared dual-view cohort |
| 5–7 | Identity audit, grouping, GroupShuffleSplit, and split statistics |
| 8–10 | TRAIN examples, duplicate report analysis, and multi-positive mask |
| 11–15 | Frozen embeddings, fusion, model configuration, W, loss, and synthetic checks |
| 16–18c | Saved evidence, validation rule, random search, checkpoint bookkeeping, and training |
| 19–23 | Model A and Model B validation, B search and confirmation, and learning curves |
| 24–28b | Frozen view comparison, D search and validation, and trial summaries |
| 29–31 | Repeated runs, semantic and clinical metrics, and report-pair examples |
| 32–33 | Freeze and evaluate the optional experiment |
| 34–36 | Final comparison tables, figures, interpretation, and two-image retrieval |

The main notebook shows grouping, splitting, view fusion, model definition, training objective, backpropagation, optimizer steps, experiment loops, and the main figures inline.

Python modules handle shared I/O, artifact verification, ranking, finding events, report metrics, and the inference API.

## Run the optional experiment

1. Follow the [installation guide](README.md), open the notebook with the active environment's kernel, and make the required local assets available. With the experiment switches off, the notebook audits data and displays saved evidence.
2. Follow the [hyperparameter search guide](HP_SEARCH_GUIDE.md). Set the ranges and selection rule, then enable RUN_TRAINING_B and/or RUN_TRAINING_D. Each trial saves its own result and updates the current best under runs/assignment_abcd_hp_v1/plan_<hash>/.
3. Inspect the selected adapters and sorted trial table. Enable RUN_REPEAT_TRAINING for confirmations, then RUN_NEW_VALIDATION and RUN_CONTENT_EVALUATION for the new rankings and report metrics.
4. Inspect the validation comparisons and enable WRITE_FINAL_PROTOCOL to lock all declared comparisons.
5. Disable development runs and enable RUN_FINAL_TEST. If needed, enable EXTRACT_TEST_FEATURES_IF_NEEDED after the protocol has been written.
6. Reopen the saved results for inspection. A partially completed TEST run is kept intact.

The optional search and the final clinical experiments are separate. Pending comparison rows have no measured result.

## Workflow verification

Ten synthetic checks cover the loss, gradients, positive mask, teacher detach, permutation invariance, hyperparameter propagation, checkpoint recovery, trial saving, reproducible draws, and the selection score.

The original read-only check executed the 41 code cells with training steps, new encoder and text evaluation, and TEST feature loading blocked. It generated 11 display figures and encountered zero cell errors.

Interpret each comparison using its own split, objective, candidate masking, and metric definitions.
