# Hyperparameter search in the main notebook

Open [Chest_Xray_Retrieval.ipynb](Chest_Xray_Retrieval.ipynb). This guide covers the optional comparison search, which is separate from the saved Final D run.

## 1. Set ranges and sample counts

Edit the values in **18a. Random HP ranges**.

```python
LR_RANGE = (1e-5, 1e-3)
WEIGHT_DECAY_RANGE = (1e-6, 1e-2)
SEMANTIC_WEIGHT_RANGE = (0.0, 0.6)
N_LR, N_WEIGHT_DECAY, N_SEMANTIC_WEIGHT = 2, 2, 2
HP_RANDOM_SEED = 1
```

The notebook uses np.random.default_rng to sample learning rate and weight decay log-uniformly and the semantic weight λ uniformly. Equal ranges on a log scale, such as 1e-5 to 1e-4 and 1e-4 to 1e-3, have equal probability. The i/j/k loops evaluate the Cartesian product. The default gives 2×2×2=8 trials per model and 16 across B and D. Sampling three values per axis gives 27 trials per model. Exact duplicate draws are merged.

The three values control the update size, AdamW weight decay, and the fraction of semantic teacher loss. W starts at the identity. Edit COMMON to change the training budget, batch size, temperatures, or stopping rules. BiomedCLIP and the teacher remain frozen.

## 2. Choose a selection metric

SELECTION_METRIC defaults to 'clinical_agreement' for this optional search.

```text
0.5 × preservation rate among reference-positive events
+ 0.5 × preservation rate among explicitly negative reference events
```

Reference labels come from the original report. Blank and uncertain values receive zero preservation credit. This is the project's automatic selection metric. Each trial also records P@K, teacher cosine, UID Recall, both polarity reversals, and unknowns. BERTScore and RadGraph are computed after ranking.

Alternative metrics are 'teacher_cosine_top1', 'finding_P@5', and 'R@5', all maximized. Use the same fixed VAL metric to select each checkpoint and the best hyperparameter combination.

## 3. Run the search

Set the controls, restart the kernel, and run the notebook in order.

```python
RUN_TRAINING_B = True
RUN_TRAINING_D = True
RUN_REPEAT_TRAINING = False  # Search first.
```

Set the corresponding switch to True for each model you want to search. The B and D cells show the three loops, configuration, training, validation, and best-checkpoint update. Each trial trains on all TRAIN studies and initializes W and AdamW from scratch. A shared search seed of 1 reduces variation between configurations. Validation includes step zero and the specified periodic checks for early stopping.

Each completed trial displays its metrics and saves the current best immediately. The final winner is the best configuration on the sampled grid for that search seed.

## 4. Inspect trial results and the selected adapter

Notebook variables are listed below.

| B | D | Contents |
|---|---|---|
| `results_B` | `results_D` | Validation metrics keyed by (learning rate, weight decay, λ) |
| `search_results_B` | `search_results_D` | Table of grid indices, hyperparameters, selected step, and validation scores |
| `best_ijk_B` | `best_ijk_D` | Array indices of the current winner |
| `best_hyperparameters_B` | `best_hyperparameters_D` | Hyperparameter values of the current winner |
| `best_val_B` | `best_val_D` | Current best validation score |
| `best_model_B` | `best_model_D` | Adapter with the best W loaded in evaluation mode |

Section 28b shows the ranked results and search plots. Use the chosen adapter with frozen BiomedCLIP features and a report gallery. Later validation and confirmation use the selected hyperparameters.

The results are stored locally as follows.

```text
outputs/dual_view_retrieval/runs/assignment_abcd_hp_v1/plan_<hash>/
  hp_search/B/                 # D has its own directory.
    search_plan.json           # Ranges, draws, seeds, and selection metric.
    results.csv                # Metrics updated after each completed trial.
    best.json                  # Best indices, parameters, score, path, and completion status.
    best_model.pt              # Current best W checkpoint.
    trial_000/best.pt          # Per-trial weights and records.
```

Changing the ranges, sampled values, seeds, fixed settings, or selection rule gives a different plan directory. Reopening the same plan reads valid completed trials. Partial runs are kept intact for inspection.

## 5. Confirm the chosen settings

After a model's full search finishes, set RUN_REPEAT_TRAINING=True to train both positive definitions, uid and report_aware, with seeds 42, 43, and 44. Running both B and D adds 12 trainings. Search seed 1 is excluded from the confirmation averages.

B and D use the same candidate grid and can select different hyperparameters, so the tuned comparison includes both view and hyperparameter effects. Within each model, the two positive definitions use the same selected values.

Complete the declared repeats and report-content metrics on VAL before freezing the optional TEST protocol. The search saves its own adapters separately from the Final D checkpoint.
