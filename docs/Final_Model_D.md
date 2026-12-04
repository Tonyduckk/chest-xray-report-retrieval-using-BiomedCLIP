# Final Model D

![Final Model D architecture](figures/final_d.png)

## Training

Final Model D takes the frontal and lateral radiographs of one IU X-Ray study. The same frozen BiomedCLIP image encoder produces a normalized embedding for each view. The model averages them equally, normalizes the average, and applies a bias-free 512 × 512 projection $W$. The normalized output ranks existing reports by cosine similarity to their frozen BiomedCLIP text embeddings. The report text combines the available Impression and Findings.

Training uses all 2,362 training studies and a gallery of 1,943 distinct normalized texts. For each query, the target excludes candidates from the same study group and candidates with identical normalized text. A frozen S-PubMedBert model supplies report similarity. The clinical target adjusts those scores using agreement and explicit contradictions across 13 CheXbert findings. Cross-entropy fits the model's candidate scores to the mixture of semantic and clinical targets. Gradients update the 262,144 parameters of $W$.

| Setting | Selected value |
| --- | --- |
| Initialization | Identity |
| Frontal and lateral weights | 0.5 and 0.5 |
| Optimizer | AdamW |
| Learning rate | `1.5056253242260755e-4` |
| Weight decay | `5.123065034532936e-5` |
| Batch size | 64 |
| Student cosine temperature | 0.07 |
| Semantic teacher temperature | 0.06128100156217449 |
| Clinical temperature | 0.25 |
| Clinical distribution weight λ | 0.905236426601243 |
| Contradiction penalty | 1.0 |
| Training seed | 42 |
| Training budget | 1,000 updates, with VAL every 50 updates |
| Selected update | 950 |

The clinical notebook constructs the targets, demonstrates the gradient, refits the projection, and repeats training on VAL. The main notebook trains B and D and carries the selected weights into the held-out evaluation. [Clinical training notebook](../Chest_Xray_Retrieval_Clinical_Training.ipynb)

## Validation

The validation split contains 507 studies. Clinical agreement guided checkpoint selection, and RadGraph helped assess the selected model. The step-950 checkpoint scored **0.5084** on clinical agreement and **0.3131** on RadGraph ER F1. Three additional seeds (43, 44, and 45) averaged **0.4917 ± 0.0066** in clinical agreement (mean ± sample standard deviation).

## Held-out test

The 507 TEST studies share the same candidate gallery. For clinical agreement, RadGraph ER F1, and BERTScore F1, I compare the highest-ranked eligible report with the reference after excluding the query's study group and reports with identical normalized text. Clinical agreement averages positive and explicit-negative preservation and subtracts the mean of both explicit reversal rates. UID Recall@5 uses the full gallery to check for the paired study's report.

| Model | Clinical agreement ↑ | RadGraph ER F1 ↑ | BERTScore F1 ↑ | UID Recall@5 ↑ |
| --- | ---: | ---: | ---: | ---: |
| A · Frozen frontal | 0.2708 | 0.2756 | 0.8948 | 4.14% |
| B · Frontal with clinical projection | 0.4058 | 0.3073 | 0.9031 | 3.35% |
| C · Frozen dual view | 0.2470 | 0.2445 | 0.8879 | 1.97% |
| D · Paired and semantic objective | 0.2978 | 0.2191 | 0.8851 | 6.51% |
| **Final D** | **0.4532** | **0.3101** | **0.9016** | **3.35%** |

The paired improvement in clinical agreement over frozen Model C is **+0.2062** (95% CI **[0.1513, 0.2599]**). Final D preserves 32.26% of reference-positive findings, and one report accounts for 39.25% of its top-ranked outputs. The study uses automatic report metrics and groups cases by study UID. Patient-level independence and clinician-rated usefulness remain unverified.

The tables above summarize the final report. The main notebook recreates the A–D comparison using the published configurations and saves the newly fitted weights. Its image demo then ranks 2,362 training-study reports. [Run instructions](../README.md) · [Main notebook](../Chest_Xray_Retrieval.ipynb) · [Final report](COMP4471_Final_Report.pdf) · [A–D test figure](figures/abcd_test_metrics.png)
