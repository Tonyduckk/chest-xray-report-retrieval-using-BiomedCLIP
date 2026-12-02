# Effect of RadGraph supervision on Final D

On 507 validation studies, RadGraph guidance raised top-1 RadGraph ER F1 from **0.3131** to **0.3457** while clinical agreement across 13 findings fell from **0.5084** to **0.4632**. Positive preservation fell and first-ranked reports became more concentrated. The polarity penalty partially recovered clinical agreement to **0.4834**.

## Architecture and training

Initialize from Final D and retain equal-weight dual views, frozen BiomedCLIP, and a 512 × 512 linear projection. Keep the original full-candidate soft-target cross-entropy. For each batch, select the model's K highest-scoring eligible reports and use their fixed RadGraph ER scores to build a second target distribution. The polarity variant applies an extra 0.25 penalty when a candidate has any explicit reversal. Both targets normalize within their respective candidate sets. The auxiliary target temperature is 0.10 and the student temperature is 0.07. Top-K indices and target scores remain fixed while gradients flow through cosine scores to W, which AdamW updates.

Local RadGraph-XL annotated 1,944 distinct reports from 2,362 TRAIN studies. Deduplicate by normalized text and exclude same-group or identical-text candidates. The batched ER scorer was checked against the official scorer on 3,944 pairs. A tied auxiliary target contributes zero auxiliary weight. [RadGraph-XL](https://physionet.org/content/radgraph-xl/1.0.0/)

Choose the shortlist size, auxiliary weight, and training step using three folds within TRAIN, grouping by study group and normalized text. Rebuild the starting W on each fold's training studies before continuation so that its validation cases are held out. Compare 12 auxiliary settings and matched controls at 75, 200, and 450 updates. After locking the settings, train four seeds on all TRAIN studies from the original D. The continued-training control keeps the original loss and matches the learning rate, batch order, and number of updates.

| Method | K | Auxiliary weight | Additional updates |
| --- | --- | --- | --- |
| radgraph | 64 | 0.7 | 200 |
| radgraph_with_polarity | 32 | 0.3 | 200 |

## VAL results on 507 studies

Original Final D is a single deployed checkpoint. The other rows average four paired seeds. Top-1 metrics exclude same-group and identical-text reports. Full-gallery UID Recall@5 includes the original candidate. The validation split has been reused within the project.

| Method | RadGraph ER F1 ↑ | RadGraph Complete F1 ↑ | BERTScore F1 ↑ | Clinical agreement ↑ | Positive preservation ↑ | Explicit-negative preservation ↑ | Positive → explicit negative ↓ | Explicit negative → positive ↓ | UID R@5 ↑ | Most frequent top-1 share ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original Final D | 0.3131 | 0.2419 | 0.9035 | 0.5084 | 33.04% | 84.31% | 13.04% | 2.63% | 4.14% | 22.09% |
| Original loss, 200 more updates | 0.3085 | 0.2361 | 0.9033 | 0.4849 | 30.87% | 84.26% | 15.54% | 2.61% | 3.90% | 30.62% |
| RadGraph auxiliary loss | 0.3457 | 0.2676 | 0.9053 | 0.4632 | 25.33% | 84.54% | 15.76% | 1.46% | 3.40% | 63.66% |
| RadGraph plus polarity penalty | 0.3345 | 0.2613 | 0.9047 | 0.4834 | 27.61% | 84.56% | 13.59% | 1.90% | 3.25% | 52.91% |

### Paired differences for seed 42

Each difference is the variant minus Original Final D. Intervals use 6,000 paired study-group resamples with the gallery and checkpoints fixed. RadGraph ER supplies training supervision and an evaluation metric. Complete F1 uses stricter matching on the same automatic graph annotations.

| Method | Metric | Difference | Paired 95% CI |
| --- | --- | --- | --- |
| RadGraph auxiliary loss | RadGraph ER F1 | +0.0364 | [+0.0282, +0.0450] |
| RadGraph auxiliary loss | 13-finding clinical agreement | -0.0470 | [-0.0872, -0.0115] |
| RadGraph plus polarity penalty | RadGraph ER F1 | +0.0245 | [+0.0176, +0.0314] |
| RadGraph plus polarity penalty | 13-finding clinical agreement | -0.0376 | [-0.0722, -0.0068] |

### Performance by reference-positive subgroup

Group queries by whether their reference has at least one automatically labeled positive finding. VAL has 158 cases with a positive and 349 without one.

| Method | ER with positives | ER without positives | Top-1 share with positives | Top-1 share without positives |
| --- | --- | --- | --- | --- |
| Original Final D | 0.2351 | 0.3485 | 15.19% | 25.21% |
| Original loss, 200 more updates | 0.2288 | 0.3474 | 13.29% | 36.10% |
| RadGraph auxiliary loss | 0.2529 | 0.3934 | 47.47% | 70.49% |
| RadGraph plus polarity penalty | 0.2493 | 0.3776 | 41.14% | 61.32% |

With seed 42, both methods returned the same report most often. RadGraph guidance ranked it first for 321/507 queries, compared with 112/507 for Original D.

Direct graph supervision improved ER and slightly improved some text scores, while retrieval concentrated more on common report templates. Positive preservation declined and the two reversal rates did not improve together. The project therefore retained Original D. This comparison uses historical VAL, the original deployment checkpoint, and existing TEST evidence.

Local four-seed results (`outputs/dual_view_retrieval/runs/radgraph_guided_20261125/val_all_seeds.csv`) · Local configuration search (`outputs/dual_view_retrieval/runs/radgraph_guided_20261125/inner_selection.csv`) · Local paired comparison (`outputs/dual_view_retrieval/runs/radgraph_guided_20261125/val_paired_intervals.json`) · Local trained projections (`outputs/dual_view_retrieval/runs/radgraph_guided_20261125/checkpoints`)

## Reproduction

Run the commands from the repository root in the project Conda environment. RadGraph annotations are cached locally and the experiment writes a separate run directory.

```text
python experiments/radgraph_guided/prepare_graphs.py
python experiments/radgraph_guided/experiment.py all
python experiments/radgraph_guided/summarize.py
```
