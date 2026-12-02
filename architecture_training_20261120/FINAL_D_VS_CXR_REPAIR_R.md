# Final BiomedCLIP Model D and CXR-RePaiR-R

Both models encode a radiograph and existing reports, then retrieve by similarity. Taking the retrieval formulation from CXR-RePaiR-R, this project asks whether equal-weight dual-view fusion and a small projection trained on report compatibility retrieve alternative reports with more similar findings. Each study uses its own data, gallery, and metrics. [Endo et al. 2021, §3.1](https://proceedings.mlr.press/v158/endo21a/endo21a.pdf#page=3)

## Final Model D

```mermaid
flowchart TD
    F["Frontal view from the study"] --> V["Frozen BiomedCLIP ViT-B/16<br/>Shared weights, separate encoding"]
    L["Lateral view from the same study"] --> V
    V --> M["Two 512-D unit vectors<br/>Average 50/50 and normalize"]
    M --> W["Trainable 512 × 512 linear W<br/>Bias-free"]
    W --> Q["Normalized image query"]
    G["Candidate reports<br/>Impression and Findings"] --> T["Frozen BiomedCLIP text encoder<br/>PubMedBERT"]
    T --> H["Precomputed unit report vectors"]
    Q --> S["Cosine similarity ranking"]
    H --> S
    S --> O["Return the top existing reports"]
```

Shared image-encoder weights produce one 512-dimensional vector per view. After equal fusion, the 262,144 weights of W are trained to move the query toward clinically compatible report embeddings. The selected linear D checkpoint is update 950. The gate and residual heads are comparison experiments. [BiomedCLIP paper](https://pubmed.ncbi.nlm.nih.gov/42932457/) · [Final D training record](Linear.md)

Training uses 2,362 IU X-Ray studies. A frozen teacher estimates semantic similarity, and 13 CheXbert labels adjust the target distribution. Explicit matches receive credit and opposite polarities receive a penalty. Two reports that both explicitly say there is no pleural effusion agree on that finding. If one says there is an effusion and the other denies it, the pair is penalized. Blank and uncertain states contribute zero to the match term. The deduplicated training gallery excludes same-group and identical-text candidates per query. Soft cross-entropy updates only W, and inference uses the two radiographs and precomputed candidate embeddings. [Clinical training notebook](../Chest_Xray_Retrieval_Clinical_Training.ipynb)

## CXR-RePaiR-R

```mermaid
flowchart TD
    X["One query radiograph"] --> I["CLIP image encoder adapted on radiograph-report pairs"]
    G["MIMIC-CXR candidates<br/>Full Impression in the main setup"] --> T["CLIP text encoder"]
    I --> S["Normalized dot product<br/>Select the highest score"]
    T --> S
    S --> O["Return one existing candidate"]
```

Endo et al. call the report-level method **R**. Its main setup retrieves a complete Impression section. The pretrained variant starts from general image–text training and adapts on MIMIC-CXR pairs, bringing matched images and reports closer together. The published inference implementation uses CLIP ViT-B/32, caches text embeddings, and ranks candidates by the normalized dot product. [Paper, §3.1, §4, and §6.1–6.2](https://proceedings.mlr.press/v158/endo21a/endo21a.pdf) · [Inference code](https://github.com/rajpurkarlab/CXR-RePaiR/blob/main/run_test.py) · [Text embedding code](https://github.com/rajpurkarlab/CXR-RePaiR/blob/main/gen_corpus_embeddings.py)

The paper also studies individual sentence retrieval and CXR-RePaiR-Select, which chooses how many sentences to return based on the first sentence's predicted No Finding label. It uses CheXbert to score outputs. Final D additionally uses automatically labeled findings to build its training targets. [Paper, §3.2 and §3.5](https://proceedings.mlr.press/v158/endo21a/endo21a.pdf)

| Component | Final BiomedCLIP D | CXR-RePaiR-R |
| --- | --- | --- |
| Image query | Equal-weight frontal and lateral views of one study | Published inference scores each input image independently |
| Encoding and scoring | Frozen BiomedCLIP with image-side W and cosine scoring | CLIP adapted on MIMIC-CXR pairs, with direct similarity scoring |
| Supervision | Give compatible alternatives higher target weight and penalize explicit contradictions | Raise similarity for matched training image–text pairs |
| Candidate and output | Impression and Findings ranked as entire existing reports | Highest-ranked full Impression section in the main setup |

## Results

### Final D on held-out IU X-Ray TEST

The primary evaluation uses 507 studies. It excludes same-group and identical-text reports for each query to evaluate alternative report retrieval. Clinical agreement is the mean of positive and explicit-negative preservation minus the mean of both reversal rates. CheXbert, RadGraph, and BERTScore score the first eligible report after cosine ranking.

| Metric under the same protocol | Frozen dual-view BiomedCLIP | Final D |
| --- | ---: | ---: |
| Clinical agreement on 13 findings ↑ | 0.2470 | **0.4532** |
| Positive preservation ↑ | 10.08% | **32.26%** |
| Explicit-negative preservation ↑ | 64.90% | **78.70%** |
| Positive → explicit negative ↓ | 24.60% | **16.94%** |
| Explicit negative → positive ↓ | **0.99%** | 3.38% |
| RadGraph ER F1 ↑ | 0.2445 | **0.3101** |
| BERTScore F1 ↑ | 0.8879 | **0.9016** |
| Most frequent top-1 report share | 21.70% | 39.25% |

Clinical agreement improved by **0.2062** over the frozen dual-view baseline with identical input and gallery (paired 95% CI **[0.1513, 0.2599]**). Final D preserved more positives and negatives and had a higher negative-to-positive reversal rate and more concentrated rankings. Its full-gallery UID Recall@1/5/10 was **0.79% / 3.35% / 5.72%**. [Full test results and intervals](FINAL_REPORT_RESULTS.md)

### CXR-RePaiR-R results in the original paper

The table reproduces the report-level **R** rows from Table 3. The paper builds its collection and trains on MIMIC-CXR and evaluates on MIMIC-CXR and CheXpert. Table 3 does not separately label the evaluation split. [Original Table 3](https://proceedings.mlr.press/v158/endo21a/endo21a.pdf#page=6)

| Training configuration with the report-level gallery | CheXbert macro F1 ↑ | semb ↑ |
| --- | ---: | ---: |
| CXR-RePaiR-Imp, paired Impression training | 0.200 | 0.236 |
| CXR-RePaiR-Full, paired full-report training | 0.168 | 0.222 |
| **CXR-RePaiR-Pretrain, general pretraining and paired Impression training** | **0.294** | **0.268** |

Pretrain led these report-level rows on both metrics. The **0.352** CheXpert macro F1 in Table 1 belongs to the sentence-selection method CXR-RePaiR-Select. Macro F1 averages F1 across 14 CheXbert labels, and semb is cosine similarity between CheXbert report representations. [Paper, §3.5 and Tables 1 and 3](https://proceedings.mlr.press/v158/endo21a/endo21a.pdf)

### Interpretation

Final D's 0.4532 measures preservation and explicit reversals. The published 0.294 is macro F1 across CheXbert labels. BERTScore F1 and semb also use different text models and scoring rules. The studies use different query cohorts, galleries, and report sections.

Under the same IU X-Ray test protocol, the clinical objective and linear projection improve report agreement over frozen dual-view BiomedCLIP. A direct comparison with CXR-RePaiR-R would use the same queries, gallery, report fields, and evaluation functions for both systems. [Matched results and limitations](FINAL_REPORT_RESULTS.md)

## Summary for the report

> CXR-RePaiR-R uses CLIP to retrieve an existing radiology report by image–text embedding similarity (Endo et al., 2021). Our project uses the same retrieval formulation to study a lightweight adaptation of BiomedCLIP (Zhang et al., 2023). We fuse frontal and lateral embeddings with equal weights and train a single visual projection using targets that reward agreement on clinical findings and penalize explicit polarity reversals. On our held-out IU X-Ray split, the adapted model achieves a clinical agreement score of 0.4532, compared with 0.2470 for frozen dual-view BiomedCLIP. CXR-RePaiR-R is a related method evaluated under a different protocol.

[Endo et al. 2021 and BibTeX](https://proceedings.mlr.press/v158/endo21a.html) · [Zhang et al. 2025, BiomedCLIP](https://pubmed.ncbi.nlm.nih.gov/42932457/)
