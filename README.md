# Dual-View Chest X-Ray Report Retrieval with BiomedCLIP

Given the frontal and lateral chest radiographs from one study, this project ranks existing reports by how well they describe similar findings. It studies report retrieval as a way to surface reference examples for clinicians.

## Model

Final Model D encodes each view with the same frozen BiomedCLIP image encoder. It averages the two normalized 512-dimensional vectors, normalizes the average, and applies a trainable, bias-free linear projection $W$. The ranking uses cosine similarity against precomputed BiomedCLIP embeddings of candidate reports' Impression and Findings sections.

Training updates only $W$. The soft targets reward semantic similarity and agreement on 13 CheXbert findings, and penalize explicit positive-to-negative and negative-to-positive reversals. The retrieval approach builds on CXR-RePaiR-R. [BiomedCLIP paper](https://pubmed.ncbi.nlm.nih.gov/42932457/) · [CXR-RePaiR paper](https://proceedings.mlr.press/v158/endo21a.html)

![Final Model D architecture](docs/figures/final_d.png)

## Results

All values below use the same **507 held-out IU X-Ray studies**. Clinical agreement, RadGraph ER F1, and BERTScore F1 compare the top eligible report against the reference after excluding reports from the same study group and reports with identical normalized text. UID Recall@5 uses the full gallery.

| Model | Input | Clinical agreement ↑ | RadGraph ER F1 ↑ | BERTScore F1 ↑ | UID Recall@5 ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Frontal, frozen | 0.2708 | 0.2756 | 0.8948 | **4.14%** |
| B | Frontal, trained W | 0.4058 | 0.3073 | **0.9031** | 3.35% |
| C | Dual view, frozen | 0.2470 | 0.2445 | 0.8879 | 1.97% |
| **Final D** | Dual view, trained W | **0.4532** | **0.3101** | 0.9016 | 3.35% |

Final D improved clinical agreement over frozen dual-view Model C by 0.2062 (paired 95% CI 0.1513–0.2599). One report accounts for 39.25% of its top-ranked outputs. The agreement score uses automatic report labels, and patient-level independence remains unverified. [Final Model D training and evaluation](docs/Final_Model_D.md) · [Final report](docs/COMP4471_Final_Report.pdf) · [A–D test figure](docs/figures/abcd_test_metrics.png)

## Install and launch

Run these commands from the repository root. The pinned requirements cover Jupyter, BiomedCLIP, projection training, and report evaluation in Python 3.11 on Windows x64. GPU execution uses an NVIDIA driver compatible with the CUDA 12.8 PyTorch wheels.

```bash
conda create -n cxr-retrieval python=3.11 pip
conda activate cxr-retrieval
python -m pip install -r requirements.txt
python -m pip check
python -m jupyterlab
```

Open the main notebook and select the Python kernel from the environment you just created. It shows the data split, study sampling, A–D comparisons, held-out evaluation, and image retrieval. The clinical training notebook shows how the soft targets are built and how validation selects the linear projection. [Main notebook](Chest_Xray_Retrieval.ipynb) · [Clinical training notebook](Chest_Xray_Retrieval_Clinical_Training.ipynb)

### Try frozen dual-view retrieval

Run the following in a notebook cell from the repository root. Set the two paths to your own images of the same study. The first run downloads the pretrained BiomedCLIP checkpoint. The two example texts are a small, synthetic gallery.

```python
from pathlib import Path

from retrieval.config import Config
from retrieval.features import encode_images, encode_texts, normalize_rows
from retrieval.models.biomedclip import load_encoder

cfg = Config()
model, preprocess, tokenizer, _, _ = load_encoder(cfg)
views = [Path("frontal.png"), Path("lateral.png")]
reports = ["No pleural effusion or pneumothorax.", "Small left pleural effusion."]

image_vectors = encode_images(views, model, preprocess, batch_size=2)
query = normalize_rows(image_vectors.mean(axis=0, keepdims=True))
report_vectors = encode_texts(reports, model, tokenizer, cfg)
scores = (query @ report_vectors.T)[0]

for index in scores.argsort()[::-1]:
    print(f"{scores[index]:.4f}  {reports[index]}")
```

### Use the trained Final Model D

The final retrieval loader verifies the saved protocol, checkpoint, feature cache, and data manifest. These assets are kept locally under `outputs/dual_view_retrieval/`. The notebooks use these files to reproduce the saved validation and test comparisons. On a fresh clone, start with the frozen example above.

With those assets in place, set the two image paths in section 36 of the main notebook or run the Python example below.

```python
from retrieval.final_model import load_final_model

model = load_final_model()
results = model.retrieve("frontal.png", "lateral.png", top_k=5)
print(results.to_string(index=False))
```

The default gallery contains reports from the training split. The output includes the report text, study UID, rank, and cosine similarity.

### Data, training, and evaluation

The original cohort comes from the [IU X-Ray collection](https://pmc.ncbi.nlm.nih.gov/articles/PMC5009925/). Place a local copy in the following layout.

```text
dataset/
  indiana_reports.csv
  indiana_projections.csv
  images/images_normalized/
```

`retrieval.data_utils.prepare_data` builds the grouped manifest. Supply an audited `uid,patient_id` mapping or document the basis for a study-level proxy in `Config`. The split contains 2,362 training, 507 validation, and 507 test studies. Final D was selected on validation and then scored on the fixed test gallery. [Selected settings and evaluation protocol](docs/Final_Model_D.md)

The clinical training notebook expects matching CheXbert label caches for TRAIN and VAL. Section 14 defines the cache paths, sections 15–20 show the targets and training loop, and sections 34–39 show the dual-view projection search. With the matching local inputs, set `RUN_ARCH_TRAINING = True` in section 35 to run that search. The main notebook reads the saved Final D learning curve and VAL results in sections 27–28 and the held-out comparison in sections 34–35.

The code downloads the semantic teacher and BERTScore model as needed. If you are producing CheXbert labels, `python -m retrieval.chexbert_assets` downloads the official source and weights used by the labeler.

Cached RadGraph scoring uses the included scoring functions and the matching local annotations. Regenerating the original RadGraph-XL annotations requires the archived worker, weights, tokenizer, and isolated runtime with `radgraph==0.1.18` and `transformers==4.39.3`. The main environment uses `transformers==4.35.2`. [RadGraph scoring source](external/RadGraph_metrics/README.md)

## Repository guide

| Path | Contents |
| --- | --- |
| `Chest_Xray_Retrieval.ipynb` | Dataset, model comparisons, final evaluation, and inference |
| `Chest_Xray_Retrieval_Clinical_Training.ipynb` | Clinical soft targets, projection training, and validation |
| `retrieval/` | Encoders, feature caches, data preparation, scoring, and inference |
| `docs/` | Final report, selected training configuration, results, and figures |
| `tests/` | Synthetic objective and report evaluation checks |

Code is distributed under the [MIT license](LICENSE).

The code for this project was developed with assistance from OpenAI Codex.
