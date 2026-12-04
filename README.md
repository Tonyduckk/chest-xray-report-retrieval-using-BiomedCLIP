# Dual-View Chest X-ray Report Retrieval with BiomedCLIP

Given frontal and lateral chest radiographs from one study, Final Model D retrieves existing reports with similar findings. The application is to surface reference reports for clinicians. [Final report](docs/COMP4471_Final_Report.pdf) · [Final Model D details](docs/Final_Model_D.md)

![Final Model D architecture](docs/figures/final_d.png)

## Run the project

### 1. Install the environment

From the repository root, create a Python 3.11 environment. The pinned PyTorch wheels target Windows x64 with CUDA 12.8. A compatible NVIDIA GPU is recommended for the full IU X-Ray run.

```cmd
conda create -n cxr-retrieval python=3.11 pip -y
conda activate cxr-retrieval
python -m pip install -r requirements.txt
python -m pip install --no-deps --target models/radgraph_runtime -r requirements-radgraph.txt
python -m pip check
```

RadGraph-XL uses Transformers 4.39.3 in a local worker, and the main environment uses 4.35.2. The second install places the RadGraph runtime in its own directory and uses PyTorch from the main environment. To run the other metrics with only the main requirements, set `COMPUTE_RADGRAPH = False` in section 2 of the notebook you run. [RadGraph package](https://pypi.org/project/radgraph/0.1.18/)

### 2. Put the IU X-Ray files in `dataset/`

Download and extract the Indiana University chest X-ray dataset. Place the two CSVs and the images in this layout. [IU X-Ray download](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university) · [Original dataset paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5009925/)

```text
dataset/
  indiana_reports.csv
  indiana_projections.csv
  images/
    images_normalized/
      ...
```

The code builds a shared frontal–lateral cohort and a fixed grouped split of 2,362 training, 507 validation, and 507 test studies. The default groups use study UIDs and duplicate image pixels. Enter a verified `uid,patient_id` mapping in the notebook settings if you have one.

### 3. Open the notebook and run all cells

```cmd
python -m jupyterlab
```

Open the main notebook, select the environment's Python kernel, and choose **Run → Run All Cells**. It includes separate sections for the data split, X-ray samples, A–D configurations, training, validation, learning curves, and the held-out comparison. The clinical notebook also shows the clinical target and loss in detail, with optional architecture experiments in sections 34–46. [Main notebook](Chest_Xray_Retrieval.ipynb) · [Clinical training notebook](Chest_Xray_Retrieval_Clinical_Training.ipynb)

The first run downloads pretrained BiomedCLIP, S-PubMedBert, CheXbert, RoBERTa, and RadGraph assets as needed. It creates features, projections, learning curves, and score tables under `outputs/notebook_reproduction/`. Later runs reuse the matching encoder and label caches and refit the projections. Allow time for the first image and report encoding pass.

The default training cells refit the reported settings and repeat the selected B and D fits with three additional seeds. Enable `SEARCH_B` or `SEARCH_D` in section 2 to try additional combinations of learning rate, weight decay, and clinical weight. The notebook displays every trial and saves the best VAL checkpoint for each trained model. In the clinical notebook, enable `RUN_ARCH_TRAINING` in section 35 to compare architecture variants on VAL.

## Approach and results

Models A and C use frozen BiomedCLIP with one and two views, respectively. Models B and D train a bias-free projection on the corresponding image vectors. Final Model D averages the individually normalized frontal and lateral vectors with equal weights and normalizes the result. It applies the projection, normalizes again, and ranks reports by cosine similarity.

Training updates only the projection. Fixed targets reward semantic similarity and agreement on 13 CheXbert findings and penalize explicit contradictions. The project builds on CLIP-based report retrieval. [BiomedCLIP paper](https://pubmed.ncbi.nlm.nih.gov/42932457/) · [CXR-RePaiR paper](https://proceedings.mlr.press/v158/endo21a.html)

The report gives the following results on 507 held-out IU X-Ray studies. Clinical agreement, RadGraph ER F1, and BERTScore F1 compare the top eligible alternative report with the reference. UID Recall@5 uses the full gallery.

| Model | Input | Clinical agreement ↑ | RadGraph ER F1 ↑ | BERTScore F1 ↑ | UID Recall@5 ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Frontal, frozen | 0.2708 | 0.2756 | 0.8948 | **4.14%** |
| B | Frontal, trained projection | 0.4058 | 0.3073 | **0.9031** | 3.35% |
| C | Dual view, frozen | 0.2470 | 0.2445 | 0.8879 | 1.97% |
| **Final D** | Dual view, trained projection | **0.4532** | **0.3101** | 0.9016 | 3.35% |

These are automatic report-level measurements. One report accounts for 39.25% of Final D's top-ranked outputs. Patient-level independence and clinician-rated usefulness remain unverified. The final report contains the objective and architecture ablations. The notebooks refit and compare the four models shown above. [A–D test figure](docs/figures/abcd_test_metrics.png)

## Retrieve from a new image pair

After running the main notebook, pass two paths from the same study to the Python API. It loads the newly fitted D projection and ranks the training report gallery.

```python
from retrieval.final_model import load_final_model

model = load_final_model()
results = model.retrieve("frontal.png", "lateral.png", top_k=5)
print(results.to_string(index=False))
```

## Repository guide

| Path | Contents |
| --- | --- |
| `Chest_Xray_Retrieval.ipynb` | Dataset, training, validation, held-out test, and retrieval |
| `Chest_Xray_Retrieval_Clinical_Training.ipynb` | Clinical soft targets, seed repeats, optional VAL architecture experiments, and held-out evaluation |
| `retrieval/` | Shared encoders, data preparation, training, scoring, and inference |
| `docs/` | Final report, model settings, and result figures |
| `tests/` | Synthetic checks for the training objective and report metrics |

Code is distributed under the [MIT license](LICENSE).

The code for this project was developed with assistance from OpenAI Codex.
