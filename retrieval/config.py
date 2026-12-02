"""Project paths and hyperparameters, with overrides available through Config."""

from dataclasses import dataclass
from pathlib import Path


# Resolve defaults relative to the repository so the project can be moved.
PROJECT_DIR = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    data_dir: Path = PROJECT_DIR / "dataset"
    output_dir: Path = PROJECT_DIR / "outputs" / "dual_view_retrieval"
    model_dir: Path = PROJECT_DIR / "models"
    patient_map_csv: Path | None = None  # When supplied, the CSV must contain uid and patient_id.
    # The distributed CSVs identify studies by UID. Prefer a verified patient map.
    # Enable the study proxy with documented provenance. The audit labels this a study-level split.
    allow_study_proxy: bool = False
    study_proxy_reason: str = ""  # Document the dataset provenance supporting the study proxy.
    split_seed: int = 42
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    model_repo: str = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    model_revision: str = "main"  # Pin this to the resolved commit from the first extraction if needed.
    context_length: int = 256
    extract_batch_size: int = 4  # Reduce to 2 or 1 if the encoder runs out of GPU memory.

    # Historical V3 D_semantic settings. Both BiomedCLIP encoders are frozen and only W is trained.
    # These settings match its saved step-200 checkpoint. Use a new run_name for retraining.
    run_name: str = "semantic_fusion_v3/D_semantic_01_00"
    view: str = "dual"
    train_samples: int | None = None  # Kept for checkpoint verification. Training uses all TRAIN studies.
    subset_seed: int = 42
    seed: int = 42
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    train_batch_size: int = 64
    max_steps: int = 1000
    eval_every: int = 50
    patience: int = 5  # Stop after this many validation checks without improvement.
    temperature: float = 0.07

    # D averages the two views. A separate report teacher supplies semantic training and selection scores.
    fusion_alpha: float = 0.5
    semantic_weight: float = 0.3011662863159199
    semantic_temperature: float = 0.06128100156217449
    selection_metric: str = "report_cosine_top1"
    semantic_cache_name: str = "spubmedbert_v1"
    semantic_model_repo: str = "pritamdeka/S-PubMedBert-MS-MARCO"
    semantic_model_revision: str = "main"  # Resolved commit is pinned at first extraction.
    semantic_max_length: int = 350
    semantic_batch_size: int = 4
    bertscore_model_repo: str = "FacebookAI/roberta-base"
    bertscore_model_revision: str = "main"
    bertscore_num_layers: int = 10
    bertscore_batch_size: int = 4

    # These settings affect evaluation and display.
    gallery_seed: int = 2026
    top_k: int = 5
    case_count: int = 10
    chexbert_repo: Path = PROJECT_DIR / "external" / "CheXbert"
    chexbert_checkpoint: Path = PROJECT_DIR / "models" / "chexbert.pth"

    @property
    def image_dir(self):
        return self.data_dir / "images" / "images_normalized"

    @property
    def manifest_path(self):
        return self.output_dir / "manifest.csv"

    @property
    def feature_dir(self):
        return self.output_dir / "features"

    @property
    def run_dir(self):
        return self.output_dir / "runs" / self.run_name

    @property
    def semantic_dir(self):
        return self.output_dir / "report_features" / self.semantic_cache_name
