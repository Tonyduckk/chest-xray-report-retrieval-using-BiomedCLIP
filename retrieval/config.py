"""Project paths and hyperparameters, with overrides available through Config."""

from dataclasses import dataclass
from pathlib import Path


# Resolve defaults relative to the repository so the project can be moved.
PROJECT_DIR = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    data_dir: Path = PROJECT_DIR / "dataset"
    output_dir: Path = PROJECT_DIR / "outputs" / "notebook_reproduction"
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
    model_revision: str = "9f341de24bfb00180f1b847274256e9b65a3a32e"
    context_length: int = 256
    extract_batch_size: int = 4  # Reduce to 2 or 1 if the encoder runs out of GPU memory.

    view: str = "dual"
    seed: int = 42
    fusion_alpha: float = 0.5
    semantic_temperature: float = 0.06128100156217449
    semantic_cache_name: str = "spubmedbert_v1"
    semantic_model_repo: str = "pritamdeka/S-PubMedBert-MS-MARCO"
    semantic_model_revision: str = "96786c7024f95c5aac7f2b9a18086c7b97b23036"
    semantic_max_length: int = 350
    semantic_batch_size: int = 4
    bertscore_model_repo: str = "FacebookAI/roberta-base"
    bertscore_model_revision: str = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
    bertscore_num_layers: int = 10
    bertscore_batch_size: int = 4

    # These settings affect evaluation and display.
    gallery_seed: int = 2026
    top_k: int = 5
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
    def semantic_dir(self):
        return self.output_dir / "report_features" / self.semantic_cache_name
