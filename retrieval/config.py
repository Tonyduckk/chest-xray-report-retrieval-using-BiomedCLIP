"""所有路径和超参数集中在这里；Notebook 也可以通过 Config(...) 覆盖。"""

from dataclasses import dataclass
from pathlib import Path


# 路径相对 project 文件夹，移动整个项目或放到 Colab 后不需要改绝对路径。
PROJECT_DIR = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    data_dir: Path = PROJECT_DIR / "dataset"
    output_dir: Path = PROJECT_DIR / "outputs" / "dual_view_retrieval"
    model_dir: Path = PROJECT_DIR / "models"
    patient_map_csv: Path | None = None  # 如果有，CSV 必须包含 uid,patient_id。
    # 当前下载的 CSV 只有 study uid，没有独立 patient ID。
    # 默认要求可靠的患者映射；确认数据确为每位患者一个 study 后才可设 True。
    # 此时输出会明确写 study-proxy，不能声称独立核实了 patient identity。
    allow_study_proxy: bool = False
    study_proxy_reason: str = ""  # 开启 proxy 时记录核实过的数据来源/一人一 study 依据。
    split_seed: int = 42
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    model_repo: str = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    model_revision: str = "main"  # 首次提取后可替换为 features 中记录的实际 commit。
    context_length: int = 256
    extract_batch_size: int = 4  # 编码器显存不足时先减到 2 或 1。

    # 当前版本：14 V3 D_semantic。两个 BiomedCLIP 编码器冻结，仅训练 W。
    # 以下值与保存的第 200 步 checkpoint 精确一致；重训请使用新的 run_name。
    run_name: str = "semantic_fusion_v3/D_semantic_01_00"
    view: str = "dual"
    train_samples: int | None = None  # 保留用于 checkpoint 身份校验；只支持全量 TRAIN。
    subset_seed: int = 42
    seed: int = 42
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    train_batch_size: int = 64
    max_steps: int = 1000
    eval_every: int = 50
    patience: int = 5  # 连续多少次 validation 检查未改善后停止。
    temperature: float = 0.07

    # D 使用正侧位等权平均；独立报告教师只用于语义训练目标及验证选模。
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

    # 只影响评估/展示，不参与优化。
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
