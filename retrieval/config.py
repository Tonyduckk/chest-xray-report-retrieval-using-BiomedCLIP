"""所有路径和超参数集中在这里；Notebook 也可以通过 Config(...) 覆盖。"""

from dataclasses import dataclass
from pathlib import Path


# 路径相对 project 文件夹，移动整个项目或放到 Colab 后不需要改绝对路径。
PROJECT_DIR = Path(__file__).resolve().parents[1]


@dataclass
class Config:
    data_dir: Path = PROJECT_DIR / "dataset"
    output_dir: Path = PROJECT_DIR / "outputs" / "core_retrieval"
    model_dir: Path = PROJECT_DIR / "models"
    patient_map_csv: Path | None = None  # 如果有，CSV 必须包含 uid,patient_id。
    # 当前下载的 CSV 只有 study uid，没有独立 patient ID。
    # 默认要求可靠的患者映射；确认数据确为每位患者一个 study 后才可设 True。
    # 此时输出会明确写 study-proxy，不能声称独立核实了 patient identity。
    allow_study_proxy: bool = False
    split_seed: int = 42
    val_fraction: float = 0.15
    test_fraction: float = 0.15
    model_repo: str = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    model_revision: str = "main"  # 首次提取后可替换为 features 中记录的实际 commit。
    context_length: int = 256
    extract_batch_size: int = 4  # 编码器显存不足时先减到 2 或 1。

    # FINE-TUNING：只训练图像端 512→512 线性层，BiomedCLIP 两个编码器均冻结。
    # 调这些参数时更换 run_name；只用 validation R@5 选择，不看 test。
    run_name: str = "adapter_v1"
    seed: int = 42
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    train_batch_size: int = 64
    max_epochs: int = 20
    patience: int = 4
    temperature: float = 0.07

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
