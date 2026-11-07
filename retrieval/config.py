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

    # FINE-TUNING：只训练图像端 512→512 线性层，BiomedCLIP 两个编码器均冻结。
    # 调这些参数时更换 run_name；只用 validation R@5 选择，不看 test。
    run_name: str = "abcd_v1"
    view: str = "frontal"  # frontal: A/B; dual: C/D，共用双视角齐全的 studies。
    train_samples: int | None = None  # None = 全部 train studies；不是每类 n-shot。
    sample_budgets: tuple[int, ...] = ()  # Current workflow uses ALL train studies only.
    subset_seed: int = 42
    seed: int = 42
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    train_batch_size: int = 64
    max_steps: int = 1000  # 各样本量使用相同更新步数上限，不继承上个实验的 W。
    eval_every: int = 50
    patience: int = 5  # 连续多少次 validation 检查未改善后停止。
    temperature: float = 0.07

    # v3: same frozen student, independent report teacher, and full-data ablations.
    fusion_alpha: float = 0.5  # frontal weight; dual features are normalized AFTER mixing.
    semantic_weight: float = 0.0  # 0 exactly preserves the original paired InfoNCE.
    semantic_temperature: float = 0.1
    selection_metric: str = "R@5"  # v3 explicitly uses report_cosine_top1 for ALL new runs.
    semantic_cache_name: str = "spubmedbert_v1"
    semantic_model_repo: str = "pritamdeka/S-PubMedBert-MS-MARCO"
    semantic_model_revision: str = "main"  # Resolved commit is pinned at first extraction.
    semantic_max_length: int = 350
    semantic_batch_size: int = 4
    bertscore_model_repo: str = "FacebookAI/roberta-base"
    bertscore_model_revision: str = "main"
    bertscore_num_layers: int = 10
    bertscore_batch_size: int = 4

    # Random search tunes the existing W on all train studies, using val only.
    search_name: str = "random_search_v1"
    search_mode: str = "joint"  # joint: old draws; cartesian: explicit Notebook candidate arrays.
    search_values: dict | None = None  # Parameter arrays for cartesian mode, recorded in the plan.
    search_trials: int = 12  # Includes the original setting as trial 0.
    search_seed: int = 2026
    search_learning_rate: tuple[float, float] = (1e-6, 3e-4)
    search_weight_decay: tuple[float, float] = (1e-6, 1e-2)
    search_temperature: tuple[float, float] = (0.02, 0.12)
    search_batch_sizes: tuple[int, ...] = (32, 64, 128, 256)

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
    def search_dir(self):
        return self.run_dir / self.search_name

    @property
    def semantic_dir(self):
        return self.output_dir / "report_features" / self.semantic_cache_name
