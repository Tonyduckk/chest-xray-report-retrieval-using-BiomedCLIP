# IU X-Ray 报告检索：assignment 风格模块版

仓库包含代码、Notebook、README 和图表；数据集、权重、特征缓存与实验输出保留本地，由 `.gitignore` 排除。个人计划文件在 `plan/`，目前也不上传。其他人需要的下载入口和复现步骤直接列在本 README，运行项目不依赖这些个人计划文件。

换电脑或新开聊天继续时，先读 [项目交接说明](PROJECT_HANDOFF.md)，里面记录了已确定的方法、尚未实现的双视角计划和运行约定。

结构参考本地 `PA/assignment2_colab/assignment2/`：根目录按任务分 Notebook，共享实现放在 Python 包中，`data_utils.py` 管数据、`solver.py` 管训练、模型放在子目录。这里使用自己的 `retrieval/` 包，不改动 assignment 文件；保留 PyTorch 自动求导。每个 Notebook 代码格前都有中文说明，模块中的功能段也有注释。代码没有代你运行，未产生实验结果。

沿用已经选定的简化方案：**冻结 BiomedCLIP 的配对图像/文本编码器，只训练一个图像端线性 adapter**。这与最初 proposal 的 DenseNet/Swin + CXR-BERT 选型不同，提交 milestone/最终报告时应更新 Technical Approach，不能把实际模型写成原始选型。这里没有加入第二条模型路线。

## 文件与职责

| 文件 | 职责 |
|---|---|
| `01_Data_Preparation.ipynb` | 数据清理、划分、提取 train/val 特征 |
| `02_Train_Retrieval.ipynb` | baseline、微调和 validation 选模型 |
| `03_Evaluate_Retrieval.ipynb` | 最终 test 和 CheXbert |
| `04_Visualization.ipynb` | top-K、Grad-CAM、新图检索 |
| `retrieval/config.py` | 路径、患者映射、微调参数 |
| `retrieval/data_utils.py` | frontal 筛选、Impression + Findings、固定划分 |
| `retrieval/models/biomedclip.py` | BiomedCLIP、图像 adapter、InfoNCE 损失；对应 assignment 的模型子目录 |
| `retrieval/features.py` | 冻结特征提取和读取 |
| `retrieval/solver.py` | 训练、validation 选模型、early stopping |
| `retrieval/evaluate.py` | validation/test、三种 baseline 比较、top-K CSV |
| `retrieval/clinical.py` | CheXbert 病理标签一致性 |
| `retrieval/vis_utils.py` | 胸片及报告展示、Grad-CAM |
| `retrieval/inference.py` | 一张新胸片检索历史报告 |
| `retrieval/utils.py` | 保存文件、随机种子、缓存身份检查 |

删去了：文本区段消融、多训练随机种子汇总、多方向损失选择、重复随机 baseline 实验、MRR 和重复文本宽松排名指标。CheXbert 与 Grad-CAM 属于原 proposal，因此保留；第一轮跑通 baseline 时可以先不调用，最终项目仍需要完成。

## 安装与数据

使用 Python 3.11 独立环境。现在只维护一份 **`requirements.txt`**，项目和 Notebook 直接使用的第三方库全部列出并固定为 `==` 版本，同时显式固定主要模型加载依赖。已包含 PyTorch、torchvision、JupyterLab、IPython、ipykernel 和 ipywidgets，不再要求你另选 PyTorch 版本。在 `project` 目录安装：

```text
python -m pip install -r requirements.txt
```

该清单以你的 Windows 桌面 RTX 5060 为目标，固定 `torch==2.7.1+cu128`、`torchvision==0.22.1+cu128`。配对版本与 CUDA 12.8 安装源依据 [PyTorch 官方历史版本表](https://pytorch.org/get-started/previous-versions/)，Blackwell 支持见 [PyTorch 2.7 发布说明](https://pytorch.org/blog/pytorch-2-7/)。`open_clip_torch==2.23.0`、`transformers==4.35.2` 沿用 [BiomedCLIP 官方加载示例](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)。这是固定的目标版本清单，未安装或实测，不声称是本机验证过的环境。

`pathlib`、`json`、`hashlib`、`dataclasses`、`importlib`、`random`、`re`、`sys`、`warnings`、`argparse` 属于 Python 标准库，无需 pip 安装。依赖里的安装名称与代码名称可能不同：`PIL` → `Pillow`，`sklearn` → `scikit-learn`，`open_clip` → `open_clip_torch`，`huggingface_hub` → `huggingface-hub`，`IPython` → `ipython`。其他间接依赖由 pip 根据这些版本自动解析；本文件不是安装后导出的完整环境锁文件。

Notebook 选择该环境的 kernel。从 `project` 或其父目录打开均可，也可执行 `jupyter lab` 后打开。每本 Notebook 都有自己的导入格，不依赖另一本的内存变量；通过保存的数据清单、特征和 checkpoint 衔接。Colab 需要先放入整个 `project` 文件夹并选择兼容的 Python 环境，不能只上传 Notebook。

默认目录对应已下载的数据：

```text
project/
  dataset/
    indiana_reports.csv
    indiana_projections.csv
    images/images_normalized/*.png
  01_Data_Preparation.ipynb
  02_Train_Retrieval.ipynb
  03_Evaluate_Retrieval.ipynb
  04_Visualization.ipynb
  requirements.txt
  retrieval/
    config.py
    data_utils.py
    features.py
    solver.py
    evaluate.py
    clinical.py
    vis_utils.py
    inference.py
    utils.py
    models/
      biomedclip.py
```

**患者划分的实际限制：**你的 CSV 只有 study `uid`，没有独立 `patient_id`。若有可靠映射，在 `Config.patient_map_csv` 设置包含 `uid,patient_id` 的 CSV。没有映射时，仅在核实这个 IU 数据版本确为每位患者一个 study 后，显式设置 `allow_study_proxy=True`；输出会写明这是 study-proxy 假设，不能称为独立验证的 patient-level split。默认关闭，避免无声地违反 proposal。不能用随机生成的 patient ID 来补齐。

一份 study 保留一张 frontal；同患者及完全相同像素的图像绑定同组，约 70/15/15 分 train/val/test。人数/组数导致实际比例略有差异。两段报告都为空则剔除，缺失/不可读图像数量和划分依据写入 `data_audit.json`。改变原始图像或 CSV 后应重新准备数据并提取特征。

## 别人从 GitHub 获取代码后，需要准备什么？

第一次获取项目使用 `git clone`；已经有本地仓库时才使用 `git pull` 更新。更新代码不会自动删除已经放在本地的 dataset、模型缓存或训练输出，也不必每次重新下载它们。

| 项目 | 是否需要另行准备 | 具体做法 |
|---|---|---|
| Python 与依赖库 | 新环境需要安装 | 使用 Python 3.11，执行上面的 `python -m pip install -r requirements.txt`。当前清单面向 NVIDIA GPU/CUDA 12.8；其他平台需要选择适用的 PyTorch 构建。 |
| IU 图像和两张 CSV | 需要手动下载 | 从 [IU Kaggle 整理版](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university) 获取，按上面的 dataset 结构放置；使用两个 CSV 建立图像与报告对应。不是去下载 BiomedCLIP 的 PMC-15M 预训练数据。 |
| 患者映射或 study-proxy 配置 | 需要核实并设置 | 按上一节配置 patient_map_csv；无独立患者映射时，只有核实每位患者一个 study 的来源假设后，才显式打开 allow_study_proxy。不能只安装依赖就跳过这项数据设置。 |
| BiomedCLIP 权重与配置 | 首次自动下载 | Notebook 01 调用 load_encoder 时，从 [官方模型库](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) 下载权重和配置；相关文字模型/tokenizer 文件也由加载工具按需获取。之后复用本地缓存。 |
| CheXbert 源码和 checkpoint | 仅临床指标阶段需要额外下载 | 从 [官方源码](https://github.com/stanfordmlgroup/CheXbert) 下载到 external/CheXbert，从其 README 的 [checkpoint 入口](https://stanfordmedicine.box.com/s/c3stck6w6dol3h36grdc97xoydzxd7w9) 获取权重，设置 chexbert_repo 和 chexbert_checkpoint。只跑基础检索不需要它们。 |
| 数据清单、split、图文特征 | 本地运行生成 | 运行 Notebook 01，保存到 outputs/core_retrieval。它们不是 GitHub 下载时自带的文件。 |
| 训练好的小层 W | 当前仓库不提供 | 运行 Notebook 02 训练，生成 best.pt；冻结 baseline 不需要 W。只下载源码不会得到作者机器上的训练结果。 |

实际顺序：准备环境与 IU 数据、核实数据分组依据、运行 01 生成清单与特征、运行 02 得到 baseline 并训练 W、选好设置后运行 03、最后用 04 查看案例和热图。要运行 03 的 CheXbert 部分，再准备相应官方源码与权重。

`outputs/` 当前整目录忽略。如果以后要分享正式指标表、训练曲线或划分 ID，可整理到不被忽略的 `results/` 或 `figures/` 并主动提交。复用别人训练好的 W 还需要与它匹配的数据和特征版本；当前最直接的复现方式是按相同设置重新生成特征并训练。

## TA 三项建议如何实现

1. **Contrastive objective：**设归一化图像特征为 `u_i`，文本为 `v_j`，可训练矩阵为 `W`，`z_i = normalize(W u_i)`。使用单方向 image-to-report InfoNCE：

   `L = -(1/B) Σ_i log[exp(z_i·v_i / τ) / Σ_j exp(z_i·v_j / τ)]`。

   `models/biomedclip.py` 用交叉熵实现，温度默认 `τ=0.07`。仅 `W` 更新，初始化为恒等矩阵，两个预训练编码器固定。

2. **Negative sampling：**每轮打乱 train studies、无放回组 batch。对第 i 张图，同 batch 中原配对报告为正例，其余 `B−1` 份报告为负例。默认 batch=64，不使用 validation/test negatives，也不增加 hard-negative mining。不同患者可能有内容相同/相近的报告，因此存在 false negatives；这是本基线的限制，不能解释成医学上互斥。

3. **Baseline comparison：**固定 seed 的 random ranking、未训练 frozen BiomedCLIP、frozen BiomedCLIP + trained adapter。三者使用完全相同的 query、候选报告和划分。random 是一次可复现随机排名；相似度只对后两者有含义。训练 checkpoint 根据 validation R@5 选择，平分保留更早 epoch；若无提升，可保留 epoch 0 并如实报告。

## 运行顺序与微调位置

按文件名前的 01 → 02 → 03 → 04 顺序执行，各本内部从上到下运行。统一修改 `retrieval/config.py`，再重新运行 Notebook 的导入格创建新的 `cfg`。所有 Notebook 使用同一个 `run_name`，避免训练后评估了别的实验。

- **开始训练：**`02_Train_Retrieval.ipynb` 第 3 部分将 `RUN_TRAINING=True`，调用 `retrieval.solver.train(cfg)`。
- **调参数：**修改 `config.py` 中的 `learning_rate`、`weight_decay`、`temperature`、`train_batch_size`、`max_epochs`、`patience`，并重新运行导入格。每次新实验更换 `run_name`，比如 `adapter_lr3e4`；已有 checkpoint 不会被默默覆盖。
- **训练范围：**当前只训练图像 adapter，参数量为 512×512；没有全量微调 ViT 或 BERT。这是有意控制的项目范围。
- **训练 batch 与显存：**`extract_batch_size` 控制大编码器提取特征时的显存；`train_batch_size` 控制对比训练时的负例数量，两者不同。
- **最终 test：**只在选好设置后，在 `03_Evaluate_Retrieval.ipynb` 第 2 部分开启 `RUN_FINAL_TEST=True`。不能反复用 test 排名选择超参数。基线可先独立跑，不需要 adapter checkpoint。

也可以在 `project` 目录使用下面的模块入口；它们同样使用 `config.py` 的配置：

```text
python -m retrieval.solver
python -m retrieval.evaluate --split val
python -m retrieval.evaluate --split val --baseline-only
python -m retrieval.evaluate --split test --final-test
```

这些命令要求先完成数据/对应 split 的特征提取。没有单元测试文件 `test.py`；这里的“test”指 `evaluate.py` 对保留测试集的评估。

## Proposal 中的指标与定性分析

- **Recall@1/5/10、median rank：**每张图检索该 split 的全部报告，原配对 study UID 是唯一正确项。Recall 输出 0–1，写报告可乘 100%。这衡量原配对检索，不表示所有语义近似报告都错误；重复正常报告会造成排名歧义。
- **CheXbert：**比较 query 的原报告与 top-1 检索报告的文本标签，不是直接从图像读疾病。报告 Atelectasis、Cardiomegaly、Consolidation、Edema、Pleural Effusion 五类的 per-class/micro/macro F1。参考标签 uncertain/blank 排除，并报告覆盖率；检索标签只有 positive 算阳性，额外报告未知率。F1 无定义时留空，macro 只平均有定义的类别并记录数量。
- **Top-K：**三个方法为同一批固定随机抽取的 query 输出原图路径、原报告和前 5 份报告。不要只展示成功样本。
- **Grad-CAM：**在 ViT 的最后一个 block 的 `norm1` 上，对 image–retrieved-report cosine similarity 求梯度。热图叠在实际预处理后的图像上。没有病灶位置标注时，这是探索性检查，不能单靠热图证明准确定位。
- **新图检索：**`inference.py` 只需要图像，用 train 报告作为已有历史库，返回 top-K 原文。它与测试时“在 test 候选库找原配对”的 benchmark 不同，不在新图示例上计算配对 Recall。

CheXbert 使用 [官方源码](https://github.com/stanfordmlgroup/CheXbert) 与 [官方 checkpoint](https://stanfordmedicine.box.com/s/c3stck6w6dol3h36grdc97xoydzxd7w9)。下载并解压后分别设置 `chexbert_repo` 和 `chexbert_checkpoint`；程序要求存在 `external/CheXbert/src/models/bert_labeler.py` 以及 `models/chexbert.pth`（或修改配置）。其他模型首次调用自动下载。CheXbert 不需要你训练。

## 输出与参考

数据清单、特征在 `outputs/core_retrieval/`，每次实验在 `runs/<run_name>/`，包括 `best.pt`、`history.csv`、`config.json`；val/test 子目录保存 `comparison.csv`、逐样本排名、top-K 案例、临床比较和热图。请用实际生成的结果完成 milestone/报告，不预填成绩。

方法来源：[CLIP](https://proceedings.mlr.press/v139/radford21a.html)、[BiomedCLIP 模型卡](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)、[IU 数据论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5009925/)、[CheXbert](https://github.com/stanfordmlgroup/CheXbert)。代码使用既定模型配置，不声称是 DenseNet/CXR-BERT 实现。
