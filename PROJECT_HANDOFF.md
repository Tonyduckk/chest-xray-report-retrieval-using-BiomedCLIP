# 项目交接：在另一台电脑或新聊天继续

更新日期：2026-11-05。本文件是项目背景和已确定决策的摘要，不是完整聊天记录。放在仓库根目录，避免被 `plan/` 的忽略规则排除。

## 给新聊天的开场说明

> 请先阅读 PROJECT_HANDOFF.md 和 README.md，再查看实际代码与 Git 状态。我正在完成胸片到历史报告的检索课程项目，请沿用现有决定，用中文白话一步一步解释。关键函数保留英文 Args/Returns docstring，Notebook 每个步骤前有中文说明。当前不需要代我安装依赖、下载数据或运行训练/评估；我会自己运行，若需要你执行会明确说明。

## 任务和学习情况

- 用户具备基础 ML 知识，正在学习 ML/CV，PyTorch 尚不熟练。解释项目专有术语时使用具体例子，不把简单问题扩展成复杂模型路线。
- 原电脑为 Windows 桌面机，RTX 5060；原仓库目录为 `D:\UST\2026Fall\COMP4471\project`。新电脑路径可以不同，配置默认相对仓库根目录。
- GitHub 仓库：`https://github.com/Tonyduckk/chest-xray-report-retrieval-using-BiomedCLIP`。
- 任务是输入胸片，从候选库返回 top-K 既有报告原文。它不是生成新报告，也尚未验证临床可用性。
- TA 要求补充：对比学习目标、负例选取规则、baseline 比较。
- Milestone 要求为指定 CVPR 2022 模板的 2–3 页报告，含 Introduction、Problem Statement、Technical Approach、Preliminary Results 等，Canvas 提交。确切截止时间以课程为准，不把旧的七日安排当成已确认日期。

## 已实现的模型方案

1. 固定使用 `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`，图像和文字编码器都冻结。
2. 每次检查固定选一张 frontal 图像；文字用 Impression 在前、Findings 在后，两段均空则排除。
3. 缓存 L2 归一化的 512 维图文特征。
4. 只训练图像端额外的小层 W：`nn.Linear(512, 512, bias=False)`，无额外激活函数，单位矩阵初始化，输出再次 L2 归一化。
5. 使用单方向 image-to-text InfoNCE/交叉熵；同一 batch 的原配对是正例，其余报告作负例。不同患者的相近或相同报告可能成为 false negatives，这是已知限制。
6. 比较 `random`、`frozen`、`adapter`。主要 baseline 是直接用冻结 BiomedCLIP 检索。
7. 在完整 validation gallery 上以 R@5 选 checkpoint，支持 epoch 0、同分保留更早 epoch、early stopping。test 留到选择完成后。
8. 排名指标为 Recall@1/5/10 和 median rank；另有 top-K 案例、CheXbert 五类病理文字标签 F1、单视角相似度 Grad-CAM 和新图检索。

W 是让现有特征适合 IU 配对检索的轻量适配方法，不声称是新算法。当前训练使用全部 train 配对，不是已经设计好的 n-shot 实验。若研究训练样本数量，应明确说用了多少组 study 配对。

## 新增研究计划：双视角，尚未实现

研究问题：**加入侧面片后，是否比只用正面片找得更准？**用户目前只要求写入计划和画 overview，没有要求修改现有代码实现双视角。

计划方法：同一次检查的一张正面片和一张侧面片分别经过同一个固定图像编码器，各自归一化，取向量平均后再归一化，形成一个 512 维 study 向量。适配版本在融合后加 W。两张图共同对应一份报告，是一个训练样本。

公平实验使用同一批双视角齐全且报告有效的 study，以及相同分组切分、文字、候选库、指标、seed 和调参预算：

| 方法 | 输入 | 训练 |
|---|---|---|
| A | 只用正面片 | 不训练 |
| B | 只用正面片 | 训练 W_single |
| C | 正面片 + 侧面片，平均融合 | 不训练 |
| D | 正面片 + 侧面片，平均融合 | 单独训练 W_dual |

核心比较为 C 对 A、D 对 B，检查侧面片效果；B 对 A、D 对 C 检查小层效果。两个 W 都从单位矩阵初始化，编码器始终共享同一套固定权重。不把全量单视角分数与较小双视角子集直接比较。

双视角已写入本地总计划和 milestone 计划；模型图在 [figures/model_overview.png](figures/model_overview.png)，另有 SVG。双视角仍是计划，不得描述成已完成或已提升性能；当前 Grad-CAM 也仅解释单视角。

## 文件入口

| 文件 | 用途 |
|---|---|
| `01_Data_Preparation.ipynb` | 数据清理、划分、特征提取 |
| `02_Train_Retrieval.ipynb` | baseline、训练 W、validation 比较 |
| `03_Evaluate_Retrieval.ipynb` | 最终 test、CheXbert |
| `04_Visualization.ipynb` | top-K、Grad-CAM、新图检索 |
| `retrieval/config.py` | 路径和微调参数集中配置 |
| `retrieval/data_utils.py` | 配对、清理、分组划分 |
| `retrieval/models/biomedclip.py` | 编码器、W、损失、checkpoint 加载 |
| `retrieval/features.py` | 图文特征缓存 |
| `retrieval/solver.py` | 训练与模型选择 |
| `retrieval/evaluate.py` | 排名指标和比较 |
| `retrieval/clinical.py`、`vis_utils.py`、`inference.py` | 临床文字、可视化、推论 |

所有关键函数已有英文 docstring。不要退回把全部实现塞进一个文件的旧结构。旧的复杂方案已废弃，不增加新模型路线、文本消融、多 seed 汇总或额外排名指标作为必做任务。

## 数据与跨电脑迁移

原机已经下载 IU 整理版，位于：

```text
dataset/
  indiana_reports.csv
  indiana_projections.csv
  images/images_normalized/*.png
```

`indiana_reports.csv` 包含 uid、MeSH、Problems、image、indication、comparison、findings、impression；`indiana_projections.csv` 包含 uid、filename、projection。同一报告可能对应正面和侧面图像。

当前 CSV 没有独立 patient_id。真正按患者分组时需提供可靠的 uid/patient_id 映射。没有映射时，只有核实该 IU 版本确为每人一个 study 后，才允许显式打开 `allow_study_proxy=True`，并披露假设；默认 False。不要凭空生成 patient ID 或声称已经独立验证患者隔离。

GitHub 不包含 `.gitignore` 排除的数据、权重、outputs、external、虚拟环境和 plan：

- `dataset/` 可以从原机复制，或按 README 重新下载。
- 新电脑创建自己的 Python 3.11 环境并安装 requirements；不要复制 `.venv/` 作为跨平台安装方法。当前 requirements 针对 NVIDIA CUDA 12.8，其他硬件需另选兼容 PyTorch。
- BiomedCLIP 首次加载自动下载，已有本地缓存可复用；不需要 PMC-15M 预训练数据。
- CheXbert 仅在做相应指标时需要额外的官方源码和 checkpoint，路径见 README。
- 新机按 Notebook 01 生成数据清单和特征、Notebook 02 训练 W。若要保留已训练进度，应另行传输相关 outputs、权重和配置；它们不会随 git pull 到来。
- 清单含原机绝对图像路径，缓存和 checkpoint 会检查数据/特征签名。换机器后不能假设只拷贝 best.pt 就能直接复用；先核对路径和版本，不要为绕过报错删掉校验。
- 总计划、milestone 计划和下载笔记在本机 `plan/`，此目录被忽略。需要原文件时另行复制这个文件夹；交接摘要本身不放在 plan 中。

## 当前进度与下一步

已经提供模块代码、4 本 Notebook、固定版本 requirements、README、overview 和带白话术语解释的计划。助手没有运行模型、训练或评估，不能把代码交付当成实验已完成；接手时检查用户自己是否已有 outputs 和实际结果。

迁移前，本地有 README、.gitignore 等尚未提交的变化，以及计划文件移入 plan 后的旧路径删除记录。先审阅 git status，再提交并推送希望带走的文件。本交接文件也需要提交后，另一台电脑才可从 GitHub 获得。

接手后的顺序：确认实际代码与配置、准备环境与数据、先拿可信 frozen baseline、再训练 W。双视角是否开始实现，等待用户明确安排。每完成一项实测后，在本文件记录日期、配置、输出路径和真实结果，便于下次换机继续。

## 如何接续原聊天

GitHub 只同步仓库文件，不保存 Codex 原聊天。根据 [OpenAI 官方远程连接文档](https://learn.chatgpt.com/docs/remote-connections)，功能可用时可以：

- **远程继续原聊天：**两台设备使用同一账号与工作区，在原机 Settings → Connections → Control this Mac or PC 允许连接，在另一台支持的桌面客户端通过 Control other devices 连接原机。工作仍在原机执行，原机需保持应用运行、联网和唤醒。
- **转移聊天执行位置：**先连接目标主机，并在两边保存同一 Git 仓库的项目；在聊天底部的运行位置选择目标，使用 Hand off。它转移聊天和 Git 状态，不应当作被忽略数据和 Python 环境的完整备份。
- **没有相应入口时：**在新电脑 clone 仓库、用 Codex 打开该仓库目录，新建聊天并粘贴本文件开头的开场说明。这会接续项目背景，不等于恢复逐条原聊天记录。

不同版本或工作区的功能入口可能不同，不能假定只登录同一账号就一定会自动出现这条本地聊天。此处仅提供操作说明，尚未替用户配对设备或转移聊天。
