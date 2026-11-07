# 胸片报告检索：语义目标与多视角融合

入口：[Chest_Xray_Retrieval.ipynb](Chest_Xray_Retrieval.ipynb)。当前版为 29 个代码块（01–28 主流程，加 29 独立补评估），每块都有中英说明。**所有训练只用全部 train studies**，不再运行不同样本量实验。历史 Notebook 含输出的备份保存在 legacy_notebooks/，旧 abcd_v1 权重与结果保留；当前实验使用 semantic_fusion_v3。

## 开始运行

在仓库目录、自己的 Conda 环境执行：

~~~bat
conda activate COMP4471project
python -m pip install -r requirements.txt
jupyter lab
~~~

打开 Notebook，Restart Kernel，再从 01 顺序运行。依赖新增 bert-score==0.3.13，其余核心版本保留。当前环境是 Python 3.11 / RTX 4060；显存不足时先把 semantic_batch_size、bertscore_batch_size、extract_batch_size 降到 2 或 1。

第 02 块主要开关：RUN_TRAINING=True、RUN_BERTSCORE=True、RUN_CHEXBERT=True、RUN_FINAL_TEST=False、RUN_CASES=True、RUN_GRADCAM=False。当前本地 CheXbert 源码和权重已经准备好；新环境可用第 29 块自动补齐资源。已有且配置匹配的训练组会复用；中断产生的未完成组不会冒充完成结果，需另取 run_name。

第 07 块复用现有 BiomedCLIP train/val 特征。第 08 块首次下载独立医学文本 teacher，BERTScore 首次运行也会下载自己的文本模型；以后缓存复用。编辑本次没有执行模型、训练、数据处理或评估，只检查静态语法/结构。第 06 块的人工张量检查由用户运行。

## 研究问题与方法

1. 在相同冻结 BiomedCLIP 特征上，报告语义软目标是否比仅原配对 InfoNCE 更好？
2. 在相同 loss 和参数下，正位、等权双图、验证集选出的加权双图有何差别？

学生模型始终为：冻结图像 encoder → 512 维向量 → identity 初始化、无 bias 的 512×512 W → L2 normalize。BiomedCLIP 文本 encoder 也冻结。它是已有报告检索，不生成新报告，也没有解冻完整 BiomedCLIP。

| 方法 | 输入/融合 | 训练目标 |
|---|---|---|
| A / L / C | 正位 / 侧位 / 等权双图 | 冻结对照 |
| C_weighted | validation 选出的固定 alpha | 冻结对照 |
| B_paired / B_semantic | 正位 | 原始 / 混合语义 loss |
| D_paired / D_semantic | 等权双图 | 原始 / 混合语义 loss |
| W_paired / W_semantic | 相同 alpha 的加权双图 | 原始 / 混合语义 loss |
| B_previous / D_previous / *_previous_tuned | 历史全量权重 | 旧 R@5 选择规则，仅作历史参考 |

所有新训练组使用全部 train studies、相同 seed=42、AdamW、lr=1e-4、weight_decay=1e-4、batch=64、student temperature=0.07、最多 1000 updates、每 50 steps 验证、patience=5。各组从 identity 独立开始；最后单例并入前一批。训练永远不使用 val/test 报告作负例或软目标。

### 语义目标

独立 teacher：[S-PubMedBert-MS-MARCO](https://huggingface.co/pritamdeka/S-PubMedBert-MS-MARCO)，使用模型卡规定的 masked mean pooling，350-token 上限，然后 L2 归一化；它和 BiomedCLIP 的对齐文字向量是不同权重。首次提取记录实际 commit、版本、UID 顺序、报告内容 hash 和截断率。

对训练 batch 的每个原报告，计算它与 batch 候选报告的 teacher cosine，构造：

~~~text
p = softmax(image_to_report_scores / student_temperature)
q = softmax(teacher_report_cosines / semantic_temperature).detach()
L_semantic = -mean_i sum_j q_ij * log(p_ij)
L = (1 - lambda) * L_paired + lambda * L_semantic
~~~

lambda=0 与旧配对交叉熵及梯度一致。q 不参与反向传播，W 通过 p 接收梯度。没有对离散 argmax 选出的文本直接求 loss。teacher 的高相似度不保证否定、侧别、疾病程度一致；不能把它叫作已验证的 ClinicalSim。

第 09 块保留用户指定的随机数组形式。np.random.seed(1) 后，从可编辑范围随机抽取 alpha、lambda、tau_s。默认 alpha 有正位/侧位/均值三个控制点与两项随机值；lambda 抽两项，tau_s 抽一项。由三种训练输入产生 3 个 paired 对照 + 6 个 semantic 候选 = 9 组全量训练。第 17 块直接展示 lambda → tau_s → family 嵌套循环。当前阶段固定 LR/weight decay，以隔离 loss 与融合的作用；旧大规模随机搜索实现保留供历史复现。

所有**新**训练组默认以 validation Top-1 teacher report cosine 保存 checkpoint，包括 step 0，同分保留较早 step。这个指标也用于冻结 alpha 选择。最后选择一组让 B/D/W 平均验证指标最高的共同 lambda/tau_s，三种融合共用，避免把不同 loss 参数混入融合比较。可在开始新目录前将 selection_metric 改为 R@5；所有新对照必须统一。独立 BERTScore/CheXbert 不参与自动选权重。历史模型原来按 R@5 选择，与新模型的直接差别不能全部归因于 loss。

### 融合建议的修正

单位向量 f、l、t 下，v=alpha*f+(1-alpha)*l：

~~~text
cos(normalize(v), t) = (alpha*cos(f,t) + (1-alpha)*cos(l,t)) / ||v||
~~~

同一个 query 的 ||v|| 对所有候选报告相同且为正，所以固定权重的 embedding-level fusion 与 similarity-level fusion 排名等价（近似相等分数可能受浮点误差影响）。第 12 块验证这一点，不把二者当成两个独立方法。这个结论不自动推广到视角专属网络、非线性融合或逐报告变化的权重。

第 12 块也展示 train 正侧位 cosine、平均向量范数、各视角与配对报告的 cosine，并统计模拟 train batch 的重复文本与高相似度比例。后者只是潜在假负例线索，不是真实临床标签。

## 指标和解释

| 指标 | 含义 |
|---|---|
| R@1/5/10、median_rank | 是否检索到原始 UID；排名越小越好 |
| exact_text_R@1/5/10 | 候选报告与原报告字符串完全相同也算匹配 |
| report_cosine_top1 | 独立 teacher 中的原报告/实际 Top-1 cosine；也是选择代理 |
| teacher_cosine_lift_over_random | teacher cosine 减去同 gallery 随机检索的期望值 |
| report_cosine_mean_top5 | 前五份报告与原报告 cosine 的平均 |
| report_cosine_oracle_top5 | 候选前五的最高 cosine；只用于事后评分，不是实际推理选择 |
| biomedclip_report_cosine_top1 | 学生文本空间诊断指标，不是独立证据 |
| BERTScore_P/R/F1 | 独立 RoBERTa-base、10 层、无 IDF/无 baseline rescaling 的原始分数 |
| CheXbert micro/macro F1 | 原报告与实际 Top-1 报告的五类标签一致性及覆盖率 |

BERTScore 使用 [官方实现](https://github.com/Tiiiger/bert_score)，另行固定模型 commit 并按文本对缓存结果；不参与训练目标或参数选择。它仍不保证医学事实正确。CheXbert 使用 [官方源码](https://github.com/stanfordmlgroup/CheXbert) 与 [Stanford AIMI 发布的权重](https://huggingface.co/StanfordAIMI/RRG_scorers/blob/6646433b3ad83a10f6e141db76d0ece44312b236/chexbert.pth)。原 README 的 Box 地址已失效，因此改用固定 commit 的 Stanford 权重，校验 SHA256。源码放 external/CheXbert，权重放 models/chexbert.pth，当前本地已准备好。只对 reference=positive/negative 的位置计算五病理 F1；额外报告双方标签均明确时的阳性/阴性一致率和矛盾率、双方覆盖率、检索报告未知标签比例。只出现负例的类别 F1 可能无定义，不能用高阴性一致率代替阳性检索效果。当前没有加 RadGraph 运行依赖；临床标签评估用现有 CheXbert 路径。没有 CheXbert 结果时明确 pending，不将普通文本相似度当临床结果。

保留原指标才能对照历史，新增语义指标不能和旧 Recall 直接比数值大小。所有分数都是报告匹配代理，不是图像诊断准确率。Top-1 集中度、固定案例与独立指标应一起解读。

## Notebook 顺序

| 块 | 内容 |
|---|---|
| 01–06 | 导入、配置、数据、同一划分、抽样和人工张量检查 |
| 07–09 | 学生/teacher train-val 缓存、随机候选计划 |
| 10–11 | 不训练，重新评估已有模型并增加独立内容指标 |
| 12–14 | train 诊断、融合权重验证、全量训练计划 |
| 15–16 | 三个 paired 对照训练与验证 |
| 17–18 | 随机语义参数嵌套循环、学习曲线 |
| 19–21 | 保存共同最佳语义参数、受控对比、独立验证指标 |
| 22–24 | 固定方案、可选最终 test、分析指标 |
| 25–28 | 固定案例、可选热图、新输入演示、统一成果表 |
| 29 | 只对已经保存的报告对补跑 CheXbert，无需重跑训练 |

## 数据与输出

数据仍位于 dataset/indiana_reports.csv、dataset/indiana_projections.csv、dataset/images/images_normalized/。共同双视角 cohort、group split、图像去重与 UID 顺序沿用现有审计。当前数据 3376 studies，train=2362、val=507、test=507。缺乏独立患者 ID，Notebook 依赖 [IU 原始收集论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC5009925/) 的一人最多一 study 来源说明；假设当前 CSV 保留原 study 身份，不把患者隔离写成已独立核验。

新目录 outputs/dual_view_retrieval/runs/semantic_fusion_v3/ 保存：

- study_plan.json、fusion_selection.json：候选、模型/数据身份、验证集 alpha 选择。
- study_search_progress.csv、best_so_far.json：每组完成后的进度和临时最佳路径。
- 每组 best.pt、history.csv、training_summary.json：真正验证集最佳权重和训练记录。
- best_parameters.json：共同最佳语义参数，以及三种 paired/semantic 的路径和 SHA256。
- val/ 或 test/final_overview.csv、controlled_metric_deltas.csv：最终指标与受控差值。
- final_protocol.json：最终测试前冻结的方案与权重身份。

改候选、参数、选择规则时更换 run_name。改变 teacher 配置时更换 semantic_cache_name；改变数据/split/学生模型时更换 output_dir。设置冻结后禁止基于 test 继续搜索。

历史结果及本次变更见 [EXPERIMENT_RESULTS.md](EXPERIMENT_RESULTS.md)。旧 random_grid_v2 已完成，B/D 最佳 R@5 均为 42/507；新语义与融合实验尚待用户运行。

## 已完成训练后，只补 CheXbert

当前本地已安装固定版官方源码和约1.31GB权重，尚未运行模型评价。无需重新安装依赖或训练，在仓库目录激活原 Conda 环境后执行：

~~~bat
python -m retrieval.clinical --run-name semantic_fusion_v3 --split val
~~~

也可以仅运行 Notebook 第29块；这一块自带所需导入与配置，不要求执行前面的训练格。新环境缺资源会下载并验证；已存在的资源会先校验。首次模型推理可能还会下载 bert-base-uncased 基础权重/固定 tokenizer，随后复用缓存。沿用项目 requirements，不安装官方仓库早期的旧版 requirements。

入口只读取该 run 的 val/final_overview.csv 和各方法 *_report_scores.csv，核对 query UID、原报告、Top-1 UID/文本一致后对唯一文本打标签。没有图片特征提取、没有检索重算、没有优化器、没有 W 权重更新，也不修改选 checkpoint 的规则。

输出：clinical_comparison.csv、各方法 *_chexbert_classes.csv、*_chexbert_pairs.csv、chexbert_report_labels.csv、clinical_protocol.json；更新 final_overview.csv 与 completion_status.json，首次更新保留 final_overview_before_chexbert.csv。标签按文本与模型协议缓存，后续补评估不会重复标注相同文本。新增字段 micro_F1/macro_F1 是五病理阳性标签F1，polarity_agreement/contradiction_rate 只在双方标签明确的地方计算，需结合 reference_coverage、both_known_coverage 与 retrieved_unknown_fraction 解读。这些仍不是整份报告正确率。

CheXbert 当前只用于事后评估。若以后明确决定用它挑 checkpoint 或生成训练软目标，才会改变训练/模型选择方案，应新建实验；本次没有这样修改。
