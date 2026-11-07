# 实验结果与修改记录

> 2026-11-06 后续更新：random_grid_v2 已完成；第 11 节记录其真实成绩。第 12 节记录新语义/融合实现，尚未运行。前文“待运行”描述保留为当时状态。

整理日期：2026-11-06（Asia/Shanghai）。以下轮次按项目推进顺序记录，不推断各次训练的具体日期。

本文根据当前保存的 CSV、JSON 和历史对话整理。正式成绩均为 validation；最终 test 尚未运行。最新代码默认指向 random_grid_v2，但该目录尚未生成，因此现有 B_tuned / D_tuned 成绩属于上一轮 random_search_v1。

## 1. 各轮概览

| 轮次 | 改动 | 结果与状态 |
|---|---|---|
| 早期演示 | 单张胸片输入 BiomedCLIP，查看相似报告 | 历史对话中 UID 1 的原报告排第 3；不是完整评估 |
| 第 1 轮：A / C | 整合 Notebook，加入双图平均融合，共用数据划分与候选库 | A 整体优于 C；两者精确找回原报告的能力偏弱 |
| 第 2 轮：B / D | 启用独立 W 训练，比较 4 / 16 / 64 / 256 / all 样本量 | B_all、D_all 的 R@5 都达到 38/507；明显减少集中返回同一报告的现象 |
| 第 3 轮：random_search_v1 | 每次联合随机抽一组 lr / decay / temperature / batch；共 12 组，B/D 分别训练 | B 的 R@5 达到 44/507，D 为 39/507；D 的其他部分指标变差 |
| 第 4 轮：random_grid_v2 | 先随机生成各参数数组，再嵌套循环遍历全部组合；实际循环显示在 Notebook 中 | 代码已准备，尚无新运行结果；不能写成已经提升 |

## 2. 正式实验共用设置

- 数据：IU / Indiana University 胸片与报告整理版。IU 是数据来源，BiomedCLIP 是使用的模型。
- 原始报告数 3851；保留正面、侧面、有效报告齐全的 3376 个 study。
- train / validation / test = 2362 / 507 / 507，split seed = 42。
- 当前正式验证：507 张 query，每张都在该 validation split 的完整 507 份报告中检索。
- 训练 seed = 42；B/D 同样本量使用相同的嵌套训练 UID。all 表示 2362 个训练 study。
- 分组依据是带来源说明的 study-proxy。CSV 没有患者 ID，不能声称独立核实了患者身份；重复图像也绑定到同组。
- BiomedCLIP 图像与文本编码器固定；文本使用 Impression + Findings，最多 256 token。
- 编码器 revision：9f341de24bfb00180f1b847274256e9b65a3a32e。
- 原配对 study UID 是唯一正确答案；其他文字相近的报告仍按未命中计算。

| 方法 | 输入 | 可训练部分 |
|---|---|---|
| A | 正面图 | 无 |
| B | 正面图 | W_single |
| C | 正面图 + 侧面图 | 无；两图特征归一化后平均，再归一化 |
| D | 与 C 相同的融合特征 | 独立 W_dual |

W 为 512×512、无 bias 的线性层，共 262144 个可训练参数，从单位矩阵初始化。B/D 并不是解冻整个 BiomedCLIP；两种方法也不共享训练后的 W。

来源：[data_audit.json](C:/Users/Administrator/Desktop/COMP4471/project/chest-xray-report-retrieval-using-BiomedCLIP/outputs/dual_view_retrieval/data_audit.json)、[features/protocol.json](C:/Users/Administrator/Desktop/COMP4471/project/chest-xray-report-retrieval-using-BiomedCLIP/outputs/dual_view_retrieval/features/protocol.json)。

## 3. 指标如何理解

- Recall@K：有多少比例的查询胸片，在前 K 名找到了原配报告。当前每张胸片只有一个指定正解，因此 R@K = 前 K 命中的胸片数 / 507。越高越好。
- 示例：R@5 = 44/507 = 8.68%，表示 44 张胸片在前五名找到原报告；不是前五份报告中 8.68% 正确。
- Median paired rank：把所有查询的原报告排名排序后取中间值。507 个查询取排序后第 254 个数，越低越好。不是平均排名或命中数量。
- 这些是原配对报告检索指标，不能直接解释成疾病诊断准确率。
- checkpoint 和最佳超参数只按 validation R@5 选择；R@1、R@10、median rank 不保证同时改善。

## 4. 早期单图演示：只用于确认流程能跑通

根据历史对话，输入 UID 1 的胸片时，前五个返回 UID 为 2052、2995、1、1023、332；原报告排第 3，相似度约 0.4232。

该记录来自历史对话，不是现有正式全量评估文件。这里只确认输入图片、编码、相似度检索能够完成；不能把单个案例的排名当作 Recall 或与 507 候选的正式成绩直接比较。

## 5. 第 1 轮：A 与 C，未训练基线

### 改了什么

- 将多个 Notebook 整合成一个运行入口，每个代码块增加中英说明。
- 增加双图片 C：两张图共用冻结的编码器，分别归一化，平均后再归一化。
- A/C 使用相同的双视角齐全 cohort、相同 split、相同报告候选库和排序指标。
- 补充随机基线、数据审计、固定病例，以及严格区分 validation 和最终 test。
- 针对患者映射缺失报错，在 IU Notebook 中记录来源依据并启用 study UID 代理；不是更换模型。

| 方法 | 训练 studies | R@1 ↑ | R@5 ↑ | R@10 ↑ | Median paired rank ↓ | 命中数 @1 / @5 / @10 |
|---|---:|---:|---:|---:|---:|---|
| Random | 0 | 0.20% | 1.18% | 1.97% | 256 | 1 / 6 / 10 |
| A | 0 | 0.59% | 3.94% | 5.13% | 197 | 3 / 20 / 26 |
| C | 0 | 0.39% | 1.58% | 3.75% | 204 | 2 / 8 / 19 |

### 观察

- A 的前五命中数为 20，C 为 8；当前无训练的平均融合没有带来整体收益。
- A 的原报告排名中位数为 197，C 为 204，两者都还有较大改进空间。
- A 最常返回的 UID 1358 出现 107 次（21.10%）；C 的 UID 947 出现 274 次（54.04%）。C 对超过一半查询返回同一报告，区分能力不足。
- 已看到正常报告语义相近但 UID 不同的情况，也看到原报告有积液而返回报告否定积液的情况，不能把低分全部归因于严格评分。

## 6. 第 2 轮：B / D 独立训练与样本量比较

### 改了什么

- 启用原来关闭的 B/D 训练开关，按 4、16、64、256、all 独立训练。每组从 identity 开始，不接着上一个小样本模型训练。
- 不使用 1 个样本，因为 batch 内没有负例，配对对比损失无法提供有效学习信号。
- 训练目标为单向 image-to-report 对比交叉熵；负例仅来自本训练子集的同一 batch。
- 增加每组训练摘要、训练曲线、验证图、样本量曲线、差值表和 Top-1 集中度诊断。
- 相同配置的完整训练复用；最佳 checkpoint 包含训练前 step 0 候选，并按 validation R@5 选择，同分保留较早一步。

原始固定参数：AdamW；lr=1e-4，weight_decay=1e-4，temperature=0.07；batch=min(64,N)，尾部单例并入前一批；最多 1000 次更新，每 50 次检查 validation，连续 5 次不提升则早停。

| 方法 | 训练 studies | R@1 ↑ | R@5 ↑ | R@10 ↑ | Median paired rank ↓ | 命中数 @1 / @5 / @10 |
|---|---:|---:|---:|---:|---:|---|
| B_4 | 4 | 1.78% | 6.31% | 8.09% | 198 | 9 / 32 / 41 |
| B_16 | 16 | 2.37% | 5.92% | 7.89% | 163 | 12 / 30 / 40 |
| B_64 | 64 | 2.37% | 5.33% | 7.89% | 166 | 12 / 27 / 40 |
| B_256 | 256 | 2.17% | 6.90% | 9.66% | 141 | 11 / 35 / 49 |
| B_all | 2362 | 2.17% | 7.50% | 11.44% | 128 | 11 / 38 / 58 |
| D_4 | 4 | 1.58% | 4.14% | 5.92% | 211 | 8 / 21 / 30 |
| D_16 | 16 | 2.17% | 5.13% | 6.71% | 195 | 11 / 26 / 34 |
| D_64 | 64 | 2.37% | 5.52% | 8.28% | 178 | 12 / 28 / 42 |
| D_256 | 256 | 2.37% | 5.92% | 8.48% | 151 | 12 / 30 / 43 |
| D_all | 2362 | 2.37% | 7.50% | 11.83% | 128 | 12 / 38 / 60 |

### 相比未训练基线

- A → B_all：R@5 从 20/507 到 38/507，增加 18 个命中，提升 3.55 个百分点；median rank 从 197 降到 128。
- C → D_all：R@5 从 8/507 到 38/507，增加 30 个命中，提升 5.92 个百分点；median rank 从 204 降到 128。
- B_all / D_all：R@5 都为 38/507；D_all 的 R@1 只多 1 个命中、R@10 只多 2 个命中，尚不能据此认定双图有稳定优势。
- B_all 的最常返回报告占比降至 5.72%；D_all 降至 4.34%。结合 Recall 上升，说明结果对少数报告的集中明显缓解；集中度本身不是准确率。
- 小样本成绩并非随数量单调增长。B_4 的 R@5 高于 B_16/B_64，不能只据单次小样本成绩断言数据越少越好。

### 训练记录

| 方法 | 训练样本 | 最佳 step | 实际更新数 | 最佳是否为初始 identity |
|---|---:|---:|---:|---|
| B_4 | 4 | 50 | 300 | 否 |
| B_16 | 16 | 50 | 300 | 否 |
| B_64 | 64 | 50 | 300 | 否 |
| B_256 | 256 | 150 | 400 | 否 |
| B_all | 2362 | 300 | 550 | 否 |
| D_4 | 4 | 100 | 350 | 否 |
| D_16 | 16 | 50 | 300 | 否 |
| D_64 | 64 | 50 | 300 | 否 |
| D_256 | 256 | 100 | 350 | 否 |
| D_all | 2362 | 300 | 550 | 否 |

B_64 是过拟合迹象的例子：step 50 的 loss=3.7963、validation R@5=5.33%；step 300 的 loss=0.9345，但 validation R@5 降至 1.97%。最终表使用的是 step 50 的最佳权重，而不是最后一步。

来源：[training_summary.csv](C:/Users/Administrator/Desktop/COMP4471/project/chest-xray-report-retrieval-using-BiomedCLIP/outputs/dual_view_retrieval/runs/abcd_v1/training_summary.csv)、[B_64/history.csv](C:/Users/Administrator/Desktop/COMP4471/project/chest-xray-report-retrieval-using-BiomedCLIP/outputs/dual_view_retrieval/runs/abcd_v1/B_64/history.csv)。

## 7. 第 3 轮：random_search_v1，联合随机抽样

### 改了什么

- 增加 search.py 和 Notebook 第 21a–21c 块；完整 Notebook 变为 32 个代码块。
- 共 12 组候选：原参数为 trial 0，加 11 组联合随机抽样；B/D 共用同一批候选，共 24 个 family/trial 结果。
- seed=2026；lr 在 1e-6～3e-4 对数随机，weight_decay 在 1e-6～1e-2 对数随机，temperature 在 0.02～0.12 均匀随机，batch 从 32/64/128/256 抽取。
- 这轮的具体数值确实由随机函数生成，但不是分别生成参数数组后遍历其全部组合。
- 每组使用全部 2362 个训练 study，独立训练 W；原参数匹配时复用 B_all/D_all。
- 增加 search_results.csv、best_parameters.json、搜索过程图，以及计划/权重哈希校验。只用 validation R@5 选择，不读取 test。

| 方法 | 训练 studies | R@1 ↑ | R@5 ↑ | R@10 ↑ | Median paired rank ↓ | 命中数 @1 / @5 / @10 |
|---|---:|---:|---:|---:|---:|---|
| B_all | 2362 | 2.17% | 7.50% | 11.44% | 128 | 11 / 38 / 58 |
| B_tuned | 2362 | 3.16% | 8.68% | 11.44% | 119 | 16 / 44 / 58 |
| D_all | 2362 | 2.37% | 7.50% | 11.83% | 128 | 12 / 38 / 60 |
| D_tuned | 2362 | 2.37% | 7.69% | 11.05% | 138 | 12 / 39 / 56 |

### 选中的参数

| 方法 | Trial | Learning rate | Weight decay | Temperature | Batch | 最佳 step |
|---|---:|---:|---:|---:|---:|---:|
| B_tuned | 11 | 2.21506986e-4 | 1.79270776e-4 | 0.06327627 | 64 | 350 |
| D_tuned | 11 | 2.21506986e-4 | 1.79270776e-4 | 0.06327627 | 64 | 100 |

两种方法本轮恰好选中同一组参数，但分别训练、分别选 checkpoint，并不意味着它们的 W 相同。实际 best.pt 路径及 SHA256 保存在 best_parameters.json。

### 实际收益

- B：R@1 从 11 到 16 个命中；R@5 从 38 到 44，提升 1.18 个百分点；R@10 仍为 58，median rank 从 128 降到 119。属于小幅改善。
- D：R@1 仍为 12；R@5 从 38 到 39，只提升 0.20 个百分点；R@10 从 60 降到 56，median rank 从 128 变为 138。不能概括为整体变好。
- D_tuned 被选中的直接原因是 R@5 比原参数高 1 个命中；选择规则没有同时优化 R@10 或 median rank。
- 调参后的 validation 是用于选择模型的数据，不是独立最终测试成绩。

来源：[search_plan.json](C:/Users/Administrator/Desktop/COMP4471/project/chest-xray-report-retrieval-using-BiomedCLIP/outputs/dual_view_retrieval/runs/abcd_v1/random_search_v1/search_plan.json)、[search_results.csv](C:/Users/Administrator/Desktop/COMP4471/project/chest-xray-report-retrieval-using-BiomedCLIP/outputs/dual_view_retrieval/runs/abcd_v1/random_search_v1/search_results.csv)、[best_parameters.json](C:/Users/Administrator/Desktop/COMP4471/project/chest-xray-report-retrieval-using-BiomedCLIP/outputs/dual_view_retrieval/runs/abcd_v1/random_search_v1/best_parameters.json)。

## 8. 第 4 轮：random_grid_v2，随机数组 + 嵌套循环（未运行）

### 为什么改

用户希望像示例一样：先随机生成 learning_rates、regularization_strengths 等数组，再用 for lr / for reg / for temperature / for batch 遍历所有组合，并在循环中更新 results 与 best_val。

### 当前代码改动

- 第 02 块：search_name=random_grid_v2，search_mode=cartesian，search_seed=1。
- 第 21a 块：用 np.random.seed 和 np.random.uniform 直接生成三个候选数组，范围和数量在 Notebook 中可编辑。
- 默认 N_LR=4、N_REG=3、N_TEMP=3；lr 范围 1e-5～1e-3，weight_decay 范围 1e-6～1e-2（均为对数随机），temperature 范围 0.02～0.12（均匀随机）。
- batch 暂固定为原 cfg.train_batch_size=64；默认 4×3×3=36 个组合，加原参数参考共 37 组，B/D 共 74 个实验；两个原全量结果匹配时复用，因此通常新增训练为 72 次。
- 第 21b 块显示真正调用训练的嵌套循环；results、best_val、best_params、best_model_paths 都在 Notebook 内更新。
- begin_search / run_search_trial / finish_search 负责计划检查、每组训练、保存进度和最终选择。
- 每项完成保存 search_results.csv、best_so_far.json；所有组合完成后才保存最终 best_parameters.json。
- W 继续 identity 初始化，没有套入示例 FullyConnectedNet 的隐藏层或 weight_scale；第三个搜索维度使用 temperature。
- 新目录保存新实验；旧 random_search_v1 结果保留。改范围、数量或 seed 时使用新的 search_name。

### 结果状态

截至本文最初整理时，random_grid_v2/search_plan.json 与 best_parameters.json 均未生成；后续完成情况见第 11 节。此轮只有代码改动及静态检查，没有可报告的新 Recall 或最佳参数；不能把上一轮 B_tuned/D_tuned 的成绩归给这一轮。扩大组合数量也不保证提升。

实现入口：[Chest_Xray_Retrieval.ipynb](C:/Users/Administrator/Desktop/COMP4471/project/chest-xray-report-retrieval-using-BiomedCLIP/Chest_Xray_Retrieval.ipynb)、[retrieval/search.py](C:/Users/Administrator/Desktop/COMP4471/project/chest-xray-report-retrieval-using-BiomedCLIP/retrieval/search.py)。

## 9. 当前可支持的结论与未完成工作

1. 在当前 validation 上，适配 W 比原始 A/C 有效改善了原配对检索，但绝对分数仍偏低。
2. 固定参数全量训练时，单图 B_all 与双图 D_all 接近；当前证据不足以断言双图稳定优于单图。
3. 第一轮参数搜索对 B 只有小幅收益，对 D 未带来整体改善。
4. 精确 UID 评分会把语义接近的报告计为错误，但已有异常信息遗漏案例，因此不能把低分全部归因于评分严格。
5. 最初整理时新的随机数组笛卡尔积搜索尚未运行；后续真实结果已追加第 11 节。
6. 最终 test、CheXbert 文字标签一致性和 Grad-CAM 尚未完成；固定病例对照已启用。仍需区分“原报告命中”和“病理内容一致”。

## 10. 原始文件与后续记录方式

- 当前完整正式汇总：[val/final_overview.csv](C:/Users/Administrator/Desktop/COMP4471/project/chest-xray-report-retrieval-using-BiomedCLIP/outputs/dual_view_retrieval/runs/abcd_v1/val/final_overview.csv)。
- 命中数与集中度：[val/retrieval_diagnostics.csv](C:/Users/Administrator/Desktop/COMP4471/project/chest-xray-report-retrieval-using-BiomedCLIP/outputs/dual_view_retrieval/runs/abcd_v1/val/retrieval_diagnostics.csv)。
- 实际完成状态：[val/completion_status.json](C:/Users/Administrator/Desktop/COMP4471/project/chest-xray-report-retrieval-using-BiomedCLIP/outputs/dual_view_retrieval/runs/abcd_v1/val/completion_status.json)。
- 最初整理时 B_tuned/D_tuned 来源为 random_search_v1；后续 final_overview.csv 已更新为 random_grid_v2。各轮来源应结合完成状态与相应选择文件确认。
- 旧 Notebook 的完整输出备份位于仓库的 legacy_notebooks 目录，文件名包含 before_BD、before_random_search、before_random_grid 等阶段。

后续每轮建议记录：改动原因、实际参数/seed、输出目录、是否 val/test、Recall@1/5/10、median rank、命中数、相对上轮变化、最佳权重路径，以及哪些项目仍未运行。不要用新一轮成绩覆盖这里的历史记录。

## 11. 后续已完成：random_grid_v2（2026-11-06读取保存记录）

来源：outputs/dual_view_retrieval/runs/abcd_v1/random_grid_v2/best_parameters.json、同目录下 val/final_overview.csv 与 completion_status.json。用户已完成74项记录，均为 validation；本次编辑没有运行这些实验。

| 模型 | R@1 | R@5 | R@10 | Median paired rank |
|---|---:|---:|---:|---:|
| B_tuned v2 | 14/507 = 2.76% | 42/507 = 8.28% | 59/507 = 11.64% | 120 |
| D_tuned v2 | 12/507 = 2.37% | 42/507 = 8.28% | 59/507 = 11.64% | 118 |

- B 选择 trial002：lr=6.824078427098835e-05、wd=3.863879405158734e-06、temperature=0.059676747423066986、batch64、best_step800。
- D 选择 trial001：lr、wd、batch同上，temperature=0.05455607270430478、best_step550。
- 两者相比原固定参数 R@5=38/507 多4例；B 的 R@5 低于更早 v1 的44/507，D 高于更早 v1 的39/507。更多随机组合没有带来统一明显收益。
- 验证集成绩不是最终 test；不能从低 UID Recall 推导相同程度的临床内容错误。

## 12. 新实现：semantic_fusion_v3（代码已准备，结果待用户运行）

本轮按用户要求取消不同样本量训练，全部使用 train studies。历史权重、历史成绩与编辑前 Notebook 完整输出均保留。

| 调整 | 实现与原因 |
|---|---|
| 报告语义 loss | 独立 S-PubMedBert teacher 的报告 cosine 构造 detach 软目标，与原配对 CE 混合；避开 argmax 不可微的问题 |
| 不同文本模型角色 | BiomedCLIP 用于检索，独立医学文本 teacher 用于软目标及选择代理，另一套 RoBERTa BERTScore 和可用的 CheXbert 用于独立评价 |
| 融合对照 | 正位、侧位、等权双图、验证集选出的加权双图；固定权重 embedding/score fusion 数学等价，加入等价性检查而非虚增模型 |
| 诊断 | 统计 train 正侧位 cosine、平均前范数、配对报告 cosine，以及 batch 重复/高相似度比例；不把高相似度当成已证实的假负例 |
| 全量训练 | 默认3个 paired 对照，加2组随机语义参数×3种输入，共9组；同 seed、LR、batch和更新上限 |
| 选择规则 | 新对照统一按 validation Top-1 teacher cosine 选 checkpoint；语义组用同一组验证集选出的 lambda/tau_s，历史模型仍标记旧R@5规则 |
| 评估 | 保留UID Recall，新增exact-text R@K、报告cosine、Top5 mean/oracle、独立BERTScore与原CheXbert接口；oracle只是事后候选分析 |
| 保存 | 新实验独立目录；每组保存真实best.pt、history、summary，最终best_parameters.json保存参数与路径/hash |

主入口现为28个双语代码块。新版本只做静态语法/结构检查，未执行实际模型、训练或评估；第06块的人工梯度/等价性检查也由用户运行。CheXbert若缺本地官方资源会标记待完成。不能把新指标可能更高写成模型已改善。

兼容性修正：旧学生特征协议中的 transform repr 含 Python 内存地址，重启 kernel 后会变化。提取新 split 时改为比较去掉地址的稳定表示，同时保留旧协议及其 hash，因此不要求重新生成已有 train/val 缓存或旧权重。

## 13. CheXbert资源补齐与独立评估入口（2026-11-06）

- 原来已写评估接口，但本地源码和checkpoint缺失，所以此前一直是pending；本次将资源准备和独立运行入口补齐。
- 固定官方源码commit：6d22a96d73f18d0a7cf5b0dbebdac50cf8e4c1aa。
- 原官方README的Box链接返回失效页面，权重改用StanfordAIMI/RRG_scorers的6646433b3ad83a10f6e141db76d0ece44312b236版本。
- 本地models/chexbert.pth大小1314414442字节，SHA256=6550703c92d640e1e04d8105a7a185d76ece0f25fcbf033d292785bf22c0fde1，已下载并校验。
- 新增第29块与命令 python -m retrieval.clinical --run-name semantic_fusion_v3 --split val；只读已经保存的原报告和Top-1报告，不重跑训练、检索、BERTScore或改变模型选择。
- 报告五病理micro/macro F1、reference/both-known coverage、检索标签未知率，以及双方明确标签的极性一致率/矛盾率；保存逐报告标签、逐病例对照、模型协议和缓存。
- 完成评价后才更新最终成果表及完成状态；修改前Notebook已有输出已备份且保留。
- 本次只下载资源与准备代码，没有运行CheXbert推理，因此目前没有新临床F1分数；也没有重训任何模型。

CheXbert补评估兼容性修复：在已有Kernel中，新clinical.py可能调用缓存中的旧plot_report_metrics，触发不支持show参数的TypeError。第29块现在先重载vis_utils再重载clinical；评估函数也检测并刷新旧绘图接口。报错发生在绘图阶段，指标CSV已经保存；重新运行复用已缓存的CheXbert标签，无需重训。
