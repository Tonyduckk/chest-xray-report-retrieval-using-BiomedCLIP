# 项目交接

更新：2026-11-06。当前操作以 README.md 与 Chest_Xray_Retrieval.ipynb 为准。

## 持续要求

- 用户自行执行安装、模型推理、训练和评估。编辑时只做静态检查，不运行项目。
- Notebook 每个代码块前有中英文说明；模块保持英文 Args/Returns 文档。
- 最新要求取消不同样本量训练，只使用全部 train studies；val/test 不加入训练。
- Windows / Conda COMP4471project / Python 3.11 / RTX 4060。

## 当前实现

- 唯一 Notebook 29 个代码块（前28主流程＋第29块仅CheXbert）；旧版含输出已备份 legacy_notebooks/Chest_Xray_Retrieval_before_semantic_fusion_*.ipynb.bak。
- 新 run_name=semantic_fusion_v3；历史 abcd_v1 的全量 B/D 与调参权重只读加载，新评价写新目录。
- 学生仍为冻结 BiomedCLIP + identity 512×512 无 bias W。
- 独立 teacher=S-PubMedBert-MS-MARCO，masked mean pooling，350 tokens，单位化768维；只将 train teacher 特征传给 soft-target loss。
- loss=(1-lambda)*paired CE+lambda*soft CE，目标 q=softmax(teacher report cosine/tau_s).detach()。
- B=正位、D=等权双图、W=验证集选定 alpha 的加权双图；每种都有 paired 和 semantic 版本。
- 默认随机生成两项 lambda、一项 tau_s，共九组全量训练；学习率等固定以隔离变量。选一组 B/D/W 平均验证指标最好的共同语义参数，保持融合对照同参数。
- 当前全部新模型默认按 validation report_cosine_top1 选 checkpoint，旧模型按 R@5；历史对照不是纯 loss 消融。
- 固定加权 embedding fusion 与 score fusion 对当前单位向量排名等价，已实现验证，不计作独立改进。低视角 cosine 不自动意味着无用。
- 新指标：exact-text R@K、teacher Top1/Top5 mean/oracle cosine、随机期望与增益、BiomedCLIP report cosine诊断。
- 独立 BERTScore（RoBERTa-base、10层、raw/no-IDF/no-rescale）已接入，依赖 bert-score==0.3.13。缓存按模型协议和文本对隔离，score 调用明确传小 batch。
- CheXbert 官方源码及 Stanford AIMI 1.31GB 权重已下载并核对 SHA256；未执行模型评价。新增第29块及 python -m retrieval.clinical --run-name semantic_fusion_v3 --split val，从保存报告对补评估，不重跑训练。
- clinical.py 缓存唯一文本标签，保留五病理F1，新增明确阳性/阴性矛盾率与覆盖率，更新最终表和状态；没有把 CheXbert 放入 loss 或 checkpoint 选择。
- chexbert_assets.py 提供固定版本下载及校验；原Box地址失效，使用StanfordAIMI/RRG_scorers 固定commit，checkpoint SHA256=6550703c92d640e1e04d8105a7a185d76ece0f25fcbf033d292785bf22c0fde1。
- 额外修复旧预处理 repr 含内存地址导致 Restart Kernel 后提取 test 误判环境变化的问题：比较稳定表示，但保留旧协议原文及身份。
- 缓存、计划、选中权重、最终 test 均有 UID/配置/hash 校验；旧普通 paired/mean checkpoint 的 training_spec/feature_signature 保持兼容。
- 保留旧 search.py/experiments.py 的历史兼容能力，当前 Notebook 不调用样本量或74组旧搜索流程。

## 最新已保存结果

- 历史 random_grid_v2 已完成74项。B_tuned R@1/5/10=14/42/59除以507，median=120；D_tuned=12/42/59除以507，median=118。
- 更早 random_search_v1：B R@5=44/507，D=39/507。不要混淆两个版本。
- 当前语义/融合实现只做静态验证，没有新实验成绩。用户运行 Notebook 第06块才会执行人工张量的梯度/等价性检查。
- 最终 test 尚未运行；teacher cosine、BERTScore 不能直接解释为医学正确率。

## 关键模块

- semantic.py：独立 teacher 提取/缓存、报告指标、train 潜在假负例审计。
- models/biomedclip.py、solver.py、protocol.py：可微混合 loss、统一选择规则及可恢复身份检查。
- study.py：全量实验、历史只读加载、融合/共同语义参数选择、最终协议。
- report_scoring.py：独立 BERTScore 与文本对缓存。
- checks.py：用户运行的合成数据检查，不读取实际数据或模型。
- features.py、inference.py、vis_utils.py：侧位/固定权重融合、真实推理路径、图表与热图。

下次修改前核对用户是否又运行了 Notebook；不要将运行后的输出覆盖成旧成绩。EXPERIMENT_RESULTS.md 保存历史及新方案状态。

本次CheXbert接入仍只做静态检查，资源下载不是模型推理；历史29块前的Notebook输出完整保留。不要声称CheXbert分数已经生成。
