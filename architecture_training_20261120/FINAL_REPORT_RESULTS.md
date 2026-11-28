# 胸片报告检索 · 最终对照结果

[可运行的训练副本](../Chest_Xray_Retrieval_Clinical_Training.ipynb) · [锁定协议](../outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/final/protocol.json) · [最终权重](../outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/final/final_model.pt)

## 结构试验与选型

所有结构保留同一冻结 BiomedCLIP 图像和报告编码器。共比较 116 组搜索配置，各组最佳超参数有独立种子复核。测试前先要求医学均值和 RadGraph ER 达到上一轮临床 D，并控制首位报告集中度。由旧 D 初始化、选中第 0 步的分支视为原模型。

| 结构 | β=0 搜索权重 | β=0 复核均值 | RadGraph ER | 首位报告占比 |
| --- | --- | --- | --- | --- |
| [Linear](Linear.md) | 0.5084 | 0.4917 | 0.3131 | 22.09% |
| [AnchoredResidual](AnchoredResidual.md) | 0.5084 | 复现原 D（第 0 步） | 0.3131 | 22.09% |
| [AnchoredMildBalance](AnchoredMildBalance.md) | 0.5084 | 复现原 D（第 0 步） | 0.3131 | 22.09% |
| [AnchoredSharper](AnchoredSharper.md) | 0.5084 | 复现原 D（第 0 步） | 0.3131 | 22.09% |
| [RankResidual](RankResidual.md) | 0.5084 | 复现原 D（第 0 步） | 0.3131 | 22.09% |
| [Residual](Residual.md) | 0.5041 | 0.4936 | 0.3169 | 44.18% |
| [ViewResidual](ViewResidual.md) | 0.4911 | 0.4912 | 0.3068 | 39.05% |
| [BalancedLinear](BalancedLinear.md) | 0.4916 | 0.4886 | 0.2820 | 27.02% |
| [Gate](Gate.md) | 0.4960 | 0.4847 | 0.2915 | 20.12% |
| [CenteredLinear](CenteredLinear.md) | 0.4893 | 0.4847 | 0.3087 | 49.51% |
| [CenteredResidual](CenteredResidual.md) | 0.4940 | 0.4799 | 0.3065 | 39.64% |
| [BalancedResidual](BalancedResidual.md) | 0.4778 | 0.4759 | 0.2700 | 13.61% |
| [CenteredBalancedResidual](CenteredBalancedResidual.md) | 0.4831 | 0.4624 | 0.2734 | 20.71% |

最终线性 D 与上一轮临床 D 在结构和训练目标上相同。结构试验支持保留这条较简单的路径。新增的是有对照的结构实验及独立 TEST 证据。

## 保留测试集结果

对同一 507 个 IU TEST 检查及同一候选库，主要口径排除同数据组和同文报告。医学分数以 248 个阳性事件和 1718 个明确阴性事件为基础，取两种保留率的平均减去两种明确翻转率的平均。

| 设置 | 医学分数 ↑ | 阳性保留 ↑ | 明确阴性保留 ↑ | 阳性 → 明确阴性 ↓ | 明确阴性 → 阳性 ↓ | 共享阳性 P@5 ↑ | 明确正常 P@5 ↑ | RadGraph ER F1 ↑ | BERTScore F1 ↑ | 最常返回的首位报告占比 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 冻结 BiomedCLIP 正位 | 0.2708 | 14.11% | 70.55% | 27.82% | 2.68% | 15.61% | 74.97% | 0.2756 | 0.8948 | 22.88% |
| 冻结 BiomedCLIP 双图 | 0.2470 | 10.08% | 64.90% | 24.60% | 0.99% | 9.39% | 22.77% | 0.2445 | 0.8879 | 21.70% |
| 上一轮临床 B | 0.4058 | 28.63% | 75.84% | 20.16% | 3.14% | 25.85% | 42.87% | 0.3073 | 0.9031 | 55.62% |
| 原 V3 语义 D | 0.2978 | 27.82% | 48.60% | 12.90% | 3.96% | 33.54% | 50.77% | 0.2191 | 0.8851 | 5.52% |
| 最终结构 | 0.4532 | 32.26% | 78.70% | 16.94% | 3.38% | 32.80% | 34.87% | 0.3101 | 0.9016 | 39.25% |

| 对照 | 最终医学分数 − 对照 | 配对 95% CI |
| --- | --- | --- |
| 冻结 BiomedCLIP 正位 | +0.1824 | [+0.1279, +0.2379] |
| 冻结 BiomedCLIP 双图 | +0.2062 | [+0.1513, +0.2599] |
| 上一轮临床 B | +0.0474 | [+0.0075, +0.0878] |
| 原 V3 语义 D | +0.1554 | [+0.1074, +0.2015] |

两组冻结 BiomedCLIP 对照的医学分数差值为正，配对区间均高于 0。 置信区间按同一查询的数据组配对重采样，不反映固定图库以外的变异。

| 设置 | 整库 UID R@1 | 整库 UID R@5 | 整库 UID R@10 | 原报告中位排名 |
| --- | --- | --- | --- | --- |
| 冻结 BiomedCLIP 正位 | 1.58% | 4.14% | 6.31% | 200 |
| 冻结 BiomedCLIP 双图 | 0.79% | 1.97% | 3.55% | 212 |
| 上一轮临床 B | 0.39% | 3.35% | 4.73% | 198 |
| 原 V3 语义 D | 1.58% | 6.51% | 10.65% | 151 |
| 最终结构 | 0.79% | 3.35% | 5.72% | 179 |

[完整 TEST 指标 CSV](../outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/final/comparison.csv) · [配对差值 CSV](../outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/final/paired_differences.csv) · [TEST 对照图](../outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/final/test_comparison.png)

## 与公开工作的比较边界

CXR-RePaiR-R 已展示了用独立的图像和文本编码器为胸片检索已有报告，并按向量相似度排名。Endo 等人也评价了检索报告的临床内容。本项目沿用这一检索范式，具体研究在冻结 BiomedCLIP 上，双图融合和用医学相容性训练的线性适配层如何影响 IU X-Ray 上的检索结果。 [CXR-RePaiR，§3.1、§3.5](https://proceedings.mlr.press/v158/endo21a/endo21a.pdf) · [BiomedCLIP](https://arxiv.org/abs/2303.00915)

结果表中的基线是同一 IU TEST 上运行的冻结 BiomedCLIP，以及本项目的早期模型。Endo 等人使用各自的模型与语料。CLFIR 的 IU 数值是 UID Recall，RadIR 的检索评估在 MIMIC-IR。论文结果用于介绍相关工作，表中的提升量由同协议的本地对照计算。 [CLFIR](https://www.mdpi.com/2076-3417/16/1/470) · [RadIR](https://papers.miccai.org/miccai-2025/paper/1160_paper.pdf)

## Related work and project scope

Endo et al. (2021) used CLIP to rank existing radiology reports given a chest radiograph. We use the same retrieval formulation to study a lightweight adaptation of frozen BiomedCLIP (Zhang et al., 2023). We average frontal and lateral image embeddings and train a single linear projection with report similarity targets that reward agreement on explicitly stated findings and penalize polarity reversals. We evaluate the resulting rankings on held-out IU X-Ray studies, using a shared candidate pool and excluding reports from the same study group or with identical normalized text in the primary analysis. [Endo et al.](https://proceedings.mlr.press/v158/endo21a.html) · [Zhang et al.](https://arxiv.org/abs/2303.00915)

## Results paragraph for the final report

The selected model retained equal frontal–lateral fusion and a single bias-free 512 × 512 visual projection trained with clinical soft targets. The additional gate, nonlinear adapters and score corrections did not satisfy the combined validation criteria. We evaluated the locked models on 507 held-out IU chest radiograph studies with a shared report gallery, excluding reports with identical normalized text or the same data group from the primary evaluation. The final model scored 0.4532 on the 13-finding agreement measure, compared with 0.2708 for frozen frontal BiomedCLIP and 0.2470 for the frozen two-view model. The paired score difference from the matched two-view control was +0.2062 (95% CI +0.1513 to +0.2599). RadGraph ER F1 was 0.3101 compared with 0.2756 and 0.2445, respectively. The most frequent retrieved report accounted for 39.25% of top-ranked results. Exact study recall is reported separately.

The agreement measure is based on automatic report labels that also informed training. RadGraph and BERTScore provide complementary text comparisons, without expert assessment of the radiographs. Potential patient overlap was assessed using study-identity proxies and duplicate-image groups, so patient-level independence could not be independently verified. The test interval covers paired differences across the held-out query groups for this fixed gallery.
