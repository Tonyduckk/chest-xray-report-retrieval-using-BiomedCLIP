# 分别编码 Findings 与 Impression，再与全文融合

实验名为 `sections`。所用基础模型为 BiomedCLIP ViT-B/16 + PubMedBERT，图像输入为成对正位及侧位胸片。

## 架构与训练

同时保留全文向量，另用同一文本编码器独立编码 Findings 和 Impression，再按权重融合。某栏缺失时该栏回退到全文。

训练包含 2,362 个检查。最终训练步数为 950，批大小为 64。基础线性头使用 AdamW，默认学习率为 0.000150562532，默认权重衰减为 5.12306503e-05。下表的设置可覆盖这些默认值。

训练以全文语义与 13 类报告判断的一致性构建软目标。不同方法如何修改该目标、特征或排序记录如下。

| TRAIN 选中参数 | 值 |
| --- | --- |
| family | sections |
| id | sections_1 |
| section | 0.5 |
| impression_share | 0.5 |

## 三折 TRAIN 内比较

| 配置 | 超参数 | 步数 | 临床分 | 阳性保留 | 教师余弦 | 最常见首位占比 |
| --- | --- | --- | --- | --- | --- | --- |
| sections_1 | section=0.5, impression_share=0.5 | 250 | 0.4135 | 27.5% | 0.9535 | 37.4% |
| sections_1 | section=0.5, impression_share=0.5 | 550 | 0.4311 | 30.9% | 0.9518 | 29.8% |
| sections_1 | section=0.5, impression_share=0.5 | 950 | 0.4355 | 30.5% | 0.9521 | 34.4% |
| sections_2 | section=0.75, impression_share=0.65 | 250 | 0.3659 | 28.3% | 0.9500 | 34.8% |
| sections_2 | section=0.75, impression_share=0.65 | 550 | 0.4082 | 31.1% | 0.9491 | 39.0% |
| sections_2 | section=0.75, impression_share=0.65 | 950 | 0.4292 | 30.5% | 0.9495 | 48.6% |

## 507 个 VAL 检查

| 种子 | 临床分 | 阳性保留 | 明确阴性保留 | RadGraph ER F1 | BERTScore F1 | 最常见首位占比 | 整库 UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.4425 | 31.7% | 79.1% | 0.3059 | 0.9025 | 40.2% | 4.1% |
| 43 | 0.4206 | 27.8% | 80.8% | 0.3044 | 0.9029 | 36.3% | 3.9% |
| 44 | 0.4238 | 28.3% | 79.0% | 0.3012 | 0.9020 | 44.8% | 3.6% |
| 45 | 0.4358 | 30.9% | 79.4% | 0.3055 | 0.9024 | 48.3% | 3.7% |

四种子临床分均值为 **0.4307 ± 0.0102**，± 为样本标准差。

[全部四份权重和训练集统计量](../../../outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/sections) · [逐病例首位报告和分数](../../../outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/sections__42_report_scores.csv)

## 用主 Notebook 原权重直接比较

| 临床分 | 阳性保留 | 明确阴性保留 | RadGraph ER F1 | BERTScore F1 | 最常见首位占比 |
| --- | --- | --- | --- | --- | --- |
| 0.5269 | 34.8% | 82.2% | 0.2458 | 0.8889 | 25.2% |

相对当前 D 的临床差值为 +0.0186，配对 95% 区间为 [-0.0079, +0.0464]。此处只做探索性比较。
