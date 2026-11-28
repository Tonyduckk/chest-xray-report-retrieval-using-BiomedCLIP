# 调整临床目标温度及正负翻转惩罚

实验名为 `polarity_cost`。所用基础模型为 BiomedCLIP ViT-B/16 + PubMedBERT，图像输入为成对正位及侧位胸片。

## 架构与训练

调整临床目标温度和明确正负翻转的代价。训练和排序仍只使用单个线性 W，输出仍是已有报告。

训练包含 2,362 个检查。最终训练步数为 950，批大小为 64。基础线性头使用 AdamW，默认学习率为 0.000150562532，默认权重衰减为 5.12306503e-05。下表的设置可覆盖这些默认值。

训练以全文语义与 13 类报告判断的一致性构建软目标。不同方法如何修改该目标、特征或排序记录如下。

| TRAIN 选中参数 | 值 |
| --- | --- |
| family | polarity_cost |
| id | polarity_cost_1 |
| clinical_temp | 0.17 |
| flip_cost | 1.4 |

## 三折 TRAIN 内比较

| 配置 | 超参数 | 步数 | 临床分 | 阳性保留 | 教师余弦 | 最常见首位占比 |
| --- | --- | --- | --- | --- | --- | --- |
| polarity_cost_1 | clinical_temp=0.17, flip_cost=1.4 | 250 | 0.4273 | 30.7% | 0.9522 | 25.2% |
| polarity_cost_1 | clinical_temp=0.17, flip_cost=1.4 | 550 | 0.4496 | 33.2% | 0.9522 | 27.4% |
| polarity_cost_1 | clinical_temp=0.17, flip_cost=1.4 | 950 | 0.4513 | 32.8% | 0.9529 | 33.2% |
| polarity_cost_2 | clinical_temp=0.32, flip_cost=2.1 | 250 | 0.3906 | 23.7% | 0.9538 | 25.7% |
| polarity_cost_2 | clinical_temp=0.32, flip_cost=2.1 | 550 | 0.4217 | 26.5% | 0.9542 | 30.6% |
| polarity_cost_2 | clinical_temp=0.32, flip_cost=2.1 | 950 | 0.4290 | 26.1% | 0.9545 | 37.6% |

## 507 个 VAL 检查

| 种子 | 临床分 | 阳性保留 | 明确阴性保留 | RadGraph ER F1 | BERTScore F1 | 最常见首位占比 | 整库 UID R@5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 0.5028 | 35.2% | 84.0% | 0.3022 | 0.9034 | 49.7% | 3.9% |
| 43 | 0.4877 | 32.2% | 83.6% | 0.3027 | 0.9022 | 28.4% | 4.5% |
| 44 | 0.5126 | 37.0% | 83.0% | 0.2960 | 0.9017 | 38.1% | 4.1% |
| 45 | 0.5099 | 35.7% | 83.8% | 0.3000 | 0.9027 | 50.1% | 3.9% |

四种子临床分均值为 **0.5032 ± 0.0112**，± 为样本标准差。

[全部四份权重和训练集统计量](../../../outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/models/polarity_cost) · [逐病例首位报告和分数](../../../outputs/dual_view_retrieval/runs/biomedclip_followup_20261122/validation/bertscore/polarity_cost__42_report_scores.csv)
