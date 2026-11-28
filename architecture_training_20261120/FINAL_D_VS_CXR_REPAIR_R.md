# 最终 BiomedCLIP D 与 CXR-RePaiR-R 的比较

两者都把胸片和已有报告编码成向量，再按相似度检索报告。这个思路在 Endo 等人的 CXR-RePaiR-R 中已有先例。本项目在这个框架下研究的是：**冻结 BiomedCLIP 后，等权融合正位和侧位胸片，并用医学相容性训练一个线性层，能否检索到医学含义更接近的其他报告？** 两套方法的结果来自不同测试数据、候选库和评分口径，下面分别呈现。 [Endo 等，2021，§3.1](https://proceedings.mlr.press/v158/endo21a/endo21a.pdf#page=3)

## 最终 D 做了什么

```mermaid
flowchart TD
    F["同次检查的正位胸片"] --> V["冻结 BiomedCLIP ViT-B/16<br/>共用权重，逐图编码"]
    L["同次检查的侧位胸片"] --> V
    V --> M["两个 512 维单位向量<br/>50/50 平均后归一化"]
    M --> W["无偏置 512 × 512 线性层 W<br/>唯一更新的层"]
    W --> Q["归一化后的图像查询向量"]
    G["候选报告<br/>Impression ＋ Findings"] --> T["冻结 BiomedCLIP 文本编码器<br/>PubMedBERT"]
    T --> H["预先计算的报告单位向量"]
    Q --> S["余弦相似度排序"]
    H --> S
    S --> O["返回排名靠前的已有报告"]
```

两张胸片各由同一个图像编码器得到 512 维向量。等权融合后，只有 **W 的 262,144 个权重**参与训练。W 调整融合向量的方向，使它更靠近医学内容相容的候选报告。正式选中的 checkpoint 是第 950 步的线性版 D。门控和残差属于对照实验。 [BiomedCLIP 论文](https://arxiv.org/abs/2303.00915) · [最终 D 的训练记录](Linear.md)

训练使用 IU X-Ray 的 2,362 个 TRAIN 检查。先用已有的报告教师向量估计文本语义相似度，再根据 13 类 CheXbert 自动标签修正目标分布。同一发现的明确极性一致会增加候选的目标权重，明确反向会降低权重。比如，两份报告都明确写「无胸腔积液」会得到一致性奖励，一份写「有」另一份写「无」则被扣分。未提及或不确定的状态不给一致性奖励或矛盾扣分。训练时对候选按规范化文本去重，并对每个查询排除同组和同文报告。交叉熵让模型对候选的预测分布接近这个软目标，梯度只更新 W。实际查询只需两张胸片和缓存好的候选报告向量。 [训练 Notebook](../Chest_Xray_Retrieval_Clinical_Training.ipynb)

## CXR-RePaiR-R 做了什么

```mermaid
flowchart TD
    X["一张查询胸片"] --> I["经过胸片配对训练的 CLIP 图像编码器"]
    G["MIMIC-CXR 候选文本<br/>主设定以完整 Impression 为单位"] --> T["CLIP 文本编码器"]
    I --> S["归一化向量点积<br/>按相似度选最高分"]
    T --> S
    S --> O["返回一份已有候选文本"]
```

Endo 等人的整份检索版本记作 **R**。它从报告级图库中取一个候选，论文主设定以完整的 **Impression（印象）段落**为单位。以自然图文预训练开始的版本，随后在 MIMIC-CXR 图像和报告配对上做对比训练，促使原配对的图文向量彼此靠近。作者发布的自然图文预训练推理配置使用 CLIP ViT-B/32，缓存候选文本向量，对每张输入图做归一化点积。该流程在 CLIP 向量空间直接排序。 [论文 §3.1、§4、§6.1–6.2](https://proceedings.mlr.press/v158/endo21a/endo21a.pdf) · [作者推理代码](https://github.com/rajpurkarlab/CXR-RePaiR/blob/main/run_test.py) · [作者文本编码代码](https://github.com/rajpurkarlab/CXR-RePaiR/blob/main/gen_corpus_embeddings.py)

论文还研究了逐句检索、拼接多个句子，以及根据首句的 No Finding 决定返回句数的 **CXR-RePaiR-Select**。那是不同的输出策略。论文也用 CheXbert 评价返回的报告，和本项目在训练 W 时使用 CheXbert 标签构造软目标是不同的环节。 [论文 §3.2、§3.5](https://proceedings.mlr.press/v158/endo21a/endo21a.pdf)

| 环节 | 最终 BiomedCLIP D | CXR-RePaiR-R |
| --- | --- | --- |
| 查询图像 | 同次检查的正位与侧位，向量等权融合 | 公开推理流程按输入图像独立打分 |
| 编码和打分 | 冻结 BiomedCLIP，图像侧加 W，再算余弦相似度 | 在 MIMIC-CXR 上做过配对训练的 CLIP，直接算向量相似度 |
| 学习什么 | 让相容的其他报告获得较高权重，明确矛盾获得较低权重 | 让训练集中原图文配对比不匹配的配对更接近 |
| 候选与输出 | 已有报告的 Impression 和 Findings，按报告为单位返回 | 主设定为已有报告的完整 Impression，取最高分的一条 |

## 表现对照

### 最终 D 在留出的 IU X-Ray TEST 上

主评价使用同一批 507 个检查。每个查询从 TEST 报告库排除同组和同文候选，衡量它能否找到**另一份**医学含义接近的报告。医学一致性分数等于阳性和明确阴性保留率的平均，减去两个方向明确翻转率的平均。余弦排序完成后才用 CheXbert、RadGraph 和 BERTScore 评价首位报告。

| 同协议指标 | 冻结双图 BiomedCLIP | 最终 D |
| --- | ---: | ---: |
| 13 类医学一致性 ↑ | 0.2470 | **0.4532** |
| 阳性保留率 ↑ | 10.08% | **32.26%** |
| 明确阴性保留率 ↑ | 64.90% | **78.70%** |
| 阳性 → 明确阴性 ↓ | 24.60% | **16.94%** |
| 明确阴性 → 阳性 ↓ | **0.99%** | 3.38% |
| RadGraph ER F1 ↑ | 0.2445 | **0.3101** |
| BERTScore F1 ↑ | 0.8879 | **0.9016** |
| 最常返回的一份报告占首位的比例 | 21.70% | 39.25% |

相对同输入、同候选库的冻结双图基线，医学分数提高 **0.2062**，配对 95% 置信区间为 **[0.1513, 0.2599]**。模型保留了更多发现和明确否定，但阴性被翻成阳性的比例也上升，第一名更集中。最终 D 的整库 UID Recall@1／5／10 为 **0.79%／3.35%／5.72%**，衡量原配对报告能否被找回。 [完整 TEST 结果与区间](FINAL_REPORT_RESULTS.md) · [已锁定的评价协议](../outputs/dual_view_retrieval/runs/arch_7d140f9ace32/refine_1cb1e9a1bd54/final/protocol.json)

### CXR-RePaiR-R 在原论文中的结果

下表只取原论文表 3 中标为 **R** 的报告级结果。论文整体使用 MIMIC-CXR 建库和训练，在 MIMIC-CXR 与 CheXpert 上评价。表 3 的标题和表内行没有单独标明评估 split。 [原论文表 3](https://proceedings.mlr.press/v158/endo21a/endo21a.pdf#page=6)

| 表 3 的训练版本（图库均为 R） | CheXbert macro F1 ↑ | semb ↑ |
| --- | ---: | ---: |
| CXR-RePaiR-Imp，仅用 Impression 配对训练 | 0.200 | 0.236 |
| CXR-RePaiR-Full，用完整报告配对训练 | 0.168 | 0.222 |
| **CXR-RePaiR-Pretrain，先自然图文预训练，再用 Impression 配对训练** | **0.294** | **0.268** |

在表 3 的报告级设置中，Pretrain 版本在两项指标上最高。论文常被引用的 **0.352** 是 CheXpert 上 **CXR-RePaiR-Select** 的 macro F1，属于句子选择策略。这里的 **macro F1** 对 14 类 CheXbert 标签的 F1 求平均。**semb** 用 CheXbert 的最后层报告表示计算余弦相似度。 [论文 §3.5、表 1 和表 3](https://proceedings.mlr.press/v158/endo21a/endo21a.pdf)

### 这两组数字能说明什么

最终 D 的 **0.4532** 和论文里的 **0.294** 对应不同指标。前者按阳性、明确阴性保留与两种极性翻转计算，后者是跨标签的 macro F1。类似地，D 的 BERTScore F1 和论文的 semb 使用不同的文本模型和相似度计算。查询数据、候选库和报告字段也不同，因此这两组分数无法判定谁的检索效果更好。

目前可以陈述的实测结论是：**在同一 IU X-Ray 测试设置下，医学目标训练的单层 W 改善了冻结双图 BiomedCLIP 的报告一致性。** CXR-RePaiR-R 是最接近的公开检索方法之一。要比较两者的效果，需要在统一的查询集、候选库、报告字段和评价器上为两套方法生成排名。这里的自动标签和文本分数评价的是检索结果与参考报告的对应程度。 [本地对照与局限](FINAL_REPORT_RESULTS.md)

## 可放入 final report 的英文表述

> CXR-RePaiR-R uses CLIP to retrieve an existing radiology report by image–text embedding similarity (Endo et al., 2021). Our project uses the same retrieval formulation to study a lightweight adaptation of BiomedCLIP (Zhang et al., 2023). We fuse frontal and lateral embeddings with equal weights and train a single visual projection using targets that reward agreement on clinical findings and penalize explicit polarity reversals. On our held-out IU X-Ray split, the adapted model achieves a clinical agreement score of 0.4532, compared with 0.2470 for frozen dual-view BiomedCLIP. CXR-RePaiR-R is a related method evaluated under a different protocol.

[Endo 等，2021，PMLR 论文与 BibTeX](https://proceedings.mlr.press/v158/endo21a.html) · [Zhang 等，BiomedCLIP](https://arxiv.org/abs/2303.00915)
