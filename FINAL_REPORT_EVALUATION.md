# Final report：评价结果与可报告结论

日期：2026-11-10。当前模型为14 · V3 D_semantic，第200步权重。本说明只读取已经完成的唯一一次固定VAL评价，没有新增训练、模型修改或重复评价。

## 能否用于final report

**可以，适合作为课程项目中的探索性检索原型。** 方法清晰，模型改动小，有相同条件下的四方法对照，也有可以讨论的改进与局限。课程报告可以围绕“简单语义适配是否改善医学报告检索，以及不同评价指标是否给出一致结论”展开。

当前证据支持的结论是：D_semantic在数值上改善了相对冻结双图模型的自动发现相关性，但没有全面超过冻结正位基线，仍存在大量医学信息未保留和自动标签矛盾。这里的改善不是统计显著性结论；本次没有置信区间或显著性检验。**不能写成模型已具备临床可用性、已获得医生认可，或达到了医学检索的通用优秀水平。**

## 固定评价协议

- 使用507个VAL图像查询和相同的507份VAL候选报告；候选包含每个查询的原配对报告。所有方法使用同一候选库与固定随机排序规则。
- 对照方法：Random、Frozen_frontal（冻结正位BiomedCLIP）、Frozen_dual（冻结双图等权均值）和D_semantic（相同双图结构加训练的W）。无新增backbone。
- 训练用全部2,362个TRAIN study；checkpoint历史上根据VAL的teacher cosine选中第200步。因此以下为**模型选择后在同一验证集上的补充分析**，不是独立测试集的最终泛化结论。TEST未打开。
- 数据分组采用study UID代理，未独立核实patient identity，不能声称已经验证患者级无重叠。
- 原报告保留findings和impression全部内容，包括已有非胸部信息；所有自动指标只在检索排名确定后使用参考报告。

### 主要语义和医学内容结果

P@5用百分比表示；BERTScore与RadGraph为原始0–1分数，均不是医学准确率。

| 方法 | Finding P@5 ↑ | BERTScore F1 ↑ | RadGraph ER F1 ↑ | RadGraph complete F1 ↑ |
|---|---:|---:|---:|---:|
| Random | 8.73% | 0.8893 | 0.2400 | 0.1764 |
| Frozen_frontal | 14.05% | **0.9011** | **0.2912** | **0.2060** |
| Frozen_dual | 17.59% | 0.8903 | 0.2585 | 0.1581 |
| D_semantic | **33.42%** | 0.8926 | 0.2599 | 0.1973 |

D_semantic的finding_P@1/5/10为40.51% / 33.42% / 31.39%。主要finding指标仅使用158个原报告至少一个明确阳性的query，即507个query的31.16%。另有196个明确正常query（38.66%），其定义为No Finding=1且13个发现头没有阳性；正常组单独计算，未混入finding P@K。

### 正常病例与标签转换

下表保留率和阳性→阴性以230个参考阳性“query×发现类别”事件为分母；阴性→阳性以1,746个参考明确阴性事件为分母。它们不是每份报告的正确率。

| 方法 | 显式正常 P@5 ↑ | 阳性保留率 ↑ | 阳性→明确阴性 ↓ | 明确阴性→阳性 ↓ |
|---|---:|---:|---:|---:|
| Random | 37.24% | 7.39% | 24.78% | 3.15% |
| Frozen_frontal | **68.16%** | 10.00% | 27.83% | 1.26% |
| Frozen_dual | 11.63% | 14.35% | 26.52% | **1.20%** |
| D_semantic | 42.96% | **34.78%** | **10.87%** | 4.87% |

D_semantic的230个参考阳性事件中，**80个被保留、25个被明确编码为阴性、125个变成blank或uncertain**。后125个不能直接当作明确阴性，但也不能算作已保留的阳性发现。虽然相比冻结双图的33个阳性保留、61个阳性→阴性更好，当前Top-1仍未明确保留大部分参考阳性事件。

另一方面，D_semantic产生了**85/1,746=4.87%的明确阴性→阳性转换**，高于Frozen_dual的21/1,746=1.20%、Frozen_frontal的22/1,746=1.26%，也高于Random的55/1,746=3.15%。这表明保留更多阳性内容的同时，也检索到了更多与原报告明确阴性标签不一致的阳性内容。这里是自动标签转换，不是医生确认的误诊。

### 次要的原报告UID匹配

| 方法 | UID R@1 ↑ | UID R@5 ↑ | UID R@10 ↑ | Median paired rank ↓ |
|---|---:|---:|---:|---:|
| Random | 0.20% | 1.18% | 1.97% | 256 |
| Frozen_frontal | 0.59% | 3.94% | 5.13% | 197 |
| Frozen_dual | 0.39% | 1.58% | 3.75% | 204 |
| D_semantic | **2.56%** | **7.50%** | **11.24%** | **130** |

这些指标仅问是否找回原配对报告；其他临床相关的历史报告不会因此得到信用。它们与“给医生找到相关参考报告”不是完全相同的目标。

## 可以如何解释这些结果

1. **适配相对冻结双图确实有数值改善。** Finding P@5从17.59%提升至33.42%，增加15.82个百分点；阳性保留率从14.35%升至34.78%，阳性→阴性从26.52%降至10.87%。支持“W适配改变并改善了部分已测检索行为”。
2. **不能说整体语义和医学内容全面提升。** D的BERTScore只比冻结双图高约0.0022，比Random高约0.0033，却低于冻结正位；RadGraph ER与冻结双图几乎持平，complete有所提高，但二者都低于冻结正位。冻结正位还在明确正常组更强。因此“用了双图和语义loss，所以所有语义指标必然更好”不符合结果。
3. **结果提示存在评价目标与输出分布的权衡。** 较好的共享阳性P@K、较高的阳性保留和较多阴性→阳性可以同时发生；共享一个阳性发现并不要求其余结论一致。正常描述的重复表达也可能影响总体文本分数。这里是根据指标模式提出的解释，尚未通过医生评审、病例分层或消融实验证明原因。
4. **不能把本次提升单独归因于语义loss。** D相对冻结双图同时增加了可训练W和语义训练；本次四方法对照没有同条件的“仅paired loss训练W”消融。最多说明完整D_semantic方案相对冻结双图的表现，不能分离教师软目标的独立贡献。

## 报告必须写明的限制

**自动相关性定义较宽松。** 任一13类明确阳性发现重合就记相关，包含Support Devices；原报告至少一个阳性的158个query才计入finding P@K。它不检查全部发现、侧别、严重程度或时间变化，不是医生给出的参考价值评分，也不是论文MIMIC 5×200五类单标签基准。196个显式正常query单独报告；其他缺少明确标签的query不能自动当正常。

**语义分数没有通用合格线。** 本次raw BERTScore采用FacebookAI/roberta-base第10层、idf=False、rescale_with_baseline=False、use_fast_tokenizer=False，实际revision为e2da8e2f811d1448a5b465c236feacd80ffbac7b，文本受token长度截断影响。不同模型、配置或数据集的论文分数不能直接横比。BERTScore和教师cosine都不验证图像，也不保证识别重要医学矛盾。

**医学文本评价仍是自动代理。** CheXbert有标签误差；blank/uncertain不等同negative。RadGraph采用原缓存的官方RadGraph-XL图与radgraph 0.1.18评分；ER只匹配实体文本、状态和有无关系，complete进一步比较关系类型和目标文本。两者仍受抽取错误、精确词匹配与不完整语义结构影响，不是完整临床等价证明。

**泛化证据有限。** 当前数据集较小，验证集用于过往选模，候选包含配对报告，患者独立性没有核实，没有打开TEST、没有外部数据、没有医生相关性标注，也没有报告置信区间或显著性检验。新图片演示默认TRAIN2,362份候选报告，不能套用这组VAL507成绩。

## 可直接写入英文final report的内容

### Evaluation

We evaluated the selected D_semantic checkpoint against frozen frontal BiomedCLIP, frozen dual-view mean fusion, and a fixed random-ranking baseline. All methods used the same 507 validation queries and 507 validation reports, including each query's paired reference. Finding P@K marked a report as relevant when it shared at least one explicitly positive CheXbert finding with the reference across 13 finding heads. This metric was averaged over 158 positive-reference queries (31.16% coverage); 196 explicitly normal queries were evaluated separately. We additionally measured Top-1 BERTScore, RadGraph ER and complete F1, positive-finding preservation, and explicit polarity transitions. Paired-UID recall was secondary. These are automated agreement proxies rather than physician-rated usefulness.

### Results

D_semantic increased finding P@5 from 17.59% for frozen dual-view fusion to 33.42%, while improving positive-finding preservation from 14.35% to 34.78%. However, its BERTScore of 0.8926 and RadGraph ER F1 of 0.2599 did not exceed the frozen frontal baseline (0.9011 and 0.2912). Of 230 reference-positive label events, 80 remained positive, 25 became explicitly negative, and 125 became blank or uncertain. Conversely, 85 of 1,746 reference-negative events became positive, a higher rate than all three baselines. These mixed results indicate improved finding overlap without establishing uniformly better semantic or clinical agreement.

| Method | Finding P@5 (%) | BERTScore F1 | RadGraph ER F1 | RadGraph complete F1 |
|---|---:|---:|---:|---:|
| Random | 8.73 | 0.8893 | 0.2400 | 0.1764 |
| Frozen frontal | 14.05 | 0.9011 | 0.2912 | 0.2060 |
| Frozen dual | 17.59 | 0.8903 | 0.2585 | 0.1581 |
| D_semantic | 33.42 | 0.8926 | 0.2599 | 0.1973 |

### Limitations and conclusion

The validation set was previously used for checkpoint selection; no independent test evaluation or statistical significance analysis was performed. Study UIDs served as grouping proxies, so patient-level independence was not independently verified. Shared-positive-label relevance is permissive and does not assess all findings, laterality, severity, or temporal changes. Raw BERTScore settings and RadGraph variants prevent direct comparison with differently configured published results. Automatic labelers and graph extractors introduce further uncertainty. The present comparisons also do not isolate the contribution of the semantic loss from that of training the projection. Our results support a course-project retrieval prototype and an analysis of metric trade-offs, rather than demonstrated clinical utility.

## 结果来源

以下均为已完成评价的现有文件，本说明没有重算指标：

- [comparison.csv](outputs/dual_view_retrieval/runs/semantic_fusion_v3/D_semantic_01_00/evaluation_v2/comparison.csv)：四方法原始数值。
- [metric_protocol.json](outputs/dual_view_retrieval/runs/semantic_fusion_v3/D_semantic_01_00/evaluation_v2/metric_protocol.json)：查询、相关性、分母及输入身份。
- [bertscore_protocol.json](outputs/dual_view_retrieval/runs/semantic_fusion_v3/D_semantic_01_00/evaluation_v2/val/bertscore_protocol.json)：BERTScore具体设置。
- [radgraph_protocol.json](outputs/dual_view_retrieval/runs/semantic_fusion_v3/D_semantic_01_00/evaluation_v2/radgraph_protocol.json)：图缓存、官方评分与局限。
- [complete.json](outputs/dual_view_retrieval/runs/semantic_fusion_v3/D_semantic_01_00/evaluation_v2/complete.json)、[execution_note.json](outputs/dual_view_retrieval/runs/semantic_fusion_v3/D_semantic_01_00/evaluation_v2/execution_note.json)：完成状态、一次评价调用与零训练／未访问TEST记录。
