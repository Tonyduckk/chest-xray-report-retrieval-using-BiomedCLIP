# Chest X-ray Report Retrieval with BiomedCLIP

主文件按 assignment 方式展示数据、训练、验证和结果，每个代码单元前有中英说明。 [Chest_Xray_Retrieval.ipynb](Chest_Xray_Retrieval.ipynb)

默认使用 **最终临床 D（Linear），第 950 步**。同次正位和侧位胸片各经冻结的 BiomedCLIP 编码并等权融合，然后通过 512×512 的无偏置线性层 W。训练 W 时用 13 项自动报告标签奖励发现与否定一致的候选报告，对明确极性矛盾扣分。 [最终模型与结果](architecture_training_20261120/FINAL_REPORT_RESULTS.md)

## 主文件结构

1. TA意见、数据字段与原报告构建。
2. 患者身份审计、像素分组、显式GroupShuffleSplit、TRAIN/VAL/TEST统计。
3. TRAIN抽样和两视图展示、重复报告分析、report-aware正例mask。
4. A/B/C/D配置、W、对比loss、教师软目标和反向传播。
5. A验证和图表；B的随机超参数搜索/验证/曲线；C验证和对照；D的随机超参数搜索/验证/曲线。
6. D 的已选训练曲线、验证指标和三种子复核。
7. 冻结 TEST 结果、临床报告对、最终总表和图表。

主 Notebook 展示可选对照的模型、loss、优化器和训练循环，以及最终 D 的训练目标。Python 模块负责复用缓存、身份核验、排名、评分和推理。

## 默认使用

```bat
conda activate COMP4471project
python -m jupyterlab
```

选择 Python (COMP4471project) kernel，重启后从头运行。默认核对数据、展示 TRAIN 样本、小张量检查和已经保存的 VAL 与 TEST 结果。新图检索入口在第 36 节。

现有环境不需要重装依赖。资源已经在本地；新环境的Python依赖见requirements.txt，数据/特征/权重等大文件不随Git提交。

## 可选 A/B/C/D 对照实验

| 方法 | 图像输入 | 可训练部分 |
|---|---|---|
| A | 正位 | 无 |
| B | 正位 | W |
| C | 正侧位等权均值 | 无 |
| D | 正侧位等权均值 | W |

新B/D共用loss形式、训练预算、优化器及随机候选网格，各自通过可见的i/j/k三层循环选择最佳lr、weight decay和语义loss权重。范围与抽样数量在18a节修改；默认每轴抽2个值，各模型8组，共16个全量TRAIN搜索运行。每组从全新的W和AdamW开始，保存全部验证指标、排序表以及当前best权重。详见[HP_SEARCH_GUIDE.md](HP_SEARCH_GUIDE.md)。

默认按VAL的clinical_agreement选模：阳性保留率与明确阴性保留率各占一半，空白/不确定不算保留。这是项目内的选模代理，不是医学准确率；可在配置区改用teacher cosine、finding P@5或UID R@5。B/D可能选中不同参数，调参后的差值不能单独归因于双图。

搜索使用seed=1；可另开RUN_REPEAT_TRAINING，以每个模型选中的参数比较uid与exact-report-aware两个正例定义，并用42/43/44三个独立seed复核，共12个额外运行。所有训练使用全部2,362个TRAIN study。W与loss、forward/backward/AdamW/VAL/早停和保存代码均在主文件可见。

历史 B 使用 paired loss 和 R@5 选模，历史 V3 D 使用 semantic loss 和 teacher cosine 选模。可选超参数搜索写入 runs/assignment_abcd_hp_v1/plan_<hash>/，范围、候选值或选模规则变化会生成独立 plan 目录。最终临床 D 的训练流程和记录见[临床训练副本](Chest_Xray_Retrieval_Clinical_Training.ipynb)。

可选实验按训练和 VAL、内容评价、冻结对照、统一 TEST 的顺序执行。 [TA_FEEDBACK_AND_NOTEBOOK_GUIDE.md](TA_FEEDBACK_AND_NOTEBOOK_GUIDE.md)

## 当前结果及解释

在 507 个保留 TEST 查询上，最终 D 的医学分数为 **0.4532**，冻结双图 C 为 **0.2470**，配对差为 **+0.2062**（95% CI [+0.1513, +0.2599]）。最终 D 的 RadGraph ER F1 为 **0.3101**，BERTScore F1 为 **0.9016**。最常见首位报告占 39.25%，是结果的主要限制之一。 [对照表与评价协议](architecture_training_20261120/FINAL_REPORT_RESULTS.md)

早期 V3 D 的 VAL 记录见历史结果摘要。 [MODEL_SUMMARY.md](MODEL_SUMMARY.md)

## 新图演示和历史

Notebook 末尾填写同次检查的正位和侧位图片路径，或调用 `retrieval.final_model.load_final_model().retrieve(frontal_path, lateral_path)`。新图从 TRAIN 的 2,362 份候选报告中检索。

其他模型和历史证据见版本目录。切换到最终模型前的主文件已备份。 [历史索引](history/README.md) · [主文件备份](history/2026-11-21_before_final_model_main/Chest_Xray_Retrieval.ipynb)
