# 在Notebook中搜索超参数

主文件：[Chest_Xray_Retrieval.ipynb](Chest_Xray_Retrieval.ipynb)。本轮已经准备好代码并完成合成测试和默认模式检查，尚未运行项目训练或新的项目评估。

## 1. 修改范围和数量

在 **18a. Random HP ranges** 修改：

```python
LR_RANGE = (1e-5, 1e-3)
WEIGHT_DECAY_RANGE = (1e-6, 1e-2)
SEMANTIC_WEIGHT_RANGE = (0.0, 0.6)
N_LR, N_WEIGHT_DECAY, N_SEMANTIC_WEIGHT = 2, 2, 2
HP_RANDOM_SEED = 1
```

程序使用`np.random.default_rng`从范围抽数，不使用手工列出的候选值。lr和weight decay按log-uniform抽取，例如1e-5到1e-4与1e-4到1e-3有相同抽中机会；语义loss权重λ按uniform抽取。三个数组的笛卡尔积由i/j/k三层循环逐组运行。默认2×2×2=8组/模型，B+D共16组；改为3×3×3就是27组/模型。恰好重复的抽样值会合并。

这里的三个参数分别控制更新步长、AdamW权重衰减、语义教师loss所占比例。W保持原模型的恒等初始化，不额外随机改变初始化尺度。训练预算、batch size、温度和早停参数在配置区`COMMON`修改；本轮仍只训练512×512的W，冻结BiomedCLIP和教师。

## 2. 选择best的依据

配置区`SELECTION_METRIC`默认为`'clinical_agreement'`：

```text
0.5 × 参考阳性事件的阳性保留率
+ 0.5 × 参考明确阴性事件的明确阴性保留率
```

参考标签来自原报告的现有自动标签；空白/不确定不算保留。它是本项目可解释的验证选模代理，不是医生确认的临床准确率，也没有覆盖所有侧别、程度或时间信息。每次仍保存P@K、teacher cosine、UID Recall、两种矛盾率和unknown等指标。BERTScore/RadGraph留到后面的内容评价，不在每个训练step重新计算。

也可选`'teacher_cosine_top1'`、`'finding_P@5'`或`'R@5'`，这些选项均越大越好。搜索前固定指标；同一指标同时决定每次训练的best checkpoint和不同超参数之间的best。TEST不参与选择。

## 3. 开启搜索

配置区设置后重启kernel、从头按顺序运行：

```python
RUN_TRAINING_B = True
RUN_TRAINING_D = True
RUN_REPEAT_TRAINING = False  # 先只搜索参数
```

只搜索一个模型时，仅将对应开关设True。B、D训练块直接展示`for i / for j / for k`、配置构建、train、VAL、`if val_score > best_val`和best更新。每组使用全部TRAIN数据，并从全新的恒等W及AdamW开始；共享搜索训练seed=1以减少不同候选间的随机性差异。VAL在训练中按固定间隔执行，包含训练前step 0，按选定指标早停并恢复该组最佳权重。

每完成一组，立即显示该组验证表现和best-so-far，并保存到磁盘。不会等到所有组合结束才保存best。搜索期间的best只是已完成候选中的最佳；全部组合完成后才是这次网格的最佳。它不是连续参数范围的全局最优，单次搜索种子的结果仍可能有随机波动。

## 4. 查看结果与best模型

Notebook变量：

| B | D | 内容 |
|---|---|---|
| `results_B` | `results_D` | 每个(lr, weight_decay, λ)对应的全部验证指标 |
| `search_results_B` | `search_results_D` | 包含i/j/k、超参数、best step和验证分数的表 |
| `best_ijk_B` | `best_ijk_D` | 当前最佳组合的数组索引 |
| `best_hyperparameters_B` | `best_hyperparameters_D` | 当前最佳的实际参数值 |
| `best_val_B` | `best_val_D` | 当前最佳验证分数 |
| `best_model_B` | `best_model_D` | 已加载最佳W权重的adapter，处于eval状态 |

28b节给出完整排序表和搜索过程图。`best_model_B/D`是适配层，需与冻结BiomedCLIP特征/报告库配合使用；不是独立的完整检索接口。后续VAL和复核会使用实际选中的超参数。

保存位置：

```text
outputs/dual_view_retrieval/runs/assignment_abcd_hp_v1/plan_<hash>/
  hp_search/B/                 # D同样有独立目录
    search_plan.json           # 范围、抽样值、seed、选模规则等
    results.csv                # 每组表现；每完成一组更新
    best.json                  # 最佳i/j/k、HP、分数、路径、是否搜索完成
    best_model.pt              # 当前最佳W checkpoint
    trial_000/best.pt          # 每个trial各自保留权重与完整记录
```

改变范围、抽样值、随机种子、固定训练设置或选模规则，会进入新的plan目录。再次按同一计划运行时，完整且身份匹配的trial会读取保存结果；未完成trial保留原文件并拒绝静默覆盖，不会自动把它当成完成或续训。真实训练尚未执行，因此目前没有项目HP赢家或新的实测分数。

## 5. 需要三seed复核时

完成各自的完整HP搜索后，另开`RUN_REPEAT_TRAINING=True`。B、D分别使用自己选中的参数，对`uid`和`report_aware`正例定义使用42/43/44三个种子复核，共12个额外运行。搜索seed=1不混入三seed均值；不能把搜索中的最好一次当作重复训练平均值。

两模型共用随机候选网格，但可能选出不同HP，因此调参后的B/D对比包含参数差异，不能只归因于双图。同一模型内两个正例定义共享选中的HP，可比较固定HP下的差别，但不代表分别调参后的最优差别。

最终内容评价和TEST流程仍按TA指南执行：完成预声明复核与VAL内容评价后冻结协议，再统一TEST。本次代码修改不会自动替换已部署的原14 V3 D_semantic第200步模型，也不会重算其旧结果。
