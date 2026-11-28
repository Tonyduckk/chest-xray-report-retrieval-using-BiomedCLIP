# 当前状态（2026-11-16）

用户要求在training block使用np.random从自定范围抽取超参数，i/j/k嵌套循环逐组train/VAL、保存每组表现并立即更新best。代码已准备好，真实训练未启动。先前恢复的assignment式主流程继续保留。

## 主Notebook

Chest_Xray_Retrieval.ipynb现有87个单元、41个代码单元及11张已保存图；每个代码单元前有中英说明。主文件直接展示分组、GroupShuffleSplit、TRAIN抽样、重复报告、多正例mask、A/B/C/D、W/loss、AdamW/backward/早停、HP循环、VAL、三seed复核、内容评价、最终协议/TEST与图表。模块仅复用通用I/O、缓存、排名、评价器和部署功能。

18a节可改LR_RANGE、WEIGHT_DECAY_RANGE、SEMANTIC_WEIGHT_RANGE与每轴抽样数量。lr和wd为log-uniform，lambda为uniform；np.random.default_rng(seed=1)抽数后组成网格。默认各抽2值，B/D各8组，共16组全TRAIN搜索。RUN_TRAINING_B/D单独控制搜索；默认False。HP随机种子与搜索训练种子均为1，后者与复核42/43/44分离。

新实验SELECTION_METRIC默认clinical_agreement：阳性保留与明确阴性保留率各半，blank/uncertain不算保留。这是自动选模代理，不是临床准确率。可预先改为teacher_cosine_top1、finding_P@5或R@5。每个trial的训练checkpoint和跨HP赢家使用同一选择规则；全部验证细项仍保存，BERTScore/RadGraph在之后统一内容评价。旧D仍按原teacher规则选中，没有重解释历史权重。

每组从全新恒等W和AdamW开始，真正使用该组lr/wd/lambda；全部2362 TRAIN。fit_adapter/优化器/loss/backward/VAL/best恢复完整位于主文件。三层循环位于B、D各自训练块。每组完成保存results.csv，改进时更新best.json/best_model.pt，并立即显示当前best。变量results_B/D、search_results_B/D、best_ijk_B/D、best_hyperparameters_B/D、best_model_B/D可查看。best_model为W adapter，配合冻结BiomedCLIP使用；不自动改变部署模型。

新目录为outputs/dual_view_retrieval/runs/assignment_abcd_hp_v1/plan_<hash>/。计划hash绑定范围、抽样值、种子、固定训练设置和选模规则；每个trial有独立完整性记录，完整运行可只读复用，部分运行拒绝覆盖。所有组合完成前只算best-so-far。B/D可能选不同HP，因此调参差值不是纯视角消融。各自的最佳参数默认由report_aware搜索选出，两个正例定义复核共用该HP。

完整搜索后可另开RUN_REPEAT_TRAINING：B/D×uid/report_aware×42/43/44共12个额外全量运行；搜索seed不混入三seed均值。全部复核、VAL排名和内容评价完成后才能冻结预声明协议，再统一TEST，不挑最好seed。真实映射、搜索、复核和TEST尚未完成，pending行不能当新实测结果。

## 保留的部署与结果

当前部署仍为semantic_fusion_v3/D_semantic_01_00，best_step=200；checkpoint SHA256=6409161938a3b1fa6957162093b246cf331e148687a68e28c9ef125a1186d5c0。训练保持暂停。旧评价源文件、manifest、特征、教师缓存、模型元数据及权重未修改。

旧B是paired loss/R@5选模，与旧D不同，历史表中标注。既有VAL数字见MODEL_SUMMARY.md与FINAL_REPORT_EVALUATION.md。TEST未评价，TEST RadGraph图缓存缺失；流程不会套用VAL值。患者身份仍是study UID代理，有真实映射审计入口但未独立核实。

## 本轮验证与文件

10项合成测试通过：loss/梯度/多正例/教师detach、极小合成训练中HP传入AdamW及loss、best恢复/防改、三层HP循环/逐组持久化/只读重开、随机抽样与临床选择代理。夹具位于workspace/tmp，无项目训练数据。

默认41个代码单元只读执行通过，保存11张图，0错误；封锁真实优化器step、新推理/评价与TEST特征加载。新实验目录未创建。旧评价23个来源和25个输出hash未变。记录在history/2026-11-16_before_hp_search/readonly_qa.json。

运行指南：HP_SEARCH_GUIDE.md；TA分析与完整最终流程：TA_FEEDBACK_AND_NOTEBOOK_GUIDE.md。添加HP搜索前的六个文件快照及SHA清单在history/2026-11-16_before_hp_search/；恢复完整Notebook前快照在history/2026-11-15_before_assignment_notebook/。更早版本见history/README.md。
