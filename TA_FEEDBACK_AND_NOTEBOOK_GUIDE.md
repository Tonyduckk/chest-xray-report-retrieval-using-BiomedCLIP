# TA意见分析与主Notebook使用说明

更新：2026-11-16。主文件先恢复完整实验流程，再加入用户要求的随机超参数搜索。两次修改前的快照分别在`history/2026-11-15_before_assignment_notebook/`和`history/2026-11-16_before_hp_search/`。

## TA说了什么

> The explicit contrastive objective, validation selected comparisons, and duplicate report analysis strengthen the proposal, with a reserved test set. Audit patient identities, use report aware positives, repeat training, and check clinical agreement to establish whether retrieval improvements preserve meaningful findings and negations beyond matching the exact study. These checks should guide interpretation of the final results.

意思是：明确的对比学习目标、通过验证集选择的比较方案、重复报告分析，以及保留测试集，使提案更扎实。接下来要核查患者身份、按报告内容定义正例、重复训练，并检查临床一致性，才能判断检索提升是否保留了有意义的医学发现与否定，而不仅仅是找回原检查的报告。最终结论必须由这些证据决定。

TA认可研究设计，但没有说当前模型效果已经足够好，也没有要求换成更复杂的模型。重点是实验可信度、比较是否公平，以及指标是否对应研究目标。

## 逐条对应当前项目

### 1. Explicit contrastive objective：明确的训练目标

应该在报告和Notebook中说明图片/报告向量、温度、正负例和loss。不能只写“用BiomedCLIP fine-tune”。当前主文件直接展示logits、多正例对比loss、语义教师软标签、加权总loss和`loss.backward()`；两个编码器与教师冻结，只有512×512的W更新。

### 2. Validation-selected comparisons：通过VAL选择且公平比较

超参数、checkpoint和方法比较在VAL上决定，最终TEST留到最后。所有方法应共用cohort、划分、候选报告库与相应的计算口径。

旧B使用paired loss并按R@5选checkpoint，当前旧D使用混合语义loss并按teacher cosine选checkpoint。因此旧B/D之差不能直接解释为“双图的效果”或“语义loss的效果”。主文件保留它们的真实结果与来源；新流程中B/D共用loss形式、优化器、训练预算和随机HP候选网格，各自搜索最佳参数。这是调参后的模型比较，不能将差值单独归因于视角。这批新结果尚未生成。

旧D仍保留原teacher cosine选模身份。新搜索默认按VAL clinical_agreement选模：阳性与明确阴性保留率各占一半，空白/不确定不算保留。它同样只是自动选模代理，不是完整临床准确率。配置区可以选择其他支持的指标；规则必须在搜索前固定，不能看了TEST再改。临床细项、文本指标和病例仍需参与结果解释。

### 3. Audit patient identities：核实患者身份

同一患者有多次检查时，这些检查不能跨TRAIN/VAL/TEST。仅检查study UID不重叠不够，报告相同也不能推出是同一患者。

现有CSV缺少独立患者映射，`patient_id=uid`来自study代理假设。主文件明确展示这个限制，并提供真实`uid,patient_id`映射的覆盖、冲突和跨split检查。通过这些检查仍需要核实映射来源；Notebook不会自动声称患者身份已验证。

当前还会重建患者键/任一视角像素hash形成的连通分组，检查像素hash没有跨split，并重现原始GroupShuffleSplit。这里用的是保存的像素hash，没有重新对所有图片计算hash。若真实映射显示患者跨split，必须建立新数据协议、缓存和训练结果，不能把旧权重当作新划分下的合法模型。

### 4. Report-aware positives：按报告内容识别正例

不同study的报告可以完全相同。普通UID-only InfoNCE只把原UID当正例，会将同batch中另一份相同报告当作负例。

本轮新增一个简单、可解释的可选对照：仅统一大小写和空白，不删除否定、侧别、程度或数字；规范化报告全文相同的候选都属于正例集合。loss提高这一组候选的总概率，而不是强迫它们竞争唯一的原UID。

这只处理batch内的完全相同文本，不自动将同疾病、同义改写或共享一个发现的报告当作临床等价。它也不是前面讨论的“医学矛盾修正教师”方案；后者没有在本次重构中悄悄加入。

新流程先用np.random生成lr、weight decay和语义loss权重的候选数组，B/D通过各自可见的i/j/k循环逐组训练、验证并保存best。默认2×2×2=8组/模型，共16个全TRAIN搜索运行，搜索正例默认report_aware、训练seed=1。然后可选以各自最佳HP比较`uid`和`report_aware`，每个条件固定3个独立seed，共12个额外复核运行。默认所有训练均关闭；不做1/4/16样本量训练。

### 5. Repeat training：同条件重复，报告稳定性

过去试过许多结构和超参数，不等于同一个设置的重复训练。新流程在HP搜索后，预声明复核种子42/43/44；每次重置恒等W与AdamW，改变训练打乱顺序，同一模型的数据划分和选中HP保持相同。搜索seed=1与复核分开，不混入均值。同一模型内两个正例定义共享最佳HP，但这个HP默认是按report_aware搜索的，不能声称是两个定义分别调参后的最优比较。

应报告每个条件的实际完成次数、mean和sample std，不能挑最好seed，也不能在只完成1次时写成三次重复。冻结A/C没有随机训练，不伪造三次独立训练方差。3个seed只提供有限的训练波动证据，其标准差不是未来患者表现的置信区间。

### 6. Clinical agreement：检查医学发现和否定

UID Recall升高不代表临床一致性改善；换成BERTScore一个指标也不够。主文件展示共享阳性P@K、BERTScore、RadGraph、阳性保留、阳性→明确阴性、明确阴性→阳性、unknown与正常子组，并展示保存的报告对。

原D的230个参考阳性事件中，80个保留、25个被明确否定、125个转为空白/不确定；阴性→阳性为85/1746。它的发现P@5高于冻结双图，但整体BERTScore/RadGraph不及冻结正位。最终报告要保留这种混合结果，不能只挑有利指标。

这些是自动报告一致性代理，不是医生核实的诊断错误率或参考价值。13类标签不能完整表达侧别、严重程度、时间变化；RadGraph也有抽取与精确词匹配限制。旧五类macro-F1不作为主展示。

### 7. Reserved TEST：最后统一测试，不能穿插开发

主文件中A/B/C/D的阶段性评价使用VAL；真正TEST统一放在后面。不能“训练B→看TEST→改D→再看TEST”。

所有预声明B/D条件和seed以及新VAL内容评价完成后，才写入冻结协议，绑定权重hash、设置和评价器。随后统一评价全部预声明条件与冻结对照，报告全部seed。默认仅阅读测试划分/重复性审计所需元数据，不加载TEST向量或计算测试性能。

当前只有VAL的RadGraph图缓存。TEST流程可以计算CheXbert临床事件和BERTScore；没有已验证TEST图缓存时，RadGraph保留NaN并显示pending，不复制VAL分数。TEST阶段尚未执行。

## 主文件现在包含什么

主文件为[Chest_Xray_Retrieval.ipynb](Chest_Xray_Retrieval.ipynb)，87个单元、41个代码单元。每个代码单元前有中英说明，默认展示的真实历史结果和图表已经保存；新HP结果仍为pending。

| 章节 | 内容 |
|---|---|
| 开头 | TA意见、A/B/C/D定义、历史证据与新计划的区别 |
| 1–4 | 导入、开关、原始CSV、报告构建、同一双图cohort |
| 5–7 | 患者审计、重复像素连通分组、显式GroupShuffleSplit及划分图 |
| 8–10 | TRAIN抽样、正侧位图片、报告重复分析、多正例mask |
| 11–15 | 冻结缓存、显式融合、模型配置、W、loss及小张量检查 |
| 16–18b | 旧证据来源、VAL计算、随机HP范围、每组配置、完整训练/早停/best保存 |
| 19–23 | A的VAL与图；B的三层HP循环、独立复核、学习曲线、恢复与VAL |
| 24–28b | C的VAL与视角对照；D的HP搜索、复核、曲线、VAL及HP总表/图 |
| 29–31 | 同seed正例消融、均值/波动、新语义/临床评价、矛盾病例 |
| 32–33 | 冻结最终协议、保留TEST完整入口与结果保存 |
| 34–36 | 最终总表、对比图、结果解释、可选新双图演示 |

主Notebook不再调用`solver.train`或一键实验函数来隐藏关键过程。数据分组/划分、视角融合、模型定义、数学目标、反向传播、优化器、实验循环和主要绘图都在主文件。

`.py`继续提供多处复用的缓存读取/身份核验、排名、标签事件计数、官方BERTScore/RadGraph、资源准备和部署推理。旧训练库暂保留供历史兼容，但不是这个Notebook的新训练入口。本轮未改动旧评分源文件，以保留已有评价的来源hash。

## 运行顺序

1. 激活`COMP4471project`，选择同名kernel。先重启kernel，再运行主文件。所有新计算开关为False时，只做数据审计、TRAIN展示、小张量检查和保存结果的展示/绘图。
2. 按[HP_SEARCH_GUIDE.md](HP_SEARCH_GUIDE.md)固定18a节的范围、抽样数量、seed和配置区选模规则，开启`RUN_TRAINING_B`、`RUN_TRAINING_D`进行搜索。每组完成立即显示/保存表现与当前best；已有完整且身份匹配的trial只读取，部分运行不覆盖。新目录在`runs/assignment_abcd_hp_v1/plan_<hash>/`，不会更换原D权重。
3. 搜索结束即可查看`best_model_B/D`、最佳HP和每组排序表。若要继续完整TA实验，另开`RUN_REPEAT_TRAINING`完成12个独立复核，再开启`RUN_NEW_VALIDATION`和`RUN_CONTENT_EVALUATION`。文本评价按实际Top-1报告进行，输出独立缓存；搜索seed不冒充三次复核。
4. 检查临床取舍和重复稳定性后，开启`WRITE_FINAL_PROTOCOL`，冻结全部预声明对照，而不是挑最好seed。
5. 关闭训练与开发评价开关，才开启`RUN_FINAL_TEST`。若TEST特征尚未生成，同时开启`EXTRACT_TEST_FEATURES_IF_NEEDED`；该步骤只在最终协议存在时执行。
6. 完整结果再次打开会读取保存的结果。TEST若只产生部分输出会拒绝静默覆盖；不能借中断或不满意的TEST成绩重新调整模型。

新experiment、真实训练和TEST均尚未执行。不能将Notebook内的pending行作为实验结果写入报告。

## 本轮验证范围

10项合成测试验证loss/梯度、多正例、教师detach、batch置换、人造向量上的极小B/D训练与best恢复、HP实际传入优化器和loss、完整三层搜索/每组保存/只读恢复，以及随机抽样复现和临床选模代理。夹具保存在workspace的tmp目录，与项目TRAIN/VAL/TEST和模型输出无关。

默认Notebook的41个代码单元经过只读执行检查，保存11张图，0个单元错误。检查期间封锁项目优化器step、图像编码器、新文本评价和TEST向量加载；没有训练项目模型、没有新增项目检索评价，也没有新实验输出目录。旧评价23个来源文件和25个输出文件的hash保持不变。当前部署仍是原14 V3 D_semantic第200步。

最终报告可以写：设计得到TA认可，并通过这些检查发现了一些改进和限制。只有补完对应实验，才能进一步声称report-aware训练更好、结果稳定或在独立TEST上成立。
