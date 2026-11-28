"""Write the comparison and per-family model cards from the completed, locked runs."""
import json
import os
from pathlib import Path

import pandas as pd
from design import FAMILIES, SEEDS, LR, DECAY
from prepare import CFG, OUT, ROOT
from refine import EXTRA, TITLES
from retrieval.utils import file_hash

HERE=Path(__file__).resolve().parent
CARDS=HERE/"cards"
FAMS={**FAMILIES,**TITLES}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def link(title,path,base=HERE):
    return f"[{title}]({Path(os.path.relpath(path,base)).as_posix()})"


def table(header,rows):
    def line(row):
        return "| "+" | ".join(map(str,row))+" |"
    return "\n".join([line(header),line(["---"]*len(header)),*(line(row) for row in rows)])


def pct(x):
    return f"{x:.1%}"


def values(r):
    return [f"{r.clinical:.4f}",pct(r.pos_keep),pct(r.neg_keep),f"{r.RadGraph_ER_F1:.4f}",
            f"{r.BERTScore_F1:.4f}",pct(r.concentration)]


def main():
    CARDS.mkdir(exist_ok=True)
    main_hash=file_hash(ROOT/"Chest_Xray_Retrieval.ipynb")
    assert main_hash==read(OUT/"protocol.json")["main_sha256"]
    protocols=[read(OUT/"protocol.json"),read(EXTRA/"protocol.json")]
    locks=[read(OUT/"selection_lock.json"),read(EXTRA/"selection_lock.json")]
    val=OUT/"validation"
    full=pd.read_csv(val/"all_seeds.csv")
    means=pd.read_csv(val/"family_means.csv").set_index("family")
    base=full.query("method=='deployed'").iloc[0]
    deployment=pd.read_csv(OUT/"fixed_W/results.csv").set_index("method")
    primary_trials=pd.read_csv(OUT/"inner_folds.csv").groupby(["family","id","step"],as_index=False).mean(numeric_only=True)
    extra_trials=pd.read_csv(EXTRA/"inner_candidates.csv")
    assert len(full)==89 and len(FAMS)==22 and len(deployment)==11
    fields=["临床分","阳性保留","明确阴性保留","RadGraph ER F1","BERTScore F1","最常见首位占比"]
    summed=[]
    for family,title in FAMS.items():
        is_extra=family in TITLES
        config=locks[is_extra]["configs"][family]
        directory=(EXTRA if is_extra else OUT)/"models"/family
        options=[s for s in protocols[is_extra]["specs"] if s["family"]==family]
        trials=(extra_trials if is_extra else primary_trials)
        trials=trials.loc[trials.family.eq(family)]
        lines=[f"# {title}","",f"实验名为 `{family}`。所用基础模型为 BiomedCLIP ViT-B/16 + PubMedBERT，图像输入为成对正位及侧位胸片。","",
               "## 架构与训练","",EXPLAIN[family],"",
               f"训练包含 2,362 个检查。最终训练步数为 {config['step']}，批大小为 64。基础线性头使用 AdamW，默认学习率为 {LR:.9g}，默认权重衰减为 {DECAY:.9g}。下表的设置可覆盖这些默认值。","",
               "训练以全文语义与 13 类报告判断的一致性构建软目标。不同方法如何修改该目标、特征或排序记录如下。","",
               table(["TRAIN 选中参数","值"],[(k,str(v)) for k,v in config["spec"].items()]+
                     ([("继承的完整基础配置",json.dumps(config["base_config"],ensure_ascii=False))] if is_extra else [])),
               "","## 三折 TRAIN 内比较","",
               table(["配置","超参数","步数","临床分","阳性保留","教师余弦","最常见首位占比"],
                     [(r.id,", ".join(f"{k}={v:.5g}" if isinstance(v,float) else f"{k}={v}" for k,v in
                          next(s for s in options if s["id"]==r.id).items() if k not in ("family","id")) or "默认",
                       r.step,f"{r.clinical:.4f}",pct(r.pos_keep),f"{r.teacher:.4f}",pct(r.concentration))
                      for r in trials.sort_values(["id","step"]).itertuples()]),
               "","## 507 个 VAL 检查","",
               table(["种子"]+fields+["整库 UID R@5"],[(r.seed,*values(r),pct(r.uid_r5)) for r in
                          full[full.family.eq(family)].sort_values("seed").itertuples()]),"",
               f"四种子临床分均值为 **{means.loc[family,'clinical']:.4f} ± {means.loc[family,'clinical_sd']:.4f}**，± 为样本标准差。",
               "",link("全部四份权重和训练集统计量",directory,CARDS)+" · "+link("逐病例首位报告和分数",val/"bertscore"/f"{family}__42_report_scores.csv",CARDS)]
        if family in deployment.index:
            r=deployment.loc[family]
            lines+=["","## 用主 Notebook 原权重直接比较","",
                    table(fields,[values(r)]),"",
                    f"相对当前 D 的临床差值为 {r.delta_clinical:+.4f}，配对 95% 区间为 [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}]。此处只做探索性比较。"]
        (CARDS/f"{family}.md").write_text("\n".join(lines)+"\n",encoding="utf8")
        r=means.loc[family]
        summed.append((link(title,CARDS/f"{family}.md"),f"{r.clinical:.4f} ± {r.clinical_sd:.4f}",
                      pct(r.pos_keep),pct(r.neg_keep),f"{r.RadGraph_ER_F1:.4f}",f"{r.BERTScore_F1:.4f}",pct(r.concentration)))
    decisions=read(val/"decision.json")
    assert not any(x["promote"] for x in decisions.values())
    lines=[
      "# BiomedCLIP 双视图胸片报告检索 · 本轮实验结果",
      "", "2026 年 11 月 22 日。推荐保留主 Notebook 的临床线性 D。其正位与侧位 BiomedCLIP 图像向量等权融合，经一个学习的 512 × 512 投影与全文报告向量比较。新方法在阳性发现、文本相似或多样性上分别有收益，预先选出的两项挑战者都未满足综合替换条件。","",
      "## 哪些变化有实际收益","",
      "- 提高训练中正负翻转的代价后，四个种子的临床分均高于同流程重训的 D，均值从 0.4883 增至 0.5032。首位报告更集中，平均 RadGraph ER F1 从 0.3097 降到 0.3002。",
      "- 四种子平均临床分最高的是对临床方向的加分设上限，得分 0.5084，阳性保留率 36.2%。该方案的平均 RadGraph ER 为 0.2940，最常见报告占 37.9%。这个名次来自比较所有 VAL 结果，不能充当独立选模证据。",
      "- 在原 D 权重上单独调整候选文本，按章节编码后临床分达到 0.5269。阳性变明确阴性从 13.04% 降到 8.26%，RadGraph ER 从 0.3131 降到 0.2458，BERTScore 从 0.9035 降到 0.8889。13 类标签的局部改善与报告实体、关系及全文表达的改善可以脱钩。",
      "- 在原 D 上限制临床加分幅度，阳性保留从 33.04% 升到 34.35%，最常见报告占比从 22.09% 降到 21.30%。临床分增加 0.0020，配对 95% 区间为 [−0.0150, +0.0191]，RadGraph ER 和 BERTScore 也略降。","",
      "## 数据、选模与验证","",
      "先在原始 2,362 个 TRAIN 检查上做三折。相同数据组或规范化文本通过连通分组放在同一折。第一阶段比较 38 组配置，在 250、550、950 步各评一次，共 342 次折内读数。看到 TRAIN 内临床方向与语义的取舍后，再做 28 组补充配置，在读取本轮 VAL 指标前锁定设置。部分补充设置复用了第一阶段的参数和投影权重。",
      "",
      "用全部 TRAIN 重训，两个阶段共保存 22 类、每类四个种子的 88 份权重或排序配置。相同训练轨迹在只改变排序的方法之间共享。两阶段的挑战者分别是提高翻转代价和较弱的临床方向加分。选模以三折临床分为主，同时限制阳性保留、报告教师余弦和最常见首位占比相对对照的退步。最终比较还要求配对临床改善、四种子均值、RadGraph、BERTScore 和集中度同时过关。具体阈值见两份锁定协议。 "+link("第一阶段",OUT/"protocol.json")+" · "+link("补充阶段",EXTRA/"protocol.json"),
      "",
      "所有 VAL 比较使用同一批 507 个查询和同一组 507 份候选报告。主要口径排除同组及同文候选。训练内选参时也执行相同排除。临床分是阳性和明确阴性保留率的平均，减去两种极性翻转率的平均；先分别汇总整批阳性、阴性事件。未提及和不确定均不计为明确阳性或阴性。RadGraph ER 衡量实体、状态及关系存在性，BERTScore 衡量上下文文本相似，表中的两项 F1 均为分数。首位占比按候选 UID 计算，另保存同文归并的集中度及整库 UID Recall@5。",
      "",
      "报告全文及 13 类自动标签遵循原实验定义。预测时只输入胸片和候选报告，临床方向从 TRAIN 学习，查询原报告只用于评分。VAL 中有 158 个病例包含至少一个自动标记的阳性，349 个没有阳性标记。原 D 在这两组上的 RadGraph ER 分别为 0.2351 和 0.3485。研究使用数据组及影像重复审查作为患者身份代理。历史 VAL 已多轮使用，507 个查询中有 117 个的参考文本模板也曾出现在 TRAIN 中。此次未再次使用历史 TEST。",
      "",
      "## 全部设置的 VAL 表现","",
      "主 Notebook 保存的历史 D 在这批病例的临床分为 0.5084，阳性／明确阴性保留率为 33.0%／84.3%，RadGraph ER 为 0.3131，BERTScore 为 0.9035，最常见报告占 22.1%。下表均为四种子平均，首行给出采用本轮批次顺序和 TRAIN 内选步的匹配对照。四种子的标准差描述训练波动。","",
      table(["训练或排序变化","临床分 均值 ± SD",*fields[1:]],summed),"",
      "## 固定原 D 权重的配对比较","",
      "在看到上述 VAL 结果之后，对十项能直接移植的调整逐项复用其 TRAIN 已选参数。每一行共享同一份原始 W、查询和图库。区间基于 6,000 次配对数据组重抽样，条件为当前固定图库、权重和自动标签；这些探索区间未作十重比较校正。","",
      table(["修改"]+fields+["临床差值及 95% 区间"],[(FAMS[f] if f!="control" else "原 D",*values(v),
          f"{v.delta_clinical:+.4f} [{v.ci95_low:+.4f}, {v.ci95_high:+.4f}]") for f,v in deployment.iterrows()]),
      "","## 可写进报告的结论","",
      "On 507 validation studies, stronger penalties for contradictory findings improved mean clinical agreement from 0.4883 to 0.5032 across four matched training seeds. Mean RadGraph ER F1 fell from 0.3097 to 0.3002. Applying section-wise report encoding to the original checkpoint gave the largest exploratory increase in 13-finding agreement (0.5084 to 0.5269), while RadGraph ER F1 fell from 0.3131 to 0.2458. We therefore retained the original dual-view linear BiomedCLIP model. These comparisons use automatic report measures on a previously used validation set.","",
      "这些实验覆盖输入预处理、双视图与报告表示、训练目标、优化、编码器末层适配和检索重排。全编码器端到端训练、其他参数组合、大规模外部成对胸片、新读片专家标注和独立外部验证在本轮范围外。有限搜索无法证明全局最优。","",
      link("四种子逐项结果",val/"all_seeds.csv")+" · "+link("固定原权重结果",OUT/"fixed_W/results.csv")+" · "+
      link("预先选出的两种挑战者与配对区间",val/"decision.json")+" · "+link("原始胸片推理核对",val/"raw_image_checks.json"),
      "", "BiomedCLIP 是图文双编码器。低秩微调和独立种子的权重平均分别参考 LoRA 与 model soups 的做法。具体报告结论来自本项目实测。 [BiomedCLIP](https://arxiv.org/abs/2303.00915) · [LoRA](https://arxiv.org/abs/2106.09685) · [Model soups](https://arxiv.org/abs/2203.05422)"]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf8")


EXPLAIN={
 "control":"两幅图像的单位向量等权融合，训练恒等初始化的 512 × 512 线性投影 W。候选由冻结的全文文本编码器表示。",
 "view_weight":"先对两幅图像的单位向量采用固定加权平均，再归一化并训练 W。frontal 为正位权重。",
 "view_specific":"在两视图平均的共享 W 之外，另学习一个作用于正侧位向量差的线性矩阵，两项相加后归一化。",
 "view_dropout":"训练时按给定概率随机选一幅图保留，其余训练病例及推理均使用等权双视图。",
 "whole_frame":"将原图等比缩放并补边，使完整影像适配 224 × 224。测试与默认中心裁剪向量混合，以及只用完整影像两种比例。",
 "patch_mean":"把最后一层的图块向量取平均，经过冻结视觉投影，与原来的全局 CLS 图像向量混合。",
 "sections":"同时保留全文向量，另用同一文本编码器独立编码 Findings 和 Impression，再按权重融合。某栏缺失时该栏回退到全文。",
 "rare_findings":"按 TRAIN 各阳性发现的频率进行受限逆频率加权，改变每个查询的阳性目标分布，图文编码器保持冻结。",
 "polarity_cost":"调整临床目标温度和明确正负翻转的代价。训练和排序仍只使用单个线性 W，输出仍是已有报告。",
 "hard_negative":"在软目标交叉熵之外，增加排序损失，拉开高分的明确矛盾候选和一致候选。",
 "weight_average":"维护线性 W 的指数移动平均，推理使用该平均权重。",
 "visual_lora":"在 BiomedCLIP 最后一个视觉 Transformer 块的 MLP 输出矩阵加入低秩可训练增量，并同时训练 W。最后一个块采用 CLS 池化，因此可从最后一次 MLP 之前的缓存直接计算相同变换。",
 "text_lora":"在 BiomedCLIP 文本投影的最后一个线性层加入低秩增量，同时训练图像 W。",
 "both_lora":"同时学习视觉最后一个 MLP 输出和文本最后一个投影的低秩增量，并训练图像 W。",
 "clinical_axes":"分别用 TRAIN 胸片向量和候选报告向量拟合 13 维岭回归，预测临床方向。把两端预测的匹配分加到原余弦。推理无需查询标签。",
 "neighbor":"用 BiomedCLIP 图像余弦找到相近的 TRAIN 胸片，把其配对报告向量按相似度加权，并与查询图像的线性投影混合。",
 "hub_penalty":"用 TRAIN 图像衡量候选报告普遍取得高分的程度，按这一背景相似度扣分。",
 "optimizer":"固定原架构及损失，使用固定随机种子在对数范围生成学习率和权重衰减的交叉组合，再按 TRAIN 内折的临床分选步。",
 "gentle_axes":"在原余弦上施加较弱的 13 维预测方向匹配分，联合比较两种基础 W 及多种收缩、加分系数。",
 "shortlist_axes":"先在当前合格图库中按基础图文余弦取前 K 名，再用预测临床方向重排这部分候选。整库 UID 评估采用整库自己的前 K 名。",
 "bounded_axes":"每个查询的临床加分减去其在当前合格图库的均值，再限制到正负 cap 范围，最后与图文余弦相加。",
 "seed_soup":"将相同训练配置、三个独立种子得到的同结构线性 W 取算术平均，推理只需一个 W。每个复核种子使用自身以及加 100、200 的两个独立训练种子。"}


if __name__=="__main__":
    main()
