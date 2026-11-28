"""Create the experiment report, subgroup audit and side-by-side figure."""
import json
import os
from pathlib import Path
import sys

from prepare_graphs import MANIFEST, ROOT, RUN, file_digest, read_json
sys.path.insert(0,str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from retrieval.config import Config
from retrieval.radgraph import score_radgraph
from retrieval.report_evaluation import _load_labels


HERE = Path(__file__).resolve().parent
METHODS = ["final_d","matched_control","radgraph","radgraph_with_polarity"]
NAMES = ["原 Final D","同样多训 200 步","RadGraph 辅助","RadGraph + 额外极性惩罚"]


def link(label,path):
    return f"[{label}]({Path(os.path.relpath(path,HERE)).as_posix()})"


def markdown_table(headers,rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |"
                     for r in [headers,["---"]*len(headers),*rows])


def subgroup_audit(chosen):
    cfg = Config()
    rows = pd.read_csv(MANIFEST,dtype=str,keep_default_na=False)
    rows = rows.loc[rows.split.eq("val")].reset_index(drop=True)
    labels = _load_labels(cfg.run_dir/"val/chexbert_pairs.csv",rows)[:, :13]
    has_positive = (labels==1).any(1)
    columns = ["query_uid","top1_uid","reference_report","retrieved_report","BERTScore_F1"]
    pairs = {r.method:pd.read_csv(RUN/"bert"/f"{r.key}_report_scores.csv",
                                dtype=str,keep_default_na=False)[columns] for r in chosen.itertuples()}
    notes, data = [], []
    scores = score_radgraph(cfg,pairs).attrs["per_query"]
    baseline_er = scores[METHODS[0]].RadGraph_ER_F1.to_numpy()
    for method,frame in pairs.items():
        ids = frame.top1_uid
        mode = ids.value_counts().index[0]
        modal = ids.eq(mode).to_numpy()
        score = scores[method].RadGraph_ER_F1.to_numpy()
        rec = frame.retrieved_report.loc[ids.eq(mode)].iloc[0]
        notes.append(dict(method=method,uid=mode,count=int(modal.sum()),report=rec))
        for label,mask in (("all",np.ones(len(rows),dtype=bool)),("has_positive",has_positive),
                           ("no_positive",~has_positive)):
            data.append(dict(method=method,group=label,n=int(mask.sum()),mode_uid=mode,
                             mode_share=float(modal[mask].mean()),RadGraph_ER_F1=float(score[mask].mean()),
                             change_from_final_d=float((score[mask]-baseline_er[mask]).mean())))
    subgroups = pd.DataFrame(data)
    subgroups.to_csv(RUN/"val_subgroups_seed42.csv",index=False)
    pd.DataFrame(notes).to_csv(RUN/"val_most_frequent_seed42.csv",index=False)
    return subgroups


def graph(values):
    plt.rcParams["font.family"]="DejaVu Sans"
    ink, muted = "#152944","#435970"
    colors = ["#52708C","#9BAABB","#B3531D","#137D72"]
    fig,axes = plt.subplots(2,2,figsize=(16,9),facecolor="#F5F8FC")
    fig.subplots_adjust(left=.075,right=.96,top=.774,bottom=.16,hspace=.60,wspace=.28)
    panels = [
        ("RadGraph ER F1", "Entity and relation agreement ↑", "RadGraph_ER_F1",.405,False),
        ("Clinical agreement", "13 findings and polarity ↑", "clinical",.60,False),
        ("Positive findings preserved", "Reference positives still reported ↑", "pos_keep",.39,True),
        ("Most frequent Top-1 report", "Share of queries returning the same report ↓", "concentration",.74,True),
    ]
    labels = ["Final D", "+200 steps", "+RadGraph", "+RadGraph\n+ polarity"]
    for ax,(title,note,key,maximum,percentage) in zip(axes.flat,panels):
        y = values.loc[METHODS,key].to_numpy()
        ax.bar(np.arange(4),y,width=.55,color=colors,zorder=3)
        ax.set(xlim=(-.55,3.55),ylim=(0,maximum),xticks=range(4),xticklabels=labels)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True,color="#DCE6F0")
        ax.set_facecolor("#F5F8FC")
        ax.tick_params(axis="both",length=0,pad=6,labelcolor=ink,labelsize=10.5)
        ax.spines[["left","top","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#AFBED0")
        if percentage:
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        for i,n in enumerate(y):
            ax.text(i,n+maximum*.024,f"{n:.2%}" if percentage else f"{n:.4f}",ha="center",
                    va="bottom",fontsize=11.5,color=ink,fontweight="bold")
        ax.text(0,1.18,title,ha="left",transform=ax.transAxes,color=ink,fontsize=18,fontweight="bold")
        ax.text(0,1.048,note,ha="left",transform=ax.transAxes,color=muted,fontsize=10.8)
    fig.text(.065,.928,"What changes with RadGraph supervision?",fontsize=29,color=ink,fontweight="bold")
    fig.text(.067,.883,"507 IU X-Ray validation studies   •   Original Final D and four-seed means for continued training",
             fontsize=13,color=muted)
    fig.text(.067,.045,"Top-1 comparison excludes same-group and identical-text reports. The 200-step control uses the original loss.",
             color=muted,fontsize=10.5)
    fig.savefig(HERE/"RadGraph_vs_Final_D.png",bbox_inches=None,dpi=150)
    plt.close(fig)


def main():
    protocol = json.loads(read_json(RUN/"protocol.json"))
    if protocol["main_notebook_sha256"] != file_digest(ROOT/"Chest_Xray_Retrieval.ipynb"):
        raise ValueError("Main notebook differs from the pre-run file")
    all_seeds = pd.read_csv(RUN/"val_all_seeds.csv")
    values = pd.read_csv(RUN/"val_seed_means.csv").set_index("method")
    lock = json.loads(read_json(RUN/"selection.json"))
    intervals = json.loads(read_json(RUN/"val_paired_intervals.json"))
    selected = all_seeds.loc[all_seeds.seed.eq(42)].set_index("method").loc[METHODS].reset_index()
    group = subgroup_audit(selected)
    graph(values)
    rows = []
    for name,method in zip(NAMES,METHODS):
        r = values.loc[method]
        rows.append([name,f"{r.RadGraph_ER_F1:.4f}",f"{r.RadGraph_complete_F1:.4f}",f"{r.BERTScore_F1:.4f}",
                     f"{r.clinical:.4f}",f"{r.pos_keep:.2%}",f"{r.neg_keep:.2%}",f"{r.pos_flip:.2%}",
                     f"{r.neg_flip:.2%}",f"{r.uid_r5:.2%}",f"{r.concentration:.2%}"])

    checks = []
    for method in METHODS[2:]:
        s=lock["settings"][method]
        checks.append([method,s["k"],s["weight"],s["step"]])
    probe = selected.set_index("method")
    boot = []
    for method,label in zip(METHODS[2:],NAMES[2:]):
        for metric,metric_name in [("RadGraph_ER_F1","RadGraph ER F1"),("clinical","13 类临床一致性")]:
            delta=probe.loc[method,metric]-probe.loc["final_d",metric]
            low,high=intervals[method]["vs_final_d"][metric]
            boot.append([label,metric_name,f"{delta:+.4f}",f"[{low:+.4f}, {high:+.4f}]"])
    baseline=values.loc["final_d"]
    direct=values.loc["radgraph"]
    extra=values.loc["radgraph_with_polarity"]
    subgroup_table=[]
    for method in METHODS:
        g=group.loc[group.method.eq(method)].set_index("group")
        subgroup_table.append([NAMES[METHODS.index(method)],f"{g.loc['has_positive','RadGraph_ER_F1']:.4f}",
                               f"{g.loc['no_positive','RadGraph_ER_F1']:.4f}",f"{g.loc['has_positive','mode_share']:.2%}",
                               f"{g.loc['no_positive','mode_share']:.2%}"])
    inspect_data = pd.read_csv(RUN/"val_most_frequent_seed42.csv",dtype={"uid":str}).set_index("method")
    most = inspect_data.loc["radgraph"]
    same_baseline = inspect_data.loc["final_d","uid"] == most["uid"]
    base_count = int(inspect_data.loc["final_d","count"])
    if same_baseline:
        mode_note=(f"种子 42 下，两者最常返回的候选都是 UID {most['uid']}，"
                   f"以 “No acute cardiopulmonary abnormality” 开头。RadGraph 辅助把这份报告排在 "
                   f"{most['count']}／507 个病例的首位，原 D 为 {base_count}／507。")
    else:
        mode_note=(f"种子 42 下，RadGraph 辅助最常返回的报告出现在 {most['count']}／507 个病例的首位。"
                   f"原 D 最常返回的一份报告出现在 {base_count}／507 个病例的首位。")
    headers=["方法","RadGraph ER F1 ↑","RadGraph Complete F1 ↑","BERTScore F1 ↑","临床分 ↑","阳性保留 ↑",
             "阴性保留 ↑","阳性→明确阴性 ↓","阴性→阳性 ↓","UID R@5 ↑","最常见首位占比 ↓"]
    report=[
        "# RadGraph 监督对 Final D 的影响",
        "",
        f"在 507 个验证病例上，RadGraph 辅助把 Top‑1 RadGraph ER F1 从 **{baseline.RadGraph_ER_F1:.4f}** 提高到 **{direct.RadGraph_ER_F1:.4f}**，"
        f"同时把 13 类临床一致性从 **{baseline.clinical:.4f}** 降到 **{direct.clinical:.4f}**。"
        f"阳性保留率下降，首位报告也更集中。额外加极性惩罚后，临床分回升到 **{extra.clinical:.4f}**，仍低于原 D。",
        "",
        "## 架构和训练",
        "",
        "从冻结的 Final D 权重起步，保留两幅胸片的 50／50 融合、冻结的 BiomedCLIP 双编码器和 512 × 512 线性投影。"
        "保留原有的全候选软目标交叉熵。每批额外在模型当时排得最高的 K 份合格报告中，"
        "以固定的 RadGraph ER 分数构造软目标，计算第二个交叉熵。额外极性惩罚版本对含任一明确相反标签的候选再扣 0.25。"
        "两个分布都在其对应的候选上归一化。辅助项使用 0.10 的目标温度，学生温度为 0.07。"
        "Top‑K 的索引和目标分数固定，候选余弦分数参与反向传播，AdamW 只更新 W。",
        "",
        "RadGraph‑XL 在本地标注了 2,362 个 TRAIN 检查的 1,944 份不同文本。"
        "训练候选按规范化文本去重，对每个查询排除同组和同文候选。批量计算的 ER 与官方评分函数核对了 3,944 个报告对。"
        "同分的辅助目标给该查询零辅助权重。 [RadGraph‑XL](https://physionet.org/content/radgraph-xl/1.0.0/)",
        "",
        "完整的候选数、辅助权重和训练步数先在 TRAIN 内按数据组及规范化文本做三折选择。"
        "每折用该折训练数据重建初始 W，再继续训练，以免把原 W 已看过的病例用于折内选参。"
        "三折比较 12 个辅助设置及同条件对照，并检查了 75、200、450 步。"
        "设置锁定后，从同一份原始 D 权重用全量 TRAIN 和四个种子重训。"
        "对照沿用原损失，使用相同的学习率、批次顺序和额外步数。",
        "",
        markdown_table(["方法","K","辅助项权重","继续训练步数"],checks),
        "",
        "## 507 个 VAL 病例的表现",
        "",
        "原 Final D 为部署权重的单次测量，其余行是四个配对种子的均值。Top‑1 指标排除同组和同文候选。"
        "整库 UID Recall@5 保留原报告作为候选。验证集在项目中已使用多次。",
        "",
        markdown_table(headers,rows),
        "",
        "### 同一随机种子 42 的配对差值",
        "",
        "下表是新模型减原 Final D。区间由 6,000 次按数据组重抽样得到，条件为固定的验证报告库和已保存权重。"
        "RadGraph ER 同时用于这次的训练和评价，Complete F1 使用更严格的实体与关系匹配，两个分数共享自动图标注。",
        "",
        markdown_table(["方法","指标","差值","配对 95% 区间"],boot),
        "",
        "### 结果集中在哪些病例",
        "",
        "下面按参考报告有无至少一个自动标为阳性的发现分组。VAL 有 158 个病例带阳性标签，349 个无阳性标签。",
        "",
        markdown_table(["方法","有阳性组 ER","无阳性组 ER","有阳性组最常见报告占比","无阳性组最常见报告占比"],subgroup_table),
        "",
        mode_note,
        "",
        "这轮实验说明，直接优化图匹配可以提高图指标和少量语义分数，同时可能让模型偏向常见模板。"
        "正负翻转的两个方向并未一起改善，且阳性发现保留下降。按照项目同时看语义与医学判断的目标，"
        "实验结果支持继续使用原 D。此次仅在历史 VAL 做比较，部署权重和主 Notebook 经校验一致，历史 TEST 结果沿用既有评估。",
        "",
        link("四种子逐项指标",RUN/"val_all_seeds.csv")+" · "+
        link("阈值与配置搜索",RUN/"inner_selection.csv")+" · "+
        link("配对分析",RUN/"val_paired_intervals.json")+" · "+
        link("训练好的 W",RUN/"checkpoints"),
        "",
        "## 复现",
        "",
        "在项目目录、原 Conda 环境下运行。RadGraph 标注使用本地缓存，运行程序会另存训练结果。",
        "",
        "```text",
        "python experiments/radgraph_guided/prepare_graphs.py",
        "python experiments/radgraph_guided/experiment.py all",
        "python experiments/radgraph_guided/summarize.py",
        "```",
    ]
    (HERE/"RESULTS.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print(group.round(5).to_string(index=False))


if __name__=="__main__":
    main()
