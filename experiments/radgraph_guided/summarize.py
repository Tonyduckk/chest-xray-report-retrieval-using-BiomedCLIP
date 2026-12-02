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
NAMES = ["Original Final D","Original loss, 200 more updates","RadGraph auxiliary loss","RadGraph plus polarity penalty"]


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


def main(notebook_path=ROOT/"Chest_Xray_Retrieval.ipynb"):
    protocol = json.loads(read_json(RUN/"protocol.json"))
    if protocol["main_notebook_sha256"] != file_digest(notebook_path):
        raise ValueError("Use the original notebook recorded in the run protocol to rebuild this report")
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
        for metric,metric_name in [("RadGraph_ER_F1","RadGraph ER F1"),("clinical","13-finding clinical agreement")]:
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
        mode_note=(f"With seed 42, both methods returned the same report most often. "
                   f"RadGraph guidance ranked it first for "
                   f"{most['count']}/507 queries, compared with {base_count}/507 for Original D.")
    else:
        mode_note=(f"With seed 42, the most common RadGraph-guided result was first for {most['count']}/507 queries. "
                   f"The most common Original D result was first for {base_count}/507.")
    headers=["Method","RadGraph ER F1 ↑","RadGraph Complete F1 ↑","BERTScore F1 ↑","Clinical agreement ↑","Positive preservation ↑",
             "Explicit-negative preservation ↑","Positive → explicit negative ↓","Explicit negative → positive ↓","UID R@5 ↑","Most frequent top-1 share ↓"]
    report=[
        "# Effect of RadGraph supervision on Final D",
        "",
        f"On 507 validation studies, RadGraph guidance raised top-1 RadGraph ER F1 from **{baseline.RadGraph_ER_F1:.4f}** to **{direct.RadGraph_ER_F1:.4f}** "
        f"while clinical agreement across 13 findings fell from **{baseline.clinical:.4f}** to **{direct.clinical:.4f}**. "
        f"Positive preservation fell and first-ranked reports became more concentrated. The polarity penalty partially recovered clinical agreement to **{extra.clinical:.4f}**.",
        "",
        "## Architecture and training",
        "",
        "Initialize from Final D and retain equal-weight dual views, frozen BiomedCLIP, and a 512 × 512 linear projection. "
        "Keep the original full-candidate soft-target cross-entropy. For each batch, select the model's K highest-scoring eligible reports and "
        "use their fixed RadGraph ER scores to build a second target distribution. The polarity variant applies an extra 0.25 penalty when a candidate has any explicit reversal. "
        "Both targets normalize within their respective candidate sets. The auxiliary target temperature is 0.10 and the student temperature is 0.07. "
        "Top-K indices and target scores remain fixed while gradients flow through cosine scores to W, which AdamW updates.",
        "",
        "Local RadGraph-XL annotated 1,944 distinct reports from 2,362 TRAIN studies. "
        "Deduplicate by normalized text and exclude same-group or identical-text candidates. The batched ER scorer was checked against the official scorer on 3,944 pairs. "
        "A tied auxiliary target contributes zero auxiliary weight. [RadGraph-XL](https://physionet.org/content/radgraph-xl/1.0.0/)",
        "",
        "Choose the shortlist size, auxiliary weight, and training step using three folds within TRAIN, grouping by study group and normalized text. "
        "Rebuild the starting W on each fold's training studies before continuation so that its validation cases are held out. "
        "Compare 12 auxiliary settings and matched controls at 75, 200, and 450 updates. "
        "After locking the settings, train four seeds on all TRAIN studies from the original D. "
        "The continued-training control keeps the original loss and matches the learning rate, batch order, and number of updates.",
        "",
        markdown_table(["Method","K","Auxiliary weight","Additional updates"],checks),
        "",
        "## VAL results on 507 studies",
        "",
        "Original Final D is a single deployed checkpoint. The other rows average four paired seeds. Top-1 metrics exclude same-group and identical-text reports. "
        "Full-gallery UID Recall@5 includes the original candidate. The validation split has been reused within the project.",
        "",
        markdown_table(headers,rows),
        "",
        "### Paired differences for seed 42",
        "",
        "Each difference is the variant minus Original Final D. Intervals use 6,000 paired study-group resamples with the gallery and checkpoints fixed. "
        "RadGraph ER supplies training supervision and an evaluation metric. Complete F1 uses stricter matching on the same automatic graph annotations.",
        "",
        markdown_table(["Method","Metric","Difference","Paired 95% CI"],boot),
        "",
        "### Performance by reference-positive subgroup",
        "",
        "Group queries by whether their reference has at least one automatically labeled positive finding. VAL has 158 cases with a positive and 349 without one.",
        "",
        markdown_table(["Method","ER with positives","ER without positives","Top-1 share with positives","Top-1 share without positives"],subgroup_table),
        "",
        mode_note,
        "",
        "Direct graph supervision improved ER and slightly improved some text scores, while retrieval concentrated more on common report templates. "
        "Positive preservation declined and the two reversal rates did not improve together. The project therefore retained Original D. "
        "This comparison uses historical VAL, the original deployment checkpoint, and existing TEST evidence.",
        "",
        link("Local four-seed results",RUN/"val_all_seeds.csv")+" · "+
        link("Local configuration search",RUN/"inner_selection.csv")+" · "+
        link("Local paired comparison",RUN/"val_paired_intervals.json")+" · "+
        link("Local trained projections",RUN/"checkpoints"),
        "",
        "## Reproduction",
        "",
        "Run the commands from the repository root in the project Conda environment. RadGraph annotations are cached locally and the experiment writes a separate run directory.",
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
