"""Chart every named result from the comparable report-retrieval experiments."""
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fonts
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = ROOT / "outputs/dual_view_retrieval/runs"
LOCAL = "local_evidence_20261201/"
OUT = HERE / "comparison"
CORE = ["clinical", "RadGraph_ER_F1", "pos_keep", "concentration"]
SECONDARY = ["BERTScore_F1", "uid_r5"]
BASELINE = "D · 原 Final D"
ROUTER = "按病例选择策略"
LABELS = {
    "A": "A · 冻结正位", "B": "B · 正位 + 临床投影", "C": "C · 冻结双视图", "D": BASELINE,
    "V3_D": "14 · V3 D_semantic", "residual": "5:5 + 残差",
    "findings": "临床发现重排", "specificity": "候选特异性校准",
    "varied_top5": "多样性 Top-5", "finding_top5": "发现引导 Top-5",
    "continuation": "继续训练原损失", "positive_reward": "阳性保留损失",
    "repetition_loss": "报告去重复损失", "joint_loss": "阳性保留 + 去重复损失",
    "graph_plus_clinical": "图元素与临床发现预测", "graph_atoms": "全局图元素预测",
    "adaptive_atoms": "按病例调整图信号权重",
    "neighbors_only": "相似病例投票", "neighbors_with_D": "相似病例投票 + D",
    "direct_utility": "直接学习匹配质量", "direct_utility_plus_D": "直接学习匹配质量 + D",
    "weighted_joint": "联合排序", "clinically_constrained": "带临床约束的联合排序",
    "unrestricted": "候选背景分数校准", "clinical_guard": "背景校准 + 临床筛选",
    "balance": "按报告类型调整图谱分数",
    "paired_only": "视图掩码模型 · 双视图", "augmented": "视图掩码模型 · 加入单视图",
    "ensemble": "学习排序层 · 三种子集成", "expected_graph_only": "仅预期图谱匹配",
    "router": ROUTER,
    "supervised_neighbors": "学习胸片间相似度", "raw_neighbors": "冻结向量找相似胸片",
    "typed_semantic_graph": "保留极性的实体语义核", "exact_control": "精确实体对照",
    "paired_masked": "双视图训练与随机遮挡", "extra_fit": "单视图只加入训练",
    "extra_fit_bank": "单视图加入训练与邻居库",
    "metric_ridge": "影像空间核回归", "shared": "共享影像空间", "separate": "图谱与临床各自学习距离",
    "control": "线性 D 重训", "view_weight": "可变视图比例", "view_specific": "正侧位分别投影",
    "view_dropout": "随机屏蔽视图", "whole_frame": "保留全图边缘", "patch_mean": "全图 + 图块均值",
    "sections": "Findings / Impression 分段", "rare_findings": "少见阳性加权",
    "polarity_cost": "调整极性与目标温度", "hard_negative": "临床困难负样本",
    "weight_average": "训练轨迹权重平均", "visual_lora": "视觉 LoRA", "text_lora": "文本 LoRA",
    "both_lora": "视觉 + 文本 LoRA", "clinical_axes": "13 类临床方向",
    "neighbor": "相似训练胸片报告辅助", "hub_penalty": "降低高频候选排名",
    "optimizer": "优化器参数搜索", "gentle_axes": "减弱临床方向",
    "shortlist_axes": "候选内按临床方向重排", "bounded_axes": "限制临床分的改变量",
    "seed_soup": "三个种子权重平均", "matched_control": "图监督等步数对照",
    "radgraph": "RadGraph 指导训练", "radgraph_with_polarity": "RadGraph + 极性指导训练",
}
LABELS.update({f"ratio_{i}0": f"{i}:{10-i}" + (" · 同流程重训" if i == 5 else "") for i in range(1, 10)})
RAW_NAMES = {
    "clinical_score": "clinical", "radgraph_er": "RadGraph_ER_F1",
    "reference_positive_preservation": "pos_keep", "most_frequent_top1_share": "concentration",
}


def read(relative):
    return pd.read_csv(RUNS / relative).rename(columns=RAW_NAMES)


def collect(frame, source, group, names, labels=None, suffix=""):
    records = []
    for _, row in frame.iterrows():
        key = row[names]
        label = (labels or {}).get(key, LABELS.get(key, key))
        values = {metric: row.get(metric) for metric in CORE + SECONDARY}
        if not all(pd.notna(values[metric]) and np.isfinite(values[metric]) for metric in CORE):
            raise ValueError(f"Missing common scores in {source}: {key}")
        records.append(dict(name=label + suffix, experiment=group, source=(RUNS / source).relative_to(ROOT).as_posix(),
                            **values))
    return records


def history_test():
    fusion = "fusion_residual_extended_20261130/test_all.csv"
    old = "arch_7d140f9ace32/refine_1cb1e9a1bd54/final/comparison.csv"
    finding = "finding_aware_20261130/test_results.csv"
    graphs = LOCAL + "test/comparison.csv"
    route = LOCAL + "specialist_router/test/comparison.csv"
    supervised = "supervised_neighbors_20261201/test/comparison.csv"
    transfer = LOCAL + "dual_metric_neighbors/test/comparison.csv"
    indexed = LOCAL + "index_supervised_neighbors/test/comparison.csv"
    shared = LOCAL + "shared_view_metric/test/comparison.csv"
    native = LOCAL + "native_multiscale_metric/test/comparison.csv"
    phrases = "localized_phrases_20261201/test/comparison.csv"
    table = read(fusion)
    early = read(old)
    v3 = early[(early.model == "V3_D") & (early.gallery == "different_reports")].copy()
    v3["uid_r5"] = early[(early.model == "V3_D") & (early.gallery == "full")]["R@5"].iloc[0]
    return (
        collect(table.iloc[:4], fusion, "ABCD 基线", "method")
        + collect(v3, old, "历史版本", "model")
        + collect(table.iloc[4:], fusion, "融合比例与残差", "method")
        + collect(read(finding).query("method != 'Final_D'"), finding, "报告排序", "method")
        + collect(read(graphs).query("method != 'Final_D'"), graphs, "近期探索", "method")
        + collect(read(route).query("method == 'Specialist Router'"), route, "近期探索", "method",
                  {"Specialist Router": ROUTER})
        + collect(read(supervised).query("method == 'supervised_neighbors'"), supervised, "近期探索", "method")
        + collect(read(transfer).query("method == 'metric_ridge'"), transfer, "近期探索", "method")
        + collect(read(indexed).query("method == 'three_metric_ensemble'"), indexed, "近期探索", "method",
                  {"three_metric_ensemble":"三种子影像相似度集成"})
        + collect(read(shared).query("method != 'Final D'"), shared, "收尾实验", "method",
                  {"clinical_consensus_only":"双视图临床共享表示"})
        + collect(read(phrases).query("method != 'Final D'"), phrases, "收尾实验", "method",
                  {"unscoped_phrases":"局部短语匹配"})
        + collect(read(native).query("method != 'Final D'"), native, "收尾实验", "method",
                  {"native_side_differences":"原图局部差值"})
    )


def recent_val():
    def part(path, group, rows=None, key="method", names=None, suffix=""):
        relative = LOCAL + path
        table = read(relative)
        if rows is not None:
            table = table.query(rows)
        return collect(table, relative, group, key, names, suffix)

    region = LOCAL + "region/val.csv"
    spatial = LOCAL + "spatial_atoms/val.csv"
    regional = read(region)
    reg_mean = regional[regional.method.eq("learned")].mean(numeric_only=True).to_dict()
    reg_mean.update(method="trained_mean")
    regional = pd.concat([regional.query("method != 'learned'"), pd.DataFrame([reg_mean])], ignore_index=True)
    s = read(spatial).query("regime >= 0").mean(numeric_only=True).to_frame().T.assign(method="spatial_mean")
    calibration = "utility_calibration_20261201/val.csv"
    prior = "conditional_graph_prior_20261201/val.csv"
    supervised = "supervised_neighbors_20261201/val.csv"
    masked = "masked_neighbors_20261201/val.csv"
    return (
        collect(regional.iloc[[0]], region, "基线", "method", {"Final_D": BASELINE})
        + collect(regional.iloc[1:], region, "区域与文本匹配", "method",
                  {"trained_mean": "区域 / 句子匹配 · 训练均值", "untrained": "区域 / 句子匹配 · 冻结"})
        + part("atoms/val.csv", "图元素预测", "method != 'Final_D'")
        + collect(s, spatial, "图元素预测", "method", {"spatial_mean": "区域图元素预测 · 三种子均值"})
        + part("adaptive/val.csv", "图元素预测")
        + part("neighbor_reports_clean/val.csv", "相似病例投票")
        + collect(read(calibration).query("method != 'Final_D'"), calibration, "候选校准", "method")
        + collect(read(prior).query("method == 'balance'"), prior, "候选校准", "method")
        + part("augment_utility/val.csv", "直接匹配 · 双视图对照", "data == 'paired'")
        + part("augment_utility/val.csv", "直接匹配 · 加 366 例单视图", "data == 'augmented'")
        + part("masked_heads/val_means.csv", "视图掩码 · 三种子均值", "arm != 'final_d'", key="arm")
        + part("learned_ranker/val.csv", "病例排序", "method == 'ensemble'")
        + part("specialist_router/val.csv", "病例排序", "method in ('router', 'expected_graph_only')")
        + part("entity_semantics/typed_kernel/val.csv", "图谱实体语义")
        + collect(read(supervised).query("method != 'Final_D'"), supervised, "胸片间学习相似度", "method")
        + collect(read(masked).query("method != 'Final_D'"), masked, "胸片间学习相似度", "method")
        + part("dual_metric_neighbors/val.csv", "影像距离对照", "method != 'Final_D'")
        + part("finding_router/val.csv", "病例选择", "method == 'ensemble'",
               names={"ensemble": "预测发现保留与极性错误"})
    )


def earlier_val():
    fusion = "fusion_residual_extended_20261130/val_means.csv"
    followup = "biomedclip_followup_20261122/validation/family_means.csv"
    fixed = "biomedclip_followup_20261122/fixed_W/results.csv"
    graphs = "radgraph_guided_20261125/val_seed_means.csv"
    findings = "finding_aware_20261130/val_means.csv"
    first = "clinical_copy_20261120/plan_260b2b66527c/comparison.csv"
    initial = read(first).query("gallery == 'different_reports' and model != 'D'")
    found = read(findings).query("family != 'Final_D'").copy()
    found["model"] = [LABELS[name] + (f" · {step} 步" if step else "")
                       for name, step in zip(found.family, found.step, strict=True)]
    old = collect(read(fusion).query("method == 'D'"), fusion, "基线", "method")
    architecture = ROOT / "architecture_training_20261120/FINAL_REPORT_RESULTS.md"
    selected_weights = []
    for line in architecture.read_text(encoding="utf-8").splitlines():
        match = re.match(r"\| \[([^]]+)\]\([^)]*\) \| ([\d.]+) \| (.+?) \| ([\d.]+) \| ([\d.]+)% \|", line)
        if match:
            name, clinical, check, graph, modal = match.groups()
            selected_weights.append(dict(name=name + (" · 第 0 步" if "第 0 步" in check else ""),
                                experiment="旧结构比较 · β=0 选定权重", source=architecture.relative_to(ROOT).as_posix(),
                                clinical=float(clinical), RadGraph_ER_F1=float(graph),
                                pos_keep=np.nan, concentration=float(modal)/100, BERTScore_F1=np.nan, uid_r5=np.nan))
    if len(selected_weights) != 13:
        raise ValueError("Historical architecture table is incomplete")
    return (
        old + collect(initial, first, "临床目标初次比较", "model", {"B": "B · 初次临床投影"})
        + collect(read(fusion).query("method != 'D'"), fusion, "融合比例与残差 · 四种子均值", "method")
        + collect(read(graphs).query("method != 'final_d'"), graphs, "图监督训练 · 四种子均值", "method")
        + collect(found, findings, "发现与重复惩罚", "model"),
        old + collect(read(followup).query("family != 'deployed'"), followup, "重新训练 · 多种子均值", "family")
        + collect(read(fixed).query("method != 'control'"), fixed, "固定原 D 权重", "method"),
        old + selected_weights,
    )


def local_evidence_val():
    clinical = LOCAL + "prompt_findings/val.csv"
    blend = LOCAL + "finding_probability_fusion/val.csv"
    moments = LOCAL + "region_moments/val_retrieval.csv"
    tail = LOCAL + "visual_tail_clinical/val.csv"
    prototypes = "report_prototypes_20261201/val.csv"
    return (
        collect(read(clinical).query("method == 'Final_D'"), clinical, "基线", "method", {"Final_D": BASELINE})
        + collect(read(clinical).query("method == 'neighbor_baseline'"), clinical, "基线", "method",
                  {"neighbor_baseline": LABELS["supervised_neighbors"]})
        + collect(read(clinical).query("seed == -1"), clinical, "影像提示 · 三种子集成", "method",
                  {"global": "全图影像", "prompt": "全图和局部影像提示"})
        + collect(read(blend), blend, "校准阳性与阴性概率", "method",
                  {"likelihood_blend":"按发现校准概率融合", "logistic_stack":"逻辑回归融合"})
        + collect(read(moments).query("method in ('global_only','global_plus_regions')"), moments,
                  "区域特征统计", "method", {"global_only":"全图统计探针", "global_plus_regions":"全图与区域统计探针"})
        + collect(read(tail).query("seed == -1 and mode != 'Final_D'"), tail,
                  "视觉尾部 · 三种子集成", "mode", {"frozen_tail":"冻结尾部", "attention_lora":"微调末层注意力"})
        + collect(read(prototypes).query("method != 'Final_D'"), prototypes, "报告图像原型", "method",
                  {"support":"支持病例原型", "support_minus_near_misses":"支持与矛盾病例原型"})
    )


def vote_val():
    condition = LOCAL + "finding_conditional_neighbors/val.csv"
    vote = LOCAL + "report_vote_training/val.csv"
    candidates = LOCAL + "candidate_tournament/val.csv"
    joint = "joint_residual_metric_20261201/val.csv"
    indexed = LOCAL + "index_supervised_neighbors/val.csv"
    tournament = read(candidates)
    return (
        collect(read(condition).query("method == 'Final_D'"), condition, "基线", "method", {"Final_D":BASELINE})
        + collect(read(condition).query("method == 'neighbor'"), condition, "基线", "method",
                  {"neighbor":LABELS["supervised_neighbors"]})
        + collect(read(condition).query("method == 'conditional' and seed == -1"), condition,
                  "训练病例投票 · 三种子集成", "method", {"conditional":"按发现学习影像距离"})
        + collect(read(vote).query("method == 'end_to_end_vote' and seed == -1"), vote,
                  "训练病例投票 · 三种子集成", "method", {"end_to_end_vote":"用报告排名训练影像投票"})
        + collect(read(indexed).query("method != 'Final_D' and seed == -1"), indexed,
                  "训练病例投票 · 三种子集成", "method",
                  {"paired_control":"只用报告监督", "label_index":"附加 TRAIN 索引标签监督"})
        + collect(tournament[tournament.method.str.contains("tournament|disagreement")],
                  candidates, "候选两两比较", "method",
                  {"uniform_tournament":"两两比较", "uniform_tournament_clinical_guard":"两两比较 + 临床过滤",
                   "same_labels_disagreement":"加重同标签分歧",
                   "same_labels_disagreement_clinical_guard":"加重同标签分歧 + 临床过滤"})
        + collect(read(joint).query("method != 'Final_D'"), joint, "残差嵌入训练", "method",
                  {"image_projection":"训练影像映射","dual_projection":"训练影像与报告映射",
                   "clinical_geometry":"加入图谱与矛盾监督", "clinical_geometry_whitened":"加入共享白化"})
    )


def view_val():
    native = LOCAL + "native_multiscale_metric/val.csv"
    shared = LOCAL + "shared_view_metric/val.csv"
    phrases = "localized_phrases_20261201/val.csv"
    return (
        collect(read(native).query("method == 'Final_D'"), native, "基线", "method", {"Final_D":BASELINE})
        + collect(read(native).query("method != 'Final_D' and seed == -1"), native, "原始影像裁剪", "method",
                  {"center":"中心裁剪", "native_full":"加入保留比例的全图",
                   "native_tiles":"加入四块局部平均", "native_side_differences":"保留左右及上下差异"})
        + collect(read(shared).query("method != 'Final_D' and seed == -1"), shared, "双视图共享表示", "method",
                  {"image_consensus":"只用影像监督", "clinical_consensus":"报告监督 + 保留原影像",
                   "clinical_consensus_only":"报告监督的共享表示"})
        + collect(read(phrases).query("method != 'Final_D'"), phrases, "区域图谱短语", "method",
                  {"unscoped_phrases":"局部短语匹配", "localized_phrases":"局部短语匹配 + 解剖范围"})
    )


def legacy_val():
    archive = ROOT / "history/2026-11-09_before_D_semantic"
    source = archive / "source/MODEL_SUMMARY.md"
    registry = archive / (
        "artifacts/outputs/dual_view_retrieval/runs/adaptation_v4_20261107/val/clinical_registry_v5.csv")
    names = ["历史 D_all", "rich_211", "V16 · 003", "V17 · decision17_309", "V19 · raddino19_279"]
    lines = [line.replace("*", "").split("|")[2:7] for line in source.read_text(encoding="utf-8").splitlines()
             if line.startswith("|") and any(key in line for key in
                ("历史 `D_all`", "`rich_211` |", "V16 `003` |", "V17 `decision17_309`", "V19 `raddino19_279`，"))]
    if len(lines) != len(names):
        raise ValueError("The legacy summary table changed")
    records = []
    for name, values in zip(names, lines, strict=True):
        micro, _, positives, _, graph = [float(s.strip().rstrip("%")) for s in values]
        records.append(dict(name=name, experiment="早期临床实验", source=source.relative_to(ROOT).as_posix(),
                            mention_micro_F1_13=micro, pos_keep=positives/100, RadGraph_ER_F1=graph))
    head = pd.read_csv(registry, low_memory=False).set_index("method").loc["head_023"]
    records.append(dict(name="head_023", experiment="早期临床实验", source=registry.relative_to(ROOT).as_posix(),
                        mention_micro_F1_13=head.mention_micro_F1_13,
                        pos_keep=head.reference_positive_preservation_13, RadGraph_ER_F1=head.radgraph_ER_F1,
                        uid_r5=head["UID_R@5_descriptive"]))
    path = "semantic_fusion_v3/D_semantic_01_00/evaluation_v2/comparison.csv"
    labels = {"D_semantic": LABELS["V3_D"], "Frozen_dual": LABELS["C"],
              "Frozen_frontal": LABELS["A"], "Random": "随机"}
    for row in read(path).to_dict("records"):
        records.append(dict(name=labels[row["method"]], experiment="早期 V3 · 全候选库",
                            source=(RUNS / path).relative_to(ROOT).as_posix(),
                            pos_keep=row["pos_keep"], RadGraph_ER_F1=row["RadGraph_ER_F1"], uid_r5=row["R@5"]))
    return records


def font():
    windows_font = Path("C:/Windows/Fonts/msyh.ttc")
    if windows_font.exists():
        fonts.fontManager.addfont(windows_font)
        return fonts.FontProperties(fname=windows_font).get_name()
    for family in ("Noto Sans CJK SC", "Microsoft YaHei", "SimHei"):
        if family in fonts.get_font_names():
            return family
    raise RuntimeError("Install a CJK font to render the chart labels")


def chart(records, filename, title, subtitle, footer, *, secondary=False, custom_panels=None):
    fore, faint, lines, bg = "#142434", "#617286", "#E3EAF1", "#FAFCFE"
    colors = {"base": "#52408C", "router": "#007F77", "other": "#35648F"}
    panels = [
        ("clinical", "临床一致性 ↑", .50, (0, .65)),
        ("RadGraph_ER_F1", "RadGraph ER F1 ↑", .35, (0, .43)),
        ("pos_keep", "阳性保留率 ↑", None, (0, .69)),
        ("concentration", "最高频首位占比 ↓", None, (0, .90)),
    ]
    if secondary:
        panels += [("BERTScore_F1", "BERTScore F1 ↑", None, (.87, .923)),
                   ("uid_r5", "UID Recall@5 ↑", None, (0, .095))]
    if custom_panels is not None:
        panels = custom_panels
    groups = []
    last = None
    y = 0
    for record in records:
        if record["experiment"] != last:
            groups.append((y, record["experiment"]))
            last = record["experiment"]
            y += .92
        record["position"] = y
        y += 1
    width = 16.0 if secondary else 12.8
    height = 2.25 + y * .26
    fig, axes = plt.subplots(1, len(panels)+1, figsize=(width, height), sharey=True,
                             gridspec_kw={"width_ratios": [1.9] + [1] * len(panels), "wspace": .11})
    fig.patch.set_facecolor(bg)
    fig.subplots_adjust(left=.047, right=.975, top=1-1.42/height, bottom=.83/height)
    fig.text(.047, 1-.36/height, title, fontsize=21, weight="bold", color=fore, va="top")
    fig.text(.047, 1-.89/height, subtitle, fontsize=9.2, color=faint, va="top")
    fig.text(.047, .24/height, footer, fontsize=8.6, color=faint, va="bottom")
    axes[0].set_ylim(y-.30, -.45)
    for ax in axes:
        ax.set_facecolor(bg)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.tick_params(axis="x", labelsize=8, color=faint, labelcolor=faint, length=0)
        for record in records:
            if record["name"] in (BASELINE, ROUTER):
                tone = "#F0EDF8" if record["name"] == BASELINE else "#E4F5F0"
                ax.axhspan(record["position"]-.43, record["position"]+.43, color=tone, zorder=1)
        for line, _ in groups:
            ax.axhline(line+.36, lw=.8, color=lines)
    axes[0].set_xticks([])
    for line, text in groups:
        axes[0].text(.02, line, text, color=faint, fontsize=8.7, va="center", weight="bold")
    for record in records:
        highlight = record["name"] in (BASELINE, ROUTER)
        axes[0].text(.045, record["position"], record["name"], color=fore, fontsize=9.5,
                     va="center", weight="bold" if highlight else "normal")
    for ax, (metric, label, target, limits) in zip(axes[1:], panels, strict=True):
        ax.set_xlim(*limits)
        ax.set_title(label, loc="left", fontsize=10, color=fore, weight="bold", pad=9)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        if metric == "BERTScore_F1":
            ax.set_xticks([.88, .9, .92])
        if metric == "uid_r5":
            ax.set_xticks([.00, .02, .04, .06, .08])
        ax.grid(axis="x", color=lines, lw=.6, zorder=0)
        if target is not None:
            ax.axvline(target, color="#BC6C36", ls=(0, (4, 3)), lw=1.1, zorder=2)
        for record in records:
            value, pos = record.get(metric), record["position"]
            if pd.isna(value):
                ax.text(limits[0]+.05*(limits[1]-limits[0]), pos, "—", color=faint, va="center", fontsize=8)
                continue
            color = colors["base" if record["name"] == BASELINE else "router" if record["name"] == ROUTER else "other"]
            ax.scatter(value, pos, s=22, color=color, edgecolors=bg, lw=.45, zorder=4)
            ax.text(value+.035*(limits[1]-limits[0]), pos, f"{100*value:.2f}", color=color,
                    va="center", fontsize=8.1)
    destination = OUT / f"{filename}.png"
    fig.savefig(destination, dpi=172, facecolor=bg)
    plt.close(fig)
    print(f"{filename}: {len(records)} rows", flush=True)


def main():
    plt.rcParams.update({"font.family": font(), "axes.unicode_minus": False})
    OUT.mkdir(exist_ok=True)
    score_note = "虚线是目标（临床一致性 50%，RadGraph ER F1 35%）。首位占比越低，检索越少集中在同一份报告。"
    test, recent = history_test(), recent_val()
    early, followup, architectures = earlier_val()
    figures = [
        ("test_models", test, "历史 TEST · 模型对比", "507 例胸片 · 内容指标对比不同报告 · UID Recall@5 使用全库",
         score_note + "  — 表示未测。", True),
        ("val_recent_models", recent, "VAL · 近期探索", "507 例胸片 · 同口径 Top-1 · 单视图对照使用同一套训练设置",
         score_note + "  单视图只加入训练。", False),
        ("val_local_evidence_models", local_evidence_val(), "VAL · 局部影像与末层微调",
         "507 例胸片 · 同口径 Top-1 · 模型在 TRAIN 三折中选参", score_note, False),
        ("val_vote_models", vote_val(), "VAL · 病例度量与候选比较",
         "507 例胸片 · 同口径 Top-1 · 使用 TRAIN 分组选择配置", score_note, False),
        ("val_view_models", view_val(), "VAL · 原图裁剪、视图共享和区域短语",
         "507 例胸片 · 同口径 Top-1 · 裁剪和共享表示均为三种子集成", score_note, False),
        ("val_prior_models", early, "VAL · 融合、图监督与发现实验", "507 例胸片 · 同口径 Top-1 · 多种子实验使用记录的均值",
         score_note, False),
        ("val_biomedclip_models", followup, "VAL · BiomedCLIP 微调与固定权重对照",
         "507 例胸片 · 同口径 Top-1 · 两组分别为重新训练和固定原 D 权重", score_note, False),
        ("val_old_architectures", architectures, "VAL · 旧结构对照",
         "β=0 的选定权重。标为第 0 步的结构复用了原 Final D 的输出。",
         score_note + "  — 表示汇总表未记录。", False),
    ]
    rows = []
    for filename, records, title, subtitle, footer, secondary in figures:
        chart(records, filename, title, subtitle, footer, secondary=secondary)
        rows.extend({**{k: v for k, v in r.items() if k != "position"}, "panel": filename} for r in records)
    archive = legacy_val()
    chart(archive, "archive_models", "早期归档 · 原始评价口径",
          "包含阶段代表模型与曾讨论的 head_023、14 V3 D_semantic。",
          "旧 micro-F1 和现行临床一致性指标定义不同。早期全候选库与现行不同报告库的得分应各自解读。 — 表示未测或缺失。",
          custom_panels=[("mention_micro_F1_13", "旧 13 类 micro-F1 ↑", None, (0, .68)),
                         ("RadGraph_ER_F1", "RadGraph ER F1 ↑", None, (0, .43)),
                         ("pos_keep", "阳性保留率 ↑", None, (0, .75)),
                         ("uid_r5", "UID Recall@5 ↑", None, (0, .105))])
    rows.extend({**{k: v for k, v in r.items() if k != "position"}, "panel": "archive_models"} for r in archive)
    pd.DataFrame(rows).to_csv(OUT / "model_scores.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
