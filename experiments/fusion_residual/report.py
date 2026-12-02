"""Build the Chinese experiment report and its test comparison figure."""

import json
import math
from pathlib import Path
from statistics import stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "outputs/dual_view_retrieval/runs/fusion_residual_extended_20261130"
ABCD = ("A", "B", "C", "D")
FRONT_SHARES = tuple(range(10, 100, 10))
FUSIONS = tuple(f"ratio_{share}" for share in FRONT_SHARES)
NEW_METHODS = (*FUSIONS, "residual")
ORIGINAL_REPORT = ROOT / "architecture_training_20261120/FINAL_REPORT_RESULTS.md"
LABELS = {
    "A": "A · 冻结正位",
    "B": "B · 正位 + 临床投影",
    "C": "C · 冻结双图",
    "D": "D · 当前 Final D",
    **{f"ratio_{share}": f"{share // 10}:{10 - share // 10}" for share in FRONT_SHARES},
    "ratio_50": "5:5 · 同流程重训",
    "residual": "5:5 · 加残差",
}
PLOT_LABELS = {
    **{method: method for method in ABCD},
    **{f"ratio_{share}": f"{share // 10}:{10 - share // 10}" for share in FRONT_SHARES},
    "ratio_50": "5:5*",
    "residual": "Res.",
}

METRICS = (
    ("clinical", "临床一致性 ↑", "score"),
    ("pos_keep", "阳性保留 ↑", "pct"),
    ("neg_keep", "明确阴性保留 ↑", "pct"),
    ("pos_flip", "阳性→明确阴性 ↓", "pct"),
    ("neg_flip", "明确阴性→阳性 ↓", "pct"),
    ("RadGraph_ER_F1", "RadGraph ER ↑", "score"),
    ("BERTScore_F1", "BERTScore F1 ↑", "score"),
    ("concentration", "最高频首位占比 ↓", "pct"),
    ("uid_r5", "UID Recall@5 ↑", "pct"),
)
TEST_COLUMNS = ("clinical", "pos_keep", "RadGraph_ER_F1", "BERTScore_F1", "concentration", "uid_r5")


def read_json(name):
    return json.loads((RUN / name).read_text(encoding="utf-8"))


def relative_link(name, path):
    return f"[{name}](../../{path.relative_to(ROOT).as_posix()})"


def markdown_table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(value) for value in values) + " |"

    return "\n".join((line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)))


def display(value, style="score", delta=False):
    if pd.isna(value):
        return "—"
    if style == "pct":
        return f"{value * 100:+.2f} pp" if delta else f"{value:.2%}"
    return f"{value:+.4f}" if delta else f"{value:.4f}"


def metric_table(frame, methods, columns):
    mapping = {key: (title, style) for key, title, style in METRICS}
    headings = [mapping[column][0] for column in columns]
    return markdown_table(
        ["模型", *headings],
        [[LABELS[method], *(display(frame.at[method, col], mapping[col][1]) for col in columns)]
         for method in methods],
    )


def validation_table(val_rows):
    columns = ("clinical", "RadGraph_ER_F1", "BERTScore_F1", "pos_keep", "concentration")
    mapping = {key: (title, style) for key, title, style in METRICS}
    rows = []
    for method in ("D", *NEW_METHODS):
        frame = val_rows.loc[val_rows.method.eq(method)]
        expected_seeds = 1 if method == "D" else 4
        if frame.seed.nunique() != expected_seeds or len(frame) != expected_seeds:
            raise ValueError(f"Unexpected validation runs for {method}")
        scores = []
        for key in columns:
            data = frame[key]
            style = mapping[key][1]
            score = display(data.mean(), style)
            if len(data) > 1 and key == "clinical":
                score += " ± " + display(stdev(data), style)
            scores.append(score)
        rows.append([LABELS[method], *scores])
    headings = [mapping[key][0] for key in columns]
    return markdown_table(["模型", *headings], rows)


def paired_table(test, comparisons, nominees):
    metrics = {key: (title, style) for key, title, style in METRICS}
    evidence = pd.DataFrame(comparisons)
    rows = []
    for candidate in nominees:
        for baseline in ("D", "ratio_50"):
            for key in ("clinical", "pos_keep", "pos_flip", "neg_flip", "RadGraph_ER_F1", "BERTScore_F1", "concentration"):
                label, style = metrics[key]
                entry = evidence.loc[
                    evidence.method.eq(candidate)
                    & evidence.baseline.eq(baseline)
                    & evidence.metric.eq(key)
                ]
                if len(entry) > 1:
                    raise ValueError(f"Duplicate paired record for {candidate} / {baseline} / {key}")
                delta = float(test.at[candidate, key] - test.at[baseline, key])
                if len(entry):
                    values = entry.iloc[0]
                    if not math.isclose(delta, values.delta, abs_tol=1e-6):
                        raise ValueError(f"Paired delta conflicts with TEST metrics for {candidate} / {baseline} / {key}")
                    interval = f"[{display(values.ci_low, style, True)}, {display(values.ci_high, style, True)}]"
                else:
                    interval = "—"
                rows.append([LABELS[candidate], LABELS[baseline], label.rstrip(" ↑↓"),
                             display(delta, style, True), interval])
    return markdown_table(["候选", "对照", "指标", "配对差值", "95% 区间"], rows)


def config_table(selection, inner):
    rows = []
    for method in NEW_METHODS:
        settings = selection["settings"][method]
        spec = settings["spec"]
        selected = inner.loc[inner.method.eq(method)]
        if len(selected) != 1 or selected.iloc[0].step != settings["step"]:
            raise ValueError(f"Inner selection CSV conflicts with lock for {method}")
        width = spec.get("width") or "—"
        rows.append([
            LABELS[method], f"{spec['lr']:.6g}", f"{spec['decay']:.6g}", width,
            settings["step"], f"{selected.clinical.iloc[0]:.4f}",
        ])
    return markdown_table(["模型", "学习率", "权重衰减", "残差隐藏维度", "所选训练步", "TRAIN 内折临床分"], rows)


def figure(test, nominees):
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    ink, muted = "#172F49", "#415770"
    background = "#F5F8FC"
    color_groups = {
        "historical": "#8D9BAA", "deployed": "#235177", "ratio": "#218277",
        "matched": "#477365", "residual": "#AF5621"
    }
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), facecolor=background)
    fig.subplots_adjust(left=.066, right=.968, bottom=.133, top=.757, hspace=.56, wspace=.21)
    fig.text(.065, .938, "Dual-view fusion and residual connections", color=ink,
             fontsize=26, fontweight="bold")
    fig.text(.066, .89, "IU X-Ray TEST  ·  507 studies  ·  Historical A–D and independent runs fixed at seed 42",
             color=muted, fontsize=11.6)

    ordered = [*ABCD, *NEW_METHODS]
    groups = [
        "deployed" if method == "D" else "historical" if method in ABCD
        else "matched" if method == "ratio_50" else "residual" if method == "residual" else "ratio"
        for method in ordered
    ]
    colors = [color_groups[group] for group in groups]
    panels = (
        ("Clinical agreement", "clinical", .56, False),
        ("RadGraph ER F1", "RadGraph_ER_F1", .36, False),
        ("Positive findings preserved", "pos_keep", .47, True),
        ("Most frequent Top-1 report", "concentration", .7, True),
    )
    x = np.arange(len(ordered))
    for ax, (title, key, limit, percentage) in zip(axes.flat, panels):
        y = test.loc[ordered, key].to_numpy(dtype=float)
        limit = max(limit, y.max() * 1.18)
        bars = ax.bar(x, y, width=.72, color=colors, zorder=3)
        ax.axvline(3.5, color="#A6B7C8", lw=.8)
        ax.axhline(test.at["D", key], lw=.9, ls="--", color=color_groups["deployed"], alpha=.78)
        ax.set_title(title + (" ↓" if key == "concentration" else " ↑"), fontsize=15,
                     fontweight="bold", color=ink, loc="left", pad=13)
        ax.set(xlim=(-.6, x[-1]+.6), ylim=(min(0, float(y.min()) * 1.1), limit), xticks=x,
               xticklabels=[PLOT_LABELS[method] for method in ordered], facecolor=background)
        ax.tick_params(axis="x", labelsize=9.5, pad=5)
        ax.tick_params(axis="y", labelsize=9)
        ax.tick_params(axis="both", length=0, labelcolor=muted)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color="#DDE6EF", lw=.8)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#AEC0CF")
        if percentage:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for rect, method, value in zip(bars, ordered, y):
            if method not in ("D", *nominees):
                continue
            label = f"{value:.1%}" if percentage else f"{value:.3f}"
            ax.text(rect.get_x()+rect.get_width()/2, value+limit*.02, label,
                    color=ink, va="bottom", ha="center", fontsize=8, fontweight="bold")

    legend = (
        ("historical", "Existing A–C"), ("deployed", "Final D"),
        ("ratio", "Independent ratio runs"), ("matched", "New 5:5 training control"),
        ("residual", "Residual at 5:5"),
    )
    fig.legend(handles=[Patch(color=color_groups[key], label=label) for key, label in legend],
               loc="lower left", bbox_to_anchor=(.058,.807), frameon=False, ncol=5, fontsize=10.5)
    fig.text(.065, .062, "Ratios list frontal and lateral weights in that order. Dashed lines mark Final D.",
             fontsize=10, color=muted)
    fig.savefig(HERE / "Fusion_Residual_TEST.png", dpi=150, facecolor=background)
    plt.close(fig)


def paired_sentence(test, evidence, candidate):
    matching = [r for r in evidence if r["method"] == candidate and r["baseline"] == "D"
                and r["metric"] == "clinical"]
    new_score = test.at[candidate, "clinical"]
    delta = new_score - test.at["D", "clinical"]
    result = f"**{LABELS[candidate]}** 的 TEST 临床分是 **{new_score:.4f}**，相对现用 D **{delta:+.4f}**。"
    if matching:
        lower, upper = matching[0]["ci_low"], matching[0]["ci_high"]
        result += f"配对 95% 区间为 [{lower:+.4f}, {upper:+.4f}]。"
        if lower <= 0 <= upper:
            result += "区间包含零。"
        if "ci975_low" in matching[0]:
            adjusted_low = matching[0]["ci975_low"]
            adjusted_high = matching[0]["ci975_high"]
            result += f"考虑同时比较两个候选时，97.5% 区间为 [{adjusted_low:+.4f}, {adjusted_high:+.4f}]。"
    rg = test.at[candidate, "RadGraph_ER_F1"] - test.at["D", "RadGraph_ER_F1"]
    positive = test.at[candidate, "pos_keep"] - test.at["D", "pos_keep"]
    concentration = test.at[candidate, "concentration"] - test.at["D", "concentration"]
    result += (
        f"RadGraph ER 变化 {rg:+.4f}，阳性保留变化 {positive*100:+.2f} 个百分点，"
        f"最高频首位占比变化 {concentration*100:+.2f} 个百分点。"
    )
    return result


def main():
    selected = read_json("selection.json")
    validation_choice = read_json("val_selection.json")
    pairs = read_json("test_paired.json")["comparisons"]
    if set(selected["settings"]) != set(NEW_METHODS):
        raise ValueError("Every ratio and residual method must have a locked selection")
    ratio = validation_choice["ratio_nominee"]
    residual = validation_choice["residual_nominee"]
    if ratio not in set(FUSIONS) - {"ratio_50"} or residual != "residual":
        raise ValueError("Unexpected validation nomination")
    nominees = (ratio, residual)

    test = pd.read_csv(RUN / "test_all.csv").set_index("method", verify_integrity=True)
    val = pd.read_csv(RUN / "val_all.csv")
    all_inner = pd.read_csv(RUN / "inner_folds.csv")
    inner = pd.read_csv(RUN / "inner_selection.csv")
    if set(test.index) != {*ABCD, *NEW_METHODS} or not test.queries.eq(507).all():
        raise ValueError("Test summary must cover 507 studies with every specified model")
    if not test.loc[list(NEW_METHODS), "seed"].eq(42).all():
        raise ValueError("Retrospective evaluation must use fixed seed 42")
    if test[[key for key, _, _ in METRICS]].isna().any().any():
        raise ValueError("Test metrics are incomplete")

    best_ratio = test.loc[[method for method in FUSIONS if method != "ratio_50"], "clinical"].idxmax()
    figure(test, tuple(dict.fromkeys((*nominees, best_ratio))))
    best_ratio_pair = next(record for record in pairs if record["method"] == best_ratio
                           and record["baseline"] == "ratio_50" and record["metric"] == "clinical")
    benchmark = "D"
    positive_record = test.loc[list(nominees), "pos_keep"].idxmax()
    positive_delta = test.at[positive_record, "pos_keep"] - test.at[benchmark, "pos_keep"]
    val_means = val.groupby("method").clinical.mean()
    ratio_delta = val_means[ratio] - val_means["ratio_50"]
    residual_delta = val_means["residual"] - val_means["ratio_50"]
    largest = test.loc[list(ABCD) + list(NEW_METHODS), "clinical"].idxmax()
    hidden_width = selected["settings"]["residual"]["spec"]["width"]
    initial = all_inner.loc[all_inner.step.le(1800)]
    extended = all_inner.loc[all_inner.step.gt(1800)]
    initial_runs = len(initial[["fold", "id"]].drop_duplicates())
    extended_runs = len(extended[["fold", "id"]].drop_duplicates())
    full_fit_losses = pd.read_csv(RUN / "full_fit_losses.csv")
    full_limits = full_fit_losses.groupby(["method", "seed"]).step.max()
    fit_budget = f"{full_limits.min()} 到 {full_limits.max()}"
    initial_steps = "、".join(map(str, sorted(initial.step.unique())))
    extended_steps = "、".join(map(str, sorted(extended.step.unique())))
    at_budget = list(inner.loc[inner.step.eq(all_inner.step.max()), "method"])
    budget_note = "所选检查点均位于测试过的训练步范围内。"
    if at_budget:
        at_limit = "、".join(LABELS[model] for model in at_budget)
        budget_note = f"{at_limit} 的最高三折均分出现在训练预算上界。进一步训练可能改变这些候选的结果。"

    headline = [
        "# 双图融合比例与残差连接实验",
        "",
        "2026 年 11 月 30 日",
        "",
        "## 结论",
        "",
        "保留当前 Final D。它在 TEST 的临床一致性与阳性保留均领先。两项由 VAL 指定的候选均有少量 RadGraph ER 收益，"
        "同时阳性保留减少、首位报告更集中，临床分低于 D。",
        "",
        paired_sentence(test, pairs, ratio),
        "",
        paired_sentence(test, pairs, residual),
        "",
        (f"相对本轮 5:5 重训对照，四种子 VAL 平均临床分差值为比例候选 **{ratio_delta:+.4f}**、"
         f"残差候选 **{residual_delta:+.4f}**。两个候选中，{LABELS[positive_record]} 的 TEST 阳性保留率更高，"
         f"相对 D 的差值为 **{positive_delta*100:+.2f} 个百分点**。"),
        "",
        (f"完整 TEST 表中，最高临床分来自 **{LABELS[largest]}**。八个不等权比例中，"
         f"**{LABELS[best_ratio]}** 在 TEST 的临床点估计最高，达到 **{test.at[best_ratio, 'clinical']:.4f}**。"
         f"相对 5:5 同流程重训的差值为 {best_ratio_pair['delta']:+.4f}，"
         f"95% 区间 [{best_ratio_pair['ci_low']:+.4f}, {best_ratio_pair['ci_high']:+.4f}]。"
         "这项事后排序用于描述各个比例的表现，候选身份在查看 TEST 前由 VAL 指定。"),
        "",
        "![IU X-Ray TEST comparison](Fusion_Residual_TEST.png)",
        "",
        "## 实验设计与训练量",
        "",
        "以当前 Final D 作为正式比较基线。A 为冻结正位，B 为正位加训练后的临床投影，"
        "C 为冻结双图均值，D 为双图等权加原有临床投影。另用本轮相同训练流程重训 5:5，从而区分结构变化和重训波动。",
        "",
        "比例按正位:侧位表示。分别实验 1:9、2:8、3:7、4:6、6:4、7:3、8:2、9:1。"
        "每种比例都从恒等初始化独立训练自己的投影矩阵。每幅图先由同一冻结 BiomedCLIP 编码，"
        "两向量按指定比例加权后做 L2 归一化，再通过 512 × 512 无偏置线性层 W 和 L2 归一化。"
        "查询向量与预计算的候选报告向量按余弦相似度排序。",
        "",
        "残差模型采用 5:5，先把投影输出归一化为 z，再计算 L2(z + 0.5 × U(GELU(Vz)))。"
        "W 从恒等矩阵起步，U 零初始化，使模型训练开始时等价于同样初始化的 5:5 线性模型。"
        f"W 与残差分支共同训练，残差隐藏维度尝试 64 和 128。最终采用的 {hidden_width} 维无偏置分支"
        f"增加 {1024*hidden_width:,} 个参数，线性投影本身有 262,144 个参数。两个 BiomedCLIP 编码器都冻结。",
        "",
        "原 D 的临床软目标继续用于交叉熵训练，由报告语义与 13 类自动标签的明确阳性／阴性一致性构成。"
        "每种比例搜索四组 AdamW 学习率和衰减，残差对两个隐藏维度分别搜索这四组。"
        f"在 TRAIN 内做三折，第一阶段检查 {initial_steps} 步。"
        "第一阶段有 8 个模型的最高三折均分出现在 1800 步。"
        f"随后为每个模型延长其前两组不同设置，增加 {extended_steps} 步的结果。"
        "合并两阶段后选择三折平均临床分最高的设置，再用全部 2,362 个 TRAIN 检查和固定的四种子训练。",
        "",
        f"实际完成 {initial_runs} 次初始折内训练、{extended_runs} 次延长折内训练、"
        f"{len(all_inner)} 个折内检查点和 {len(val)-1} 次全量训练。"
        f"各全量训练运行 {fit_budget} 步，按三折结果锁定各自预算。"
        + budget_note,
        "",
        config_table(selected, inner),
        "",
        "## 验证集结果",
        "",
        "VAL 使用 507 个检查。四次训练的平均值描述随机性，临床分的 ± 为种子间样本标准差。"
        "原 D 为预先冻结的单份权重。",
        "",
        validation_table(val),
        "",
        f"八个比例中，按 VAL 四种子平均临床分指定 **{LABELS[ratio]}** 作为比例候选，分数并列时按 RadGraph ER 比较。"
        "残差模型作为单独的候选。TEST 对所有新模型使用预先固定的种子 42。",
        "",
        "## 同一 TEST 上对照 A、B、C、D",
        "",
        "所有行使用历史 IU X-Ray TEST 的同一 507 个病例与同一候选库。"
        "首位内容分在排除同组、同文报告后计算。UID Recall@5 使用包含配对原报告的完整候选库。",
        "",
        metric_table(test, (*ABCD, *NEW_METHODS), TEST_COLUMNS),
        "",
        "### 明确阳性与阴性",
        "",
        "临床一致性是阳性与明确阴性的保留率平均，再减去两种明确翻转率的平均。"
        "这些比率按报告中的自动标签事件计算。最高频首位占比是单份最常返回报告覆盖的查询比例。",
        "",
        metric_table(test, (*ABCD, *NEW_METHODS), ("pos_keep", "neg_keep", "pos_flip", "neg_flip")),
        "",
        "### 配对差值",
        "",
        "差值为候选减去同一测试病例上的对照。按病例数据组重采样计算 95% 区间，区间对应固定图库及固定权重。"
        "pp 为百分点。",
        "",
        paired_table(test, pairs, nominees),
        "",
        "## 结果适用范围",
        "",
        "TEST 曾用于项目早期的结果汇报，本轮作为锁定后回顾性对照。"
        "VAL 的四种子波动和 TEST 的病例配对区间分别反映不同的变异来源。"
        "临床评估使用自动报告标签，RadGraph 与 BERTScore 提供补充。患者信息由数据组代理。"
        "本结果反映这批 IU X-Ray 检查与图库，侧别、严重程度和外部病例的表现仍有待直接评估。",
        "",
        relative_link("原 A/B/C/D 测试记录", ORIGINAL_REPORT) + " · "
        + relative_link("本轮锁定协议", RUN / "protocol.json") + " · "
        + relative_link("三折搜索全结果", RUN / "inner_folds.csv") + " · "
        + relative_link("全量训练轨迹", RUN / "full_fit_losses.csv") + " · "
        + relative_link("逐种子 VAL", RUN / "val_all.csv") + " · "
        + relative_link("TEST 完整表", RUN / "test_all.csv") + " · "
        + relative_link("配对比较数据", RUN / "test_paired.json"),
        "",
        "## 复现",
        "",
        "在项目目录启用现有 Conda 环境后，按以下顺序运行。",
        "",
        "```text",
        "python experiments/fusion_residual/train.py all",
        "python experiments/fusion_residual/test_eval.py",
        "python experiments/fusion_residual/report.py",
        "```",
    ]
    (HERE / "RESULTS.md").write_text("\n".join(headline) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

