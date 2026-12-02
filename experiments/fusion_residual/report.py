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
    "A": "A · Frozen frontal",
    "B": "B · Frontal + clinical projection",
    "C": "C · Frozen dual view",
    "D": "D · Final Model D",
    **{f"ratio_{share}": f"{share // 10}:{10 - share // 10}" for share in FRONT_SHARES},
    "ratio_50": "5:5 matched retraining",
    "residual": "5:5 + residual",
}
PLOT_LABELS = {
    **{method: method for method in ABCD},
    **{f"ratio_{share}": f"{share // 10}:{10 - share // 10}" for share in FRONT_SHARES},
    "ratio_50": "5:5*",
    "residual": "Res.",
}

METRICS = (
    ("clinical", "Clinical agreement ↑", "score"),
    ("pos_keep", "Positive preservation ↑", "pct"),
    ("neg_keep", "Explicit-negative preservation ↑", "pct"),
    ("pos_flip", "Positive → explicit negative ↓", "pct"),
    ("neg_flip", "Explicit negative → positive ↓", "pct"),
    ("RadGraph_ER_F1", "RadGraph ER ↑", "score"),
    ("BERTScore_F1", "BERTScore F1 ↑", "score"),
    ("concentration", "Most frequent top-1 share ↓", "pct"),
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
        ["Model", *headings],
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
    return markdown_table(["Model", *headings], rows)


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
    return markdown_table(["Candidate", "Control", "Metric", "Paired difference", "95% CI"], rows)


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
    return markdown_table(["Model", "Learning rate", "Weight decay", "Residual width", "Selected step", "TRAIN fold clinical agreement"], rows)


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
    result = f"**{LABELS[candidate]}** achieved TEST clinical agreement of **{new_score:.4f}**, a difference of **{delta:+.4f}** from Final D."
    if matching:
        lower, upper = matching[0]["ci_low"], matching[0]["ci_high"]
        result += f" Paired 95% CI [{lower:+.4f}, {upper:+.4f}]."
        if lower <= 0 <= upper:
            result += " The interval contains zero."
        if "ci975_low" in matching[0]:
            adjusted_low = matching[0]["ci975_low"]
            adjusted_high = matching[0]["ci975_high"]
            result += f" The 97.5% interval for comparing two candidates is [{adjusted_low:+.4f}, {adjusted_high:+.4f}]."
    rg = test.at[candidate, "RadGraph_ER_F1"] - test.at["D", "RadGraph_ER_F1"]
    positive = test.at[candidate, "pos_keep"] - test.at["D", "pos_keep"]
    concentration = test.at[candidate, "concentration"] - test.at["D", "concentration"]
    result += (
        f" RadGraph ER changed by {rg:+.4f}. Positive preservation changed by {positive*100:+.2f} percentage points, "
        f"and the most frequent top-1 share changed by {concentration*100:+.2f} percentage points."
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
    fit_budget = f"{full_limits.min()} to {full_limits.max()}"
    initial_steps = ", ".join(map(str, sorted(initial.step.unique())))
    extended_steps = ", ".join(map(str, sorted(extended.step.unique())))
    at_budget = list(inner.loc[inner.step.eq(all_inner.step.max()), "method"])
    budget_note = "All selected checkpoints lie within the evaluated training budgets."
    if at_budget:
        at_limit = ", ".join(LABELS[model] for model in at_budget)
        budget_note = f"The best three-fold mean for {at_limit} occurred at the maximum training budget. Longer training could change these results."

    headline = [
        "# Dual-view fusion weights and residual connections",
        "",
        "2026-11-30",
        "",
        "## Findings",
        "",
        "Final D leads the TEST comparison in clinical agreement and positive preservation. The two VAL-nominated variants produce small RadGraph ER gains, "
        "with lower positive preservation, greater top-1 concentration, and lower clinical agreement.",
        "",
        paired_sentence(test, pairs, ratio),
        "",
        paired_sentence(test, pairs, residual),
        "",
        (f"Compared with matched 5:5 retraining, mean four-seed VAL clinical agreement changed by **{ratio_delta:+.4f}** for the selected ratio "
         f"and **{residual_delta:+.4f}** for the residual variant. Of the two candidates, {LABELS[positive_record]} has higher TEST positive preservation, "
         f"with a difference of **{positive_delta*100:+.2f} percentage points** from Final D."),
        "",
        (f"**{LABELS[largest]}** has the highest clinical agreement in the full TEST table. Among the eight unequal fusion weights, "
         f"**{LABELS[best_ratio]}** has the highest TEST point estimate at **{test.at[best_ratio, 'clinical']:.4f}**. "
         f"The difference from matched 5:5 retraining is {best_ratio_pair['delta']:+.4f}, "
         f"with 95% CI [{best_ratio_pair['ci_low']:+.4f}, {best_ratio_pair['ci_high']:+.4f}]. "
         "This ranking describes TEST performance after the candidate was selected on VAL."),
        "",
        "![IU X-Ray TEST comparison](Fusion_Residual_TEST.png)",
        "",
        "## Design and training budget",
        "",
        "Use Final D as the primary control. A is frozen frontal, B adds a trained clinical projection to frontal features, "
        "C is frozen dual-view averaging, and D adds the original clinical projection. Matched 5:5 retraining offers a control for retraining variability.",
        "",
        "Ratios state frontal and lateral weights in that order. The eight unequal settings are 1:9, 2:8, 3:7, 4:6, 6:4, 7:3, 8:2, and 9:1. "
        "Each setting trains its own identity-initialized projection. The same frozen BiomedCLIP encoder processes the two radiographs separately. "
        "The weighted mean is L2-normalized, projected through bias-free 512 × 512 W, then normalized again. "
        "Cosine scores rank the precomputed candidate report vectors.",
        "",
        "The residual variant uses 5:5 fusion. Let z be the normalized output of W. Compute L2(z + 0.5 × U(GELU(Vz))). "
        "W starts at the identity and U starts at zero, so the initial ranking matches the equally initialized 5:5 linear model. "
        f"W and the residual branch train together. Hidden widths are 64 and 128. The selected bias-free branch of width {hidden_width} "
        f"adds {1024*hidden_width:,} parameters to the 262,144-parameter linear projection. Both BiomedCLIP encoders remain frozen.",
        "",
        "Use the original clinical soft-target cross-entropy, combining report semantics and explicit agreement across 13 labels. "
        "Each ratio searches four AdamW learning-rate and decay settings. The residual searches the same four settings at each width. "
        f"Three-fold TRAIN selection first evaluates steps {initial_steps}. "
        "Eight models reached their first-stage highest mean at 1,800 updates. "
        f"The second stage extends the two leading settings per model and adds steps {extended_steps}. "
        "Combine both stages to choose by mean fold clinical agreement, then train on all 2,362 TRAIN studies using four fixed seeds.",
        "",
        f"The search completed {initial_runs} initial fold runs, {extended_runs} extended fold runs, "
        f"{len(all_inner)} fold checkpoints, and {len(val)-1} full-data training runs. "
        f"The selected full-data budgets range from {fit_budget} updates. "
        + budget_note,
        "",
        config_table(selected, inner),
        "",
        "## Validation results",
        "",
        "VAL uses 507 studies. The mean over four training seeds and the sample standard deviation summarize training variability. "
        "Original D uses one previously frozen checkpoint.",
        "",
        validation_table(val),
        "",
        f"Among the eight unequal ratios, VAL nominates **{LABELS[ratio]}** using the four-seed mean clinical score, with RadGraph ER as the tiebreaker. "
        "The residual is a separate candidate. All new TEST results use the preselected seed 42.",
        "",
        "## Model comparison on the same TEST split",
        "",
        "Every row uses the historical 507 IU X-Ray TEST studies and the same candidate gallery. "
        "Top-1 content metrics exclude same-group and identical-text reports. UID Recall@5 uses the full gallery.",
        "",
        metric_table(test, (*ABCD, *NEW_METHODS), TEST_COLUMNS),
        "",
        "### Explicitly positive and negative findings",
        "",
        "Clinical agreement averages positive and explicit-negative preservation and subtracts the mean of the two explicit reversal rates. "
        "These rates use automatic report labels. The most frequent top-1 share is the fraction of queries returning the single most frequently ranked report.",
        "",
        metric_table(test, (*ABCD, *NEW_METHODS), ("pos_keep", "neg_keep", "pos_flip", "neg_flip")),
        "",
        "### Paired differences",
        "",
        "Subtract the control score from the candidate score on the same cases. The paired bootstrap resamples study groups with fixed weights and gallery. "
        "pp denotes percentage points.",
        "",
        paired_table(test, pairs, nominees),
        "",
        "## Scope",
        "",
        "TEST informed earlier project reporting and is a locked retrospective comparison here. "
        "The four-seed VAL variation and the paired TEST intervals capture different sources of variability. "
        "Clinical agreement uses automatic labels, with RadGraph and BERTScore as complementary metrics. Study groups stand in for patient identity. "
        "The results apply to this IU X-Ray cohort and gallery. Laterality, severity, and external performance require separate evaluation.",
        "",
        relative_link("Original A/B/C/D TEST results", ORIGINAL_REPORT) + " · "
        + relative_link("Local locked protocol", RUN / "protocol.json") + " · "
        + relative_link("Local three-fold search results", RUN / "inner_folds.csv") + " · "
        + relative_link("Local training curves", RUN / "full_fit_losses.csv") + " · "
        + relative_link("Local per-seed VAL results", RUN / "val_all.csv") + " · "
        + relative_link("Local full TEST results", RUN / "test_all.csv") + " · "
        + relative_link("Local paired comparison", RUN / "test_paired.json"),
        "",
        "## Reproduction",
        "",
        "From the repository root with the project Conda environment active, run:",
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

