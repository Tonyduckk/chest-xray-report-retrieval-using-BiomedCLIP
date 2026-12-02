"""Chart every named result from the comparable report-retrieval experiments."""
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")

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
BASELINE = "D · Final Model D"
ROUTER = "Per-study strategy selection"
LABELS = {
    "A": "A · Frozen frontal", "B": "B · Frontal + clinical projection", "C": "C · Frozen dual view", "D": BASELINE,
    "V3_D": "14 · V3 D_semantic", "residual": "5:5 + residual",
    "findings": "Clinical finding reranking", "specificity": "Candidate specificity calibration",
    "varied_top5": "Diverse top five", "finding_top5": "Finding-guided top five",
    "continuation": "Continue with original loss", "positive_reward": "Positive preservation loss",
    "repetition_loss": "Repeated-report penalty", "joint_loss": "Preservation and repetition loss",
    "graph_plus_clinical": "Predict graph elements and findings", "graph_atoms": "Global graph element prediction",
    "adaptive_atoms": "Per-study graph weighting",
    "neighbors_only": "Similar-study voting", "neighbors_with_D": "Similar-study voting + D",
    "direct_utility": "Direct match quality", "direct_utility_plus_D": "Direct match quality + D",
    "weighted_joint": "Joint ranking", "clinically_constrained": "Clinical constraints on joint ranking",
    "unrestricted": "Candidate background calibration", "clinical_guard": "Calibration with clinical filter",
    "balance": "Graph score by report type",
    "paired_only": "View masking · paired data", "augmented": "View masking · add single views",
    "ensemble": "Learned ranker · three seeds", "expected_graph_only": "Expected graph agreement",
    "router": ROUTER,
    "supervised_neighbors": "Learned image similarity", "raw_neighbors": "Frozen-image neighbors",
    "typed_semantic_graph": "Assertion-aware semantic graph kernel", "exact_control": "Exact entity matching",
    "paired_masked": "Paired training with view masking", "extra_fit": "Single views in training",
    "extra_fit_bank": "Single views in training and bank",
    "metric_ridge": "Image-space kernel regression", "shared": "Shared image representation", "separate": "Separate graph and finding metrics",
    "control": "Retrained linear D", "view_weight": "Unequal view fusion", "view_specific": "View-specific projections",
    "view_dropout": "Random view dropout", "whole_frame": "Retain full radiograph", "patch_mean": "Global and mean patch features",
    "sections": "Findings and Impression separately", "rare_findings": "Rare-positive weighting",
    "polarity_cost": "Polarity penalties and temperature", "hard_negative": "Clinical hard negatives",
    "weight_average": "Moving average of weights", "visual_lora": "Visual LoRA", "text_lora": "Text LoRA",
    "both_lora": "Visual and text LoRA", "clinical_axes": "13 learned finding axes",
    "neighbor": "Similar-study report features", "hub_penalty": "Frequent-candidate penalty",
    "optimizer": "Optimizer hyperparameter search", "gentle_axes": "Weaker clinical-axis weighting",
    "shortlist_axes": "Clinical reranking in shortlist", "bounded_axes": "Clipped clinical adjustment",
    "seed_soup": "Three-seed weight average", "matched_control": "Matched continuation control",
    "radgraph": "RadGraph training supervision", "radgraph_with_polarity": "RadGraph and polarity penalties",
}
LABELS.update({f"ratio_{i}0": f"{i}:{10-i}" + (" · matched retraining" if i == 5 else "") for i in range(1, 10)})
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
        collect(table.iloc[:4], fusion, "A–D baselines", "method")
        + collect(v3, old, "Historical version", "model")
        + collect(table.iloc[4:], fusion, "Fusion ratios and residuals", "method")
        + collect(read(finding).query("method != 'Final_D'"), finding, "Report ranking", "method")
        + collect(read(graphs).query("method != 'Final_D'"), graphs, "Recent variants", "method")
        + collect(read(route).query("method == 'Specialist Router'"), route, "Recent variants", "method",
                  {"Specialist Router": ROUTER})
        + collect(read(supervised).query("method == 'supervised_neighbors'"), supervised, "Recent variants", "method")
        + collect(read(transfer).query("method == 'metric_ridge'"), transfer, "Recent variants", "method")
        + collect(read(indexed).query("method == 'three_metric_ensemble'"), indexed, "Recent variants", "method",
                  {"three_metric_ensemble":"Three-seed image similarity ensemble"})
        + collect(read(shared).query("method != 'Final D'"), shared, "Final exploratory runs", "method",
                  {"clinical_consensus_only":"Shared clinical view representation"})
        + collect(read(phrases).query("method != 'Final D'"), phrases, "Final exploratory runs", "method",
                  {"unscoped_phrases":"Local phrase matching"})
        + collect(read(native).query("method != 'Final D'"), native, "Final exploratory runs", "method",
                  {"native_side_differences":"Native region differences"})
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
        collect(regional.iloc[[0]], region, "Baseline", "method", {"Final_D": BASELINE})
        + collect(regional.iloc[1:], region, "Region–text matching", "method",
                  {"trained_mean": "Region–sentence matching · trained mean", "untrained": "Region–sentence matching · frozen"})
        + part("atoms/val.csv", "Graph-element prediction", "method != 'Final_D'")
        + collect(s, spatial, "Graph-element prediction", "method", {"spatial_mean": "Regional graph elements · three seeds"})
        + part("adaptive/val.csv", "Graph-element prediction")
        + part("neighbor_reports_clean/val.csv", "Similar-study voting")
        + collect(read(calibration).query("method != 'Final_D'"), calibration, "Candidate calibration", "method")
        + collect(read(prior).query("method == 'balance'"), prior, "Candidate calibration", "method")
        + part("augment_utility/val.csv", "Direct match · dual-view control", "data == 'paired'")
        + part("augment_utility/val.csv", "Direct match · add 366 single-view studies", "data == 'augmented'")
        + part("masked_heads/val_means.csv", "View masking · three-seed mean", "arm != 'final_d'", key="arm")
        + part("learned_ranker/val.csv", "Study-specific ranking", "method == 'ensemble'")
        + part("specialist_router/val.csv", "Study-specific ranking", "method in ('router', 'expected_graph_only')")
        + part("entity_semantics/typed_kernel/val.csv", "Semantic graph entities")
        + collect(read(supervised).query("method != 'Final_D'"), supervised, "Learned image similarity", "method")
        + collect(read(masked).query("method != 'Final_D'"), masked, "Learned image similarity", "method")
        + part("dual_metric_neighbors/val.csv", "Image metric controls", "method != 'Final_D'")
        + part("finding_router/val.csv", "Per-study selection", "method == 'ensemble'",
               names={"ensemble": "Predict preservation and reversals"})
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
    found["model"] = [LABELS[name] + (f" · {step} updates" if step else "")
                       for name, step in zip(found.family, found.step, strict=True)]
    old = collect(read(fusion).query("method == 'D'"), fusion, "Baseline", "method")
    architecture = ROOT / "architecture_training_20261120/FINAL_REPORT_RESULTS.md"
    selected_weights = []
    for line in architecture.read_text(encoding="utf-8").splitlines():
        match = re.match(r"\| \[([^]]+)\]\([^)]*\) \| ([\d.]+) \| (.+?) \| ([\d.]+) \| ([\d.]+)% \|", line)
        if match:
            name, clinical, check, graph, modal = match.groups()
            selected_weights.append(dict(name=name + (" · Step 0" if "(step 0)" in check.lower() else ""),
                                experiment="Earlier heads · selected weights at β=0", source=architecture.relative_to(ROOT).as_posix(),
                                clinical=float(clinical), RadGraph_ER_F1=float(graph),
                                pos_keep=np.nan, concentration=float(modal)/100, BERTScore_F1=np.nan, uid_r5=np.nan))
    if len(selected_weights) != 13:
        raise ValueError("Historical architecture table is incomplete")
    return (
        old + collect(initial, first, "First clinical objective comparison", "model", {"B": "B · first clinical projection"})
        + collect(read(fusion).query("method != 'D'"), fusion, "Fusion and residuals · four-seed mean", "method")
        + collect(read(graphs).query("method != 'final_d'"), graphs, "Graph supervision · four-seed mean", "method")
        + collect(found, findings, "Finding and repetition penalties", "model"),
        old + collect(read(followup).query("family != 'deployed'"), followup, "Retraining · multi-seed mean", "family")
        + collect(read(fixed).query("method != 'control'"), fixed, "Original D weights held fixed", "method"),
        old + selected_weights,
    )


def local_evidence_val():
    clinical = LOCAL + "prompt_findings/val.csv"
    blend = LOCAL + "finding_probability_fusion/val.csv"
    moments = LOCAL + "region_moments/val_retrieval.csv"
    tail = LOCAL + "visual_tail_clinical/val.csv"
    prototypes = "report_prototypes_20261201/val.csv"
    return (
        collect(read(clinical).query("method == 'Final_D'"), clinical, "Baseline", "method", {"Final_D": BASELINE})
        + collect(read(clinical).query("method == 'neighbor_baseline'"), clinical, "Baseline", "method",
                  {"neighbor_baseline": LABELS["supervised_neighbors"]})
        + collect(read(clinical).query("seed == -1"), clinical, "Image prompts · three-seed ensemble", "method",
                  {"global": "Global view", "prompt": "Global and local image prompts"})
        + collect(read(blend), blend, "Calibrated finding probabilities", "method",
                  {"likelihood_blend":"Calibrated probability fusion", "logistic_stack":"Logistic stacking"})
        + collect(read(moments).query("method in ('global_only','global_plus_regions')"), moments,
                  "Regional feature statistics", "method", {"global_only":"Global-only probe", "global_plus_regions":"Global and regional statistics probe"})
        + collect(read(tail).query("seed == -1 and mode != 'Final_D'"), tail,
                  "Visual tail · three-seed ensemble", "mode", {"frozen_tail":"Frozen tail", "attention_lora":"Final attention LoRA"})
        + collect(read(prototypes).query("method != 'Final_D'"), prototypes, "Report-image prototypes", "method",
                  {"support":"Supporting studies", "support_minus_near_misses":"Support minus contradictory studies"})
    )


def vote_val():
    condition = LOCAL + "finding_conditional_neighbors/val.csv"
    vote = LOCAL + "report_vote_training/val.csv"
    candidates = LOCAL + "candidate_tournament/val.csv"
    joint = "joint_residual_metric_20261201/val.csv"
    indexed = LOCAL + "index_supervised_neighbors/val.csv"
    tournament = read(candidates)
    return (
        collect(read(condition).query("method == 'Final_D'"), condition, "Baseline", "method", {"Final_D":BASELINE})
        + collect(read(condition).query("method == 'neighbor'"), condition, "Baseline", "method",
                  {"neighbor":LABELS["supervised_neighbors"]})
        + collect(read(condition).query("method == 'conditional' and seed == -1"), condition,
                  "TRAIN voting · three-seed ensemble", "method", {"conditional":"Finding-specific image distance"})
        + collect(read(vote).query("method == 'end_to_end_vote' and seed == -1"), vote,
                  "TRAIN voting · three-seed ensemble", "method", {"end_to_end_vote":"Report-trained image voting"})
        + collect(read(indexed).query("method != 'Final_D' and seed == -1"), indexed,
                  "TRAIN voting · three-seed ensemble", "method",
                  {"paired_control":"Report-only supervision", "label_index":"Additional TRAIN index labels"})
        + collect(tournament[tournament.method.str.contains("tournament|disagreement")],
                  candidates, "Pairwise candidate comparison", "method",
                  {"uniform_tournament":"Pairwise voting", "uniform_tournament_clinical_guard":"Pairwise voting + clinical filter",
                   "same_labels_disagreement":"Weight disagreement under shared labels",
                   "same_labels_disagreement_clinical_guard":"Weighted disagreement + clinical filter"})
        + collect(read(joint).query("method != 'Final_D'"), joint, "Residual embedding training", "method",
                  {"image_projection":"Learn image projection","dual_projection":"Learn image and report projections",
                   "clinical_geometry":"Graph and contradiction supervision", "clinical_geometry_whitened":"Shared whitening"})
    )


def view_val():
    native = LOCAL + "native_multiscale_metric/val.csv"
    shared = LOCAL + "shared_view_metric/val.csv"
    phrases = "localized_phrases_20261201/val.csv"
    return (
        collect(read(native).query("method == 'Final_D'"), native, "Baseline", "method", {"Final_D":BASELINE})
        + collect(read(native).query("method != 'Final_D' and seed == -1"), native, "Native-image cropping", "method",
                  {"center":"Center crop", "native_full":"Add aspect-preserving full view",
                   "native_tiles":"Add four-tile mean", "native_side_differences":"Add left–right and top–bottom differences"})
        + collect(read(shared).query("method != 'Final_D' and seed == -1"), shared, "Shared dual-view representation", "method",
                  {"image_consensus":"Image-only supervision", "clinical_consensus":"Report supervision with original features",
                   "clinical_consensus_only":"Shared space with report supervision"})
        + collect(read(phrases).query("method != 'Final_D'"), phrases, "Regional graph phrases", "method",
                  {"unscoped_phrases":"Local phrase matching", "localized_phrases":"Phrases with anatomic scope"})
    )


def legacy_val():
    archive = ROOT / "history/2026-11-09_before_D_semantic"
    source = archive / "source/MODEL_SUMMARY.md"
    registry = archive / (
        "artifacts/outputs/dual_view_retrieval/runs/adaptation_v4_20261107/val/clinical_registry_v5.csv")
    names = ["Historical D_all", "rich_211", "V16 · 003", "V17 · decision17_309", "V19 · raddino19_279"]
    lines = [line.replace("*", "").split("|")[2:7] for line in source.read_text(encoding="utf-8").splitlines()
             if line.startswith("|") and any(key in line for key in
                 ("`D_all`", "`rich_211` |", "V16 `003` |", "V17 `decision17_309`", "V19 `raddino19_279`"))]
    if len(lines) != len(names):
        raise ValueError("The legacy summary table changed")
    records = []
    for name, values in zip(names, lines, strict=True):
        micro, _, positives, _, graph = [float(s.strip().rstrip("%")) for s in values]
        records.append(dict(name=name, experiment="Early clinical experiments", source=source.relative_to(ROOT).as_posix(),
                            mention_micro_F1_13=micro, pos_keep=positives/100, RadGraph_ER_F1=graph))
    head = pd.read_csv(registry, low_memory=False).set_index("method").loc["head_023"]
    records.append(dict(name="head_023", experiment="Early clinical experiments", source=registry.relative_to(ROOT).as_posix(),
                        mention_micro_F1_13=head.mention_micro_F1_13,
                        pos_keep=head.reference_positive_preservation_13, RadGraph_ER_F1=head.radgraph_ER_F1,
                        uid_r5=head["UID_R@5_descriptive"]))
    path = "semantic_fusion_v3/D_semantic_01_00/evaluation_v2/comparison.csv"
    labels = {"D_semantic": LABELS["V3_D"], "Frozen_dual": LABELS["C"],
              "Frozen_frontal": LABELS["A"], "Random": "Random"}
    for row in read(path).to_dict("records"):
        records.append(dict(name=labels[row["method"]], experiment="Early V3 · full gallery",
                            source=(RUNS / path).relative_to(ROOT).as_posix(),
                            pos_keep=row["pos_keep"], RadGraph_ER_F1=row["RadGraph_ER_F1"], uid_r5=row["R@5"]))
    return records


def font():
    return "DejaVu Sans"


def chart(records, filename, title, subtitle, footer, *, secondary=False, custom_panels=None):
    fore, faint, lines, bg = "#142434", "#617286", "#E3EAF1", "#FAFCFE"
    colors = {"base": "#52408C", "router": "#007F77", "other": "#35648F"}
    panels = [
        ("clinical", "Clinical agreement ↑", .50, (0, .65)),
        ("RadGraph_ER_F1", "RadGraph ER F1 ↑", .35, (0, .43)),
        ("pos_keep", "Positive preservation ↑", None, (0, .69)),
        ("concentration", "Top-1 concentration ↓", None, (0, .90)),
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
    score_note = "Dashed lines mark the targets of 50% clinical agreement and 35% RadGraph ER F1. Lower top-1 share means less concentration."
    test, recent = history_test(), recent_val()
    early, followup, architectures = earlier_val()
    figures = [
        ("test_models", test, "Historical TEST · model comparison", "507 studies · Content metrics use eligible alternative reports · UID Recall@5 uses the full gallery",
         score_note + "  — indicates unavailable.", True),
        ("val_recent_models", recent, "VAL · recent experiments", "507 studies · Matched top-1 evaluation · Single-view controls share the same training settings",
         score_note + " Single-view studies are added to training.", False),
        ("val_local_evidence_models", local_evidence_val(), "VAL · local image features and visual-tail adaptation",
         "507 studies · Matched top-1 evaluation · Selection within three TRAIN folds", score_note, False),
        ("val_vote_models", vote_val(), "VAL · study metrics and candidate comparisons",
         "507 studies · Matched top-1 evaluation · Grouped TRAIN selection", score_note, False),
        ("val_view_models", view_val(), "VAL · image crops, shared views, and regional phrases",
         "507 studies · Matched top-1 evaluation · Crop and shared view methods use three-seed ensembles", score_note, False),
        ("val_prior_models", early, "VAL · fusion, graph supervision, and finding penalties", "507 studies · Matched top-1 evaluation · Recorded means for multi-seed experiments",
         score_note, False),
        ("val_biomedclip_models", followup, "VAL · BiomedCLIP adaptation and fixed-weight comparisons",
         "507 studies · Matched top-1 evaluation · Retrained and fixed original D groups", score_note, False),
        ("val_old_architectures", architectures, "VAL · earlier projection architectures",
         "Selected weights with β=0. Step 0 reproduces the original Final D ranking.",
         score_note + "  — indicates unavailable.", False),
    ]
    rows = []
    for filename, records, title, subtitle, footer, secondary in figures:
        chart(records, filename, title, subtitle, footer, secondary=secondary)
        rows.extend({**{k: v for k, v in r.items() if k != "position"}, "panel": filename} for r in records)
    archive = legacy_val()
    chart(archive, "archive_models", "Early archived models · original evaluation",
          "Representative historical models including head_023 and V3 D_semantic.",
          "Earlier micro-F1 and current clinical agreement use different definitions. Interpret results within each recorded gallery. — indicates unavailable.",
          custom_panels=[("mention_micro_F1_13", "Earlier 13-label micro-F1 ↑", None, (0, .68)),
                         ("RadGraph_ER_F1", "RadGraph ER F1 ↑", None, (0, .43)),
                         ("pos_keep", "Positive preservation ↑", None, (0, .75)),
                         ("uid_r5", "UID Recall@5 ↑", None, (0, .105))])
    rows.extend({**{k: v for k, v in r.items() if k != "position"}, "panel": "archive_models"} for r in archive)
    pd.DataFrame(rows).to_csv(OUT / "model_scores.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
