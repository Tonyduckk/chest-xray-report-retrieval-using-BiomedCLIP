"""Proposal 的定性分析：查看 top-K 报告，绘制相似度目标的 ViT Grad-CAM。"""

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .models.biomedclip import load_adapter, load_encoder
from .utils import device


# 显示输入胸片、原报告及检索结果；query_index 选择固定案例，不只挑成功案例。
def show_case(cfg, evaluation, method="adapter", query_index=0):
    """
    Display a query image and print its reference and top-K retrieved reports.

    Args:
    - cfg: Config specifying the number of reports to display in top_k.
    - evaluation: Dictionary returned by evaluate for the selected split.
    - method: Method name present in evaluation["methods"].
    - query_index: Zero-based row index in evaluation["features"].rows.

    Returns:
    - None. Shows the image and paired rank, and prints the report texts.
    """
    rows = evaluation["features"].rows
    result = evaluation["methods"][method]
    query = rows.iloc[query_index]
    with Image.open(query.image_path) as image:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(image.convert("L"), cmap="gray")
        ax.set_title(f"Query {query.uid}; paired rank {result['ranks'][query_index]}")
        ax.axis("off")
        plt.show()
        plt.close(fig)
    print("Reference:", query.report)
    for rank, index in enumerate(result["order"][query_index, :cfg.top_k], 1):
        print(f"\nTop {rank} | UID {rows.iloc[index].uid}\n{rows.iloc[index].report}")


def gradcam(cfg, evaluation, method="adapter", query_index=0, output_dir=None):
    """Explain a retrieved report through the actual single/dual query path.

    Args:
    - cfg: Matching run configuration for this evaluation.
    - evaluation: Ranking result with its view-specific cached features.
    - method: frozen or adapter; random scores have no image gradient.
    - query_index: Query row to explain.
    - output_dir: Optional new study directory, avoiding writes to historical runs.

    Returns:
    - Saved figure path. For dual queries, both heatmaps target the SAME
      top-1 report and backpropagate through the actual weighted fusion and W.
    """
    if method not in ("frozen", "adapter"):
        raise ValueError("Grad-CAM requires frozen or adapter")
    features = evaluation["features"]
    if cfg.view != features.metadata["view"]:
        raise ValueError("Grad-CAM view differs from the evaluated model")
    candidate = evaluation["methods"][method]["order"][query_index, 0]
    adapter = load_adapter(cfg, features.signature) if method == "adapter" else None
    model, preprocess, _, _, specification = load_encoder(cfg, revision=features.metadata["resolved_revision"])
    query = features.rows.iloc[query_index]
    views = ([("Lateral", query.lateral_path)] if cfg.view == "lateral" else
             [("Frontal", query.frontal_path)])
    if cfg.view == "dual":
        views.append(("Lateral", query.lateral_path))
    tensors = []
    for _, source in views:
        with Image.open(source) as image:
            tensors.append(preprocess(image.convert("RGB")))
    tensor = torch.stack(tensors).to(device()).requires_grad_(True)
    captured = {}

    def capture(module, inputs, output):
        captured["tokens"] = output
        output.retain_grad()

    handle = model.visual.trunk.blocks[-1].norm1.register_forward_hook(capture)
    try:
        with torch.enable_grad():
            vectors = F.normalize(model.encode_image(tensor).float(), dim=-1)
            vector = (vectors[:1] if cfg.view != "dual" else F.normalize(
                cfg.fusion_alpha * vectors[:1] + (1 - cfg.fusion_alpha) * vectors[1:2], dim=-1))
            if adapter is not None:
                vector = adapter(vector)
            text = torch.from_numpy(features.texts[candidate]).to(device())
            (vector[0] * text).sum().backward()
        tokens = captured["tokens"]
        if tokens.grad is None:
            raise RuntimeError("No token gradients for Grad-CAM")
        grid = tuple(model.visual.trunk.patch_embed.grid_size)
        patches = int(np.prod(grid))
        activation = tokens[:, -patches:, :].detach()
        gradients = tokens.grad[:, -patches:, :].detach()
        weights = gradients.mean(dim=1, keepdim=True)
        cams = F.relu((activation * weights).sum(dim=-1)).reshape(len(views), 1, *grid)
        cams = F.interpolate(cams, size=tensor.shape[-2:], mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
    finally:
        handle.remove()
    preprocessing = specification["preprocess_cfg"]
    displays = tensor.detach().cpu().permute(0, 2, 3, 1).numpy()
    displays = np.clip(displays * np.asarray(preprocessing["std"]) + np.asarray(preprocessing["mean"]), 0, 1)
    fig, axes = plt.subplots(len(views), 2, figsize=(8, 4 * len(views)), squeeze=False)
    for index, (view, _) in enumerate(views):
        cam = cams[index]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        axes[index, 0].imshow(displays[index])
        axes[index, 1].imshow(displays[index])
        axes[index, 1].imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
        axes[index, 0].set_title(f"{view}: preprocessed input")
        axes[index, 1].set_title(f"{view}: similarity Grad-CAM")
        for axis in axes[index]:
            axis.axis("off")
    label = evaluation.get("label", method)
    fig.suptitle(f"{label}: query {query.uid}, target report {features.rows.iloc[candidate].uid}")
    fig.tight_layout()
    from pathlib import Path
    directory = Path(output_dir) if output_dir is not None else cfg.run_dir / evaluation["split"]
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{label}_gradcam_{query.uid}.png"
    fig.savefig(target, dpi=160)
    plt.show()
    plt.close(fig)
    return target


def show_data_samples(rows, count=3, seed=42):
    """Display paired TRAIN images and reports before evaluating any model."""
    subset = rows.loc[rows.split.eq("train")].sample(n=min(count, int(rows.split.eq("train").sum())), random_state=seed)
    for row in subset.itertuples():
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        for axis, view, source in zip(axes, ("Frontal", "Lateral"), (row.frontal_path, row.lateral_path)):
            with Image.open(source) as image:
                axis.imshow(image.convert("L"), cmap="gray")
            axis.set_title(f"{view} | UID {row.uid}")
            axis.axis("off")
        fig.tight_layout()
        plt.show()
        plt.close(fig)
        print(row.report, "\n")


def plot_metrics(table, title, output_path):
    """Plot retrieval recall (%) and median rank on separate axes; save PNG."""
    from pathlib import Path
    names = table.method.tolist()
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(max(10, len(names) * 1.1), 4.5))
    for offset, metric in enumerate(("R@1", "R@5", "R@10")):
        axes[0].bar(x + (offset - 1) * 0.25, 100 * table[metric], width=0.25, label=metric)
    axes[0].set_ylabel("Recall (%) — higher is better")
    axes[0].set_ylim(0, 100)
    axes[0].legend()
    axes[1].bar(x, table.median_rank, color="#688ca6")
    axes[1].set_ylabel("Median paired rank — lower is better")
    for axis in axes:
        axis.set_xticks(x, names, rotation=45, ha="right")
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle(title)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_retrieval_diagnostics(table, title, output_path):
    """Plot top-1 concentration and distinct retrieved report counts.

    Args:
    - table: Nonempty DataFrame returned by retrieval_diagnostics.
    - title: Display title identifying the methods and evaluation split.
    - output_path: PNG destination; parent directories are created as needed.

    Returns:
    - None. Saves and displays a figure; no model inference is performed.

    Notes:
    - Read together with paired recall. Lower concentration alone does not
      imply better report content or retrieval accuracy.
    """
    from pathlib import Path
    names = table.method.tolist()
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(max(10, len(names) * 1.1), 4.5))
    shares = 100 * table.most_frequent_top1_share
    bars = axes[0].bar(x, shares, color="#bd6039")
    axes[0].bar_label(bars, labels=[f"{value:.1f}%" for value in shares], padding=3)
    axes[0].set_ylabel("Most frequent top-1 report: query share (%)")
    axes[0].set_ylim(0, 110)
    bars = axes[1].bar(x, table.unique_top1_reports, color="#366aa2")
    axes[1].bar_label(bars, padding=3)
    axes[1].set_ylabel("Distinct top-1 report UIDs")
    axes[1].set_ylim(0, max(1, float(table.unique_top1_reports.max()) * 1.2))
    for axis in axes:
        axis.set_xticks(x, names, rotation=45, ha="right")
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle(title + " — interpret together with recall")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_training(histories, output_path):
    """Plot each independent run's loss and validation R@5 against update steps.

    Args:
    - histories: Mapping from run labels to training history DataFrames.
    - output_path: Figure destination.

    Notes:
    - Raw InfoNCE losses use different negative counts for small batches;
      compare trends within a run, not loss levels across sample budgets.
    """
    from pathlib import Path
    if not histories:
        print("No training histories: enable training or load completed runs first.")
        return
    has_semantic = any("val_report_cosine_top1" in history for history in histories.values())
    fig, axes = plt.subplots(1, 3 if has_semantic else 2, figsize=(16 if has_semantic else 12, 4))
    for name, history in histories.items():
        axes[0].plot(history.step, history.train_loss, label=name)
        axes[1].plot(history.step, 100 * history["val_R@5"], label=name)
        if has_semantic and "val_report_cosine_top1" in history:
            axes[2].plot(history.step, history["val_report_cosine_top1"], label=name)
    axes[0].set_ylabel("Training objective (within-run trend)")
    if has_semantic:
        axes[2].set_ylabel("Validation report cosine (selection proxy)")
    axes[1].set_ylabel("Validation Recall@5 (%)")
    for axis in axes:
        axis.set_xlabel("Optimizer updates")
        axis.legend()
        axis.grid(alpha=0.2)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_sample_efficiency(table, output_path):
    """Compare B/D at identical study counts, with frozen A/C reference lines."""
    from pathlib import Path
    # Tuned full-data variants vary hyperparameters, so they are a separate
    # comparison rather than extra points on the original sample-budget curves.
    table = table.loc[~table.method.isin(["B_tuned", "D_tuned"])].copy()
    if not table.method.str.startswith(("B_", "D_")).any():
        print("Sample-efficiency curves require at least one completed B/D run.")
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, metric in zip(axes, ("R@1", "R@5")):
        for prefix, color in (("B_", "#366aa2"), ("D_", "#bd6039")):
            subset = table.loc[table.method.str.startswith(prefix)].sort_values("train_samples")
            if not subset.empty:
                axis.plot(subset.train_samples, 100 * subset[metric], "o-", label=prefix[0], color=color)
        for name, color in (("A", "#366aa2"), ("C", "#bd6039")):
            row = table.loc[table.method.eq(name)]
            if not row.empty:
                axis.axhline(100 * row.iloc[0][metric], linestyle="--", color=color, label=f"{name} frozen")
        axis.set_xscale("log", base=2)
        axis.set_xlabel("Number of training studies (log scale)")
        axis.set_ylabel(f"{metric} (%)")
        axis.grid(alpha=0.2)
        axis.legend()
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_search_results(results, output_path):
    """Visualize sampled joint settings and best validation scores seen so far.

    Args:
    - results: Completed trial table returned by run_random_search.
    - output_path: Destination PNG path.

    Returns:
    - None. Saves and displays validation curves and a learning-rate scatter.
      Other parameters vary together, so the scatter is not a controlled
      learning-rate ablation. Trial 0 is the original reference configuration.
    """
    from pathlib import Path
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for family, color in (("B", "#366aa2"), ("D", "#bd6039")):
        subset = results.loc[results.family.eq(family)].sort_values("trial")
        if subset.empty:
            continue
        scores = 100 * subset["val_R@5"]
        axes[0].plot(subset.trial, scores, "o-", color=color, alpha=0.6, label=family)
        axes[0].plot(subset.trial, scores.cummax(), "--", color=color, label=f"{family} best so far")
        axes[1].scatter(subset.learning_rate, scores, color=color, label=family)
    axes[0].set_xlabel("Trial (0 = original settings)")
    axes[1].set_xlabel("Learning rate (joint random configurations)")
    axes[1].set_xscale("log")
    for axis in axes:
        axis.set_ylabel("Validation Recall@5 (%)")
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.2)
        axis.legend()
    fig.suptitle("Random search — select with validation only")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def show_comparison_case(bundle, query_index, output_dir, names=("A", "B_all", "C", "D_all")):
    """Show the same query, reference and top-1 reports for all four methods.

    Args:
    - bundle: Combined results on one shared split.
    - query_index: Fixed query chosen independently of retrieval success.
    - output_dir: Destination for the paired image and report CSV.
    - names: Methods to compare, defaulting to the main full-training A-D table.

    Returns:
    - DataFrame of top-1 reports and original-pair ranks for this query.
    """
    from pathlib import Path
    import pandas as pd
    first = next(iter(bundle["evaluations"].values()))
    row = first["features"].rows.iloc[query_index]
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for axis, view, source in zip(axes, ("Frontal (A/B/C/D)", "Lateral (C/D only)"), (row.frontal_path, row.lateral_path)):
        with Image.open(source) as image:
            axis.imshow(image.convert("L"), cmap="gray")
        axis.set_title(view)
        axis.axis("off")
    fig.suptitle(f"{bundle['split']} query UID {row.uid}")
    fig.tight_layout()
    fig.savefig(directory / f"case_{row.uid}.png", dpi=160)
    plt.show()
    plt.close(fig)
    print("Reference:", row.report)
    records = []
    for name in names:
        evaluation = bundle["evaluations"][name]
        result = evaluation["methods"][evaluation["selected_method"]]
        candidate = evaluation["features"].rows.iloc[result["order"][query_index, 0]]
        records.append({"method": name, "query_uid": row.uid, "reference_report": row.report,
                        "paired_rank": int(result["ranks"][query_index]), "top1_uid": candidate.uid,
                        "top1_report": candidate.report})
        print(f"\n{name} | paired rank {result['ranks'][query_index]} | top-1 UID {candidate.uid}\n{candidate.report}")
    table = pd.DataFrame(records)
    table.to_csv(directory / f"case_{row.uid}.csv", index=False)
    return table


def plot_report_metrics(table, title, output_path, *, show=True):
    """Plot content metrics separately from UID recall and clinical accuracy.

    Args:
    - table: Per-method table with report cosine, exact text and optional BERTScore.
    - title: Experiment and split description.
    - output_path: PNG destination.
    - show: Display interactively; False is suitable for command-line scoring.

    Returns:
    - None. Displays and saves one axis per metric with explicit units.
    """
    from pathlib import Path
    metrics = [("report_cosine_top1", "Teacher report cosine (selection proxy)"),
               ("exact_text_R@1", "Exact report text match (fraction)")]
    if "BERTScore_F1" in table:
        metrics.append(("BERTScore_F1", "Independent BERTScore F1 (raw)"))
    if "micro_F1" in table:
        metrics.append(("micro_F1", "CheXbert report-label micro F1"))
    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5), squeeze=False)
    for axis, (key, label) in zip(axes[0], metrics):
        values = table[key].astype(float)
        axis.bar(np.arange(len(table)), values)
        axis.set_xticks(np.arange(len(table)), table.method, rotation=65, ha="right")
        axis.set_ylabel(label)
        axis.set_ylim(-1 if key == "report_cosine_top1" else 0, 1)
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle(title + " — report similarity is not diagnostic accuracy")
    fig.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
