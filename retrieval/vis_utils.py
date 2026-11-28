"""Small plotting helpers for the single-model notebook and fixed evaluation."""
import json

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def show_data_samples(rows, count=3, seed=42):
    train = rows.loc[rows.split.eq("train")]
    for row in train.sample(n=min(count, len(train)), random_state=seed).itertuples():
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


def plot_training_history(cfg):
    import pandas as pd
    history = pd.read_csv(cfg.run_dir / "history.csv")
    summary = json.loads((cfg.run_dir / "training_summary.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for name in ("train_loss", "paired_loss", "semantic_loss"):
        axes[0].plot(history.step, history[name], label=name)
    axes[0].set(title="Saved training loss", xlabel="Update", ylabel="Loss")
    axes[0].legend()
    axes[1].plot(history.step, history.val_report_cosine_top1)
    axes[1].axvline(summary["best_step"], color="tab:orange", linestyle="--")
    axes[1].set(title="Saved checkpoint selection", xlabel="Update", ylabel="Teacher cosine")
    fig.tight_layout()
    return fig


def plot_evaluation(table):
    """Keep missing metrics visibly missing; never substitute zero bars."""
    panels = [("finding_P@5", "Finding-label P@5 (positive queries)"),
              ("BERTScore_F1", "BERTScore F1 (raw)"),
              ("RadGraph_ER_F1", "RadGraph ER F1 (partial)"),
              ("RadGraph_complete_F1", "RadGraph complete F1"),
              ("reference_positive_preservation", "Positive preservation"),
              ("positive_to_negative", "Coded positive-to-negative (lower better)")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for axis, (metric, title) in zip(axes.flat, panels):
        axis.set_title(title, fontsize=10)
        if metric not in table:
            axis.text(0.5, 0.5, "Not evaluated", ha="center", va="center", transform=axis.transAxes)
            continue
        values = table[metric].to_numpy(dtype=float)
        for index, value in enumerate(values):
            if np.isfinite(value):
                axis.bar(index, value, color="tab:blue" if table.method.iloc[index] == "D_semantic" else "#98a7b5")
                axis.annotate(f"{value:.4f}", (index, value), ha="center", va="bottom", fontsize=8)
        axis.set_xticks(range(len(table)), table.method, rotation=25, ha="right")
        axis.set_ylim(0, 1.08)
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("Fixed VAL comparison — automated report agreement, not diagnostic accuracy")
    fig.tight_layout()
    return fig
