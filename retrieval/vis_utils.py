"""Shared notebook plots for X-ray pairs, learning curves, and retrieval metrics."""

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def show_data_samples(rows, count=3, seed=42):
    train = rows.loc[rows.split.eq("train")]
    for row in train.sample(n=min(count, len(train)), random_state=seed).itertuples():
        fig, axes = plt.subplots(1, 2, figsize=(7, 3))
        for axis, view, source in zip(axes, ("Frontal", "Lateral"), (row.frontal_path, row.lateral_path)):
            with Image.open(source) as image:
                axis.imshow(image.convert("L"), cmap="gray")
            axis.set_title(view)
            axis.axis("off")
        fig.suptitle(f"Training study {row.uid}")
        fig.tight_layout()
        plt.show()


def plot_learning_curves(results):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for method, fitted in results.items():
        color = "#a6511b" if method == "D" else "#087b72"
        curve = fitted.curve
        axes[0].plot(curve.step, curve.train_loss, label=f"Model {method}", color=color)
        axes[1].plot(curve.step, curve.clinical_score, label=f"Model {method}", color=color)
        axes[1].axvline(fitted.best_step, color=color, linestyle="--", alpha=0.55)
    axes[0].set(xlabel="Update", ylabel="Cross-entropy", title="TRAIN loss")
    axes[1].set(xlabel="Update", ylabel="Clinical agreement", title="VAL checkpoint selection")
    axes[1].legend()
    return fig


def plot_comparison(table, split):
    panels = [("clinical_score", "Clinical agreement"),
              ("RadGraph_ER_F1", "RadGraph ER F1"),
              ("BERTScore_F1", "BERTScore F1"), ("R@5", "UID Recall@5 (%)")]
    colors = {"A": "#59758b", "B": "#0f7b71", "C": "#8b9eb1", "D": "#a6511b"}
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for axis, (metric, title) in zip(axes.flat, panels):
        axis.set_title(title)
        if metric not in table:
            axis.text(0.5, 0.5, "Not computed in this run", ha="center", va="center",
                      transform=axis.transAxes)
            axis.set_xticks([])
            continue
        recall = metric == "R@5"
        values = table[metric].to_numpy() * (100 if recall else 1)
        bars = axis.bar(table.method, values, color=[colors[name] for name in table.method])
        axis.bar_label(bars, fmt="%.2f" if recall else "%.4f", padding=2, fontsize=8)
        floor = min(0, np.nanmin(values)) * 1.15
        axis.set_ylim(floor, max(0.01, np.nanmax(values)) * 1.18)
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle(f"{split.upper()} report retrieval · Models A–D")
    return fig
