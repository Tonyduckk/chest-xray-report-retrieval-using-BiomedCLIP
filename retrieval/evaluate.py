"""Shared cosine scoring and UID ranking; content evaluation is in report_evaluation.py."""

import numpy as np
import torch

# Queries and gallery reports follow the manifest, so paired reports share the query row index.
# Rank the split-wide gallery with a reproducible random order for tie-breaking.
def rank_scores(scores, gallery_seed=2026):
    """
    Rank the full report gallery and measure original-pair retrieval.

    Args:
    - scores: Finite NumPy array of shape (N, N), with queries as rows and
      candidate reports as columns. Query i's correct report must be column i.
    - gallery_seed: Seed for the fixed gallery permutation used to break ties.

    Returns:
    - A dictionary with metrics (R@1, R@5, R@10, median_rank), one-based
      paired ranks of shape (N,), zero-based candidate order of shape (N, N),
      and the original scores. Recall values are fractions between 0 and 1.
    """
    n = len(scores)
    if scores.shape != (n, n) or n == 0 or not np.isfinite(scores).all():
        raise ValueError("Expected a finite, nonempty square score matrix")
    permutation = np.random.default_rng(gallery_seed).permutation(n)
    order = permutation[np.argsort(-scores[:, permutation], axis=1, kind="stable")]
    ranks = (order == np.arange(n)[:, None]).argmax(axis=1) + 1
    metrics = {f"R@{k}": float(np.mean(ranks <= k)) for k in (1, 5, 10)}
    metrics["median_rank"] = float(np.median(ranks))
    return {"metrics": metrics, "ranks": ranks, "order": order, "scores": scores}


@torch.no_grad()
def score_features(features, adapter=None):
    """
    Compute cosine similarities between all images and candidate reports.

    Args:
    - features: Features object containing aligned, normalized image/text
      arrays of shape (N, 512).
    - adapter: Optional ImageAdapter on the selected device. None uses the
      frozen image embeddings directly.

    Returns:
    - A NumPy score matrix of shape (N, N); larger values rank higher.
    """
    images = features.images
    if adapter is not None:
        adapter.eval()
        target_device = next(adapter.parameters()).device
        images = adapter(torch.from_numpy(images).to(target_device)).cpu().numpy()
    return images @ features.texts.T
