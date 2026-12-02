"""TRAIN-background calibration and diversity for BiomedCLIP retrieval."""

import numpy as np
from scipy.special import ndtri


def specificity(base_scores, train_gallery_scores, *, mode="percentile"):
    """Return a correction in cosine units using only TRAIN query scores.

    Each gallery column supplies its own background. Percentile mode uses the
    empirical CDF and a normal quantile. Z-score mode uses the background mean
    and regularized deviation. Both use the same typical background scale in
    cosine units. The result can be blended with the original scores at a
    fixed weight, optionally restricted to the base shortlist by the caller.
    """
    base = np.asarray(base_scores, dtype=np.float64)
    reference = np.asarray(train_gallery_scores, dtype=np.float64)
    if (base.ndim != 2 or reference.ndim != 2 or reference.shape[0] < 2
            or base.shape[1] != reference.shape[1] or base.shape[1] < 1):
        raise ValueError("Expected two score matrices with a shared gallery axis")
    if not np.isfinite(base).all() or not np.isfinite(reference).all():
        raise ValueError("Calibrate raw finite scores before masking candidates")

    standard_deviation = reference.std(axis=0)
    scale = max(float(np.median(standard_deviation)), 1e-6)
    if mode == "zscore":
        mean = reference.mean(axis=0)
        standardized = (base - mean) / np.maximum(standard_deviation, 0.25 * scale)
    elif mode == "percentile":
        sorted_scores = np.sort(reference, axis=0)
        standardized = np.empty_like(base)
        for column, scores in enumerate(sorted_scores.T):
            left = np.searchsorted(scores, base[:, column], side="left")
            right = np.searchsorted(scores, base[:, column], side="right")
            percentile = (0.5 * (left + right) + 0.5) / (len(scores) + 1)
            standardized[:, column] = ndtri(percentile)
    else:
        raise ValueError(f"Unknown calibration mode {mode!r}")

    calibrated = scale * np.clip(standardized, -6, 6)
    correction = calibrated - base
    correction -= correction.mean(axis=1, keepdims=True)
    return correction.astype(np.float32)


def diversify(
    scores, eligible, gallery_vectors, gallery_labels, report_groups, *,
    top_k=5, pool=20, diversity_weight=0.04, finding_weight=0.,
    positive_evidence=None, preserve_top1=True, tie_order=None,
):
    """Select reports greedily using relevance and maximum redundancy.

    The pool contains the highest-scoring eligible candidates. Prefer unique
    normalized report groups; relax that preference only when the remaining
    pool cannot fill the list. When enabled, the finding bonus uses caller-
    supplied *image-derived* evidence and the gallery labels. Already covered
    findings get no bonus. The method uses scores in cosine units.
    """
    scores = np.asarray(scores, dtype=np.float32)
    eligible = np.asarray(eligible, dtype=bool)
    vectors = np.asarray(gallery_vectors, dtype=np.float32)
    groups = np.asarray(report_groups)
    if scores.ndim != 2 or scores.shape != eligible.shape:
        raise ValueError("Scores and eligibility must be aligned query-by-gallery matrices")
    queries, candidates = scores.shape
    if (vectors.ndim != 2 or vectors.shape[0] != candidates or groups.shape != (candidates,)
            or not np.isfinite(vectors).all() or not np.isfinite(scores[eligible]).all()):
        raise ValueError("Gallery vectors, report groups and scores must be aligned and finite")
    if top_k < 1 or pool < top_k or np.any(eligible.sum(axis=1) < top_k):
        raise ValueError("Each query needs at least K eligible candidates, with pool >= K")
    if diversity_weight < 0 or finding_weight < 0:
        raise ValueError("Diversity and finding weights must be nonnegative")

    priority = np.arange(candidates) if tie_order is None else np.asarray(tie_order)
    if priority.shape != (candidates,) or not np.array_equal(np.sort(priority), np.arange(candidates)):
        raise ValueError("Tie order must be a permutation of the gallery indices")
    ranked_scores = np.where(eligible[:, priority], scores[:, priority], -np.inf)
    order = priority[np.argsort(-ranked_scores, axis=1, kind="stable")[:, :pool]]
    relevance = np.take_along_axis(scores, order, axis=1)
    remaining = np.take_along_axis(eligible, order, axis=1)
    group = groups[order]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = vectors / np.maximum(norms, 1e-8)
    pool_vectors = normalized[order] if diversity_weight else None

    covered = evidence = positive = None
    if finding_weight:
        labels = np.asarray(gallery_labels)
        evidence = np.asarray(positive_evidence, dtype=np.float32)
        if (labels.ndim != 2 or len(labels) != candidates or evidence.shape != (queries, labels.shape[1])
                or not np.isfinite(evidence).all() or np.any((evidence < 0) | (evidence > 1))):
            raise ValueError("Finding-aware ranking requires aligned image evidence and gallery labels")
        positive = labels[order] == 1
        covered = np.zeros_like(evidence, dtype=bool)
        evidence = evidence / np.maximum(evidence.sum(axis=1, keepdims=True), 1)

    selected = np.empty((queries, top_k), dtype=np.int64)
    seen_group = np.zeros_like(remaining)
    redundancy = np.zeros_like(relevance)
    query = np.arange(queries)
    for rank in range(top_k):
        if rank == 0 and preserve_top1:
            pick = np.zeros(queries, dtype=np.intp)
        else:
            utility = relevance - diversity_weight * redundancy
            if finding_weight:
                novel_evidence = evidence * ~covered
                bonus = np.einsum("qkf,qf->qk", positive, novel_evidence)
                utility += finding_weight * bonus
            unique = remaining & ~seen_group
            available = np.where(unique.any(axis=1, keepdims=True), unique, remaining)
            pick = np.where(available, utility, -np.inf).argmax(axis=1)
        selected[:, rank] = order[query, pick]
        remaining[query, pick] = False
        seen_group |= group == group[query, pick, None]
        if pool_vectors is not None and rank + 1 < top_k:
            picked_vectors = pool_vectors[query, pick]
            similarity = np.einsum("qkd,qd->qk", pool_vectors, picked_vectors)
            np.maximum(redundancy, np.minimum(similarity, 1.), out=redundancy)
        if covered is not None:
            covered |= positive[query, pick]
    return selected
