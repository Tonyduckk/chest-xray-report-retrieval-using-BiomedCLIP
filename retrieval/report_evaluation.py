"""Measure report agreement and exact-study retrieval on a fixed split."""

import numpy as np
import pandas as pd

from .evaluate import rank_scores


def eligible_reports(queries, gallery):
    """Exclude identical normalized reports and members of the same study group."""
    different_text = queries.report_group.to_numpy()[:, None] != gallery.report_group.to_numpy()
    different_group = queries.group_id.to_numpy()[:, None] != gallery.group_id.to_numpy()
    allowed = different_text & different_group
    if not allowed.any(axis=1).all():
        raise ValueError("Every query needs at least one candidate outside its study and report group")
    return allowed


def eligible_top1(scores, allowed, gallery_seed):
    permutation = np.random.default_rng(gallery_seed).permutation(scores.shape[1])
    candidates = np.where(allowed[:, permutation], scores[:, permutation], -np.inf)
    return permutation[candidates.argmax(axis=1)]


def clinical_agreement(labels, top1):
    """Compare the state of each of the 13 findings against the reference."""
    positive = labels[:, :13] == 1
    negative = labels[:, :13] == 2
    retrieved = labels[top1, :13]
    positive_total = int(positive.sum())
    negative_total = int(negative.sum())
    pos_keep = int((positive & (retrieved == 1)).sum())
    neg_keep = int((negative & (retrieved == 2)).sum())
    pos_flip = int((positive & (retrieved == 2)).sum())
    neg_flip = int((negative & (retrieved == 1)).sum())
    rates = {
        "reference_positive_preservation": pos_keep / positive_total if positive_total else np.nan,
        "reference_negative_preservation": neg_keep / negative_total if negative_total else np.nan,
        "positive_to_negative": pos_flip / positive_total if positive_total else np.nan,
        "negative_to_positive": neg_flip / negative_total if negative_total else np.nan,
    }
    rates["clinical_score"] = 0.5 * (
        rates["reference_positive_preservation"] + rates["reference_negative_preservation"]
        - rates["positive_to_negative"] - rates["negative_to_positive"]
    )
    return rates


def evaluate_reports(scores, rows, labels, gallery_seed=2026):
    """Return alternative-report content metrics and separate full-gallery UID recall."""
    ranking = rank_scores(scores, gallery_seed)
    top1 = eligible_top1(scores, eligible_reports(rows, rows), gallery_seed)
    reports = rows.report.to_numpy()
    pairs = pd.DataFrame({
        "query_uid": rows.uid,
        "top1_uid": rows.uid.to_numpy()[top1],
        "reference_report": reports,
        "retrieved_report": reports[top1],
    })
    counts = np.bincount(top1, minlength=len(rows))
    summary = {
        **clinical_agreement(labels, top1),
        **ranking["metrics"],
        "most_frequent_top1_share": counts.max() / len(rows),
        "queries": len(rows),
    }
    return summary, pairs


def score_ranked_labels(labels, order, ks=(1, 5, 10)):
    """Score shared-positive relevance and Top-1 label events using raw head codes.

    Positive=1, negative=2, blank=0 and uncertain=3. No Finding is binary.
    Finding P@K excludes queries without a positive in the first 13 heads;
    explicit-normal P@5 requires No Finding=1 AND no positive finding.
    Returns (summary, per_query); undefined denominators produce NaN, never zero.
    """
    labels, order = np.asarray(labels), np.asarray(order)
    n = len(labels)
    if (labels.shape != (n, 14) or n == 0 or labels.dtype.kind not in "iu"
            or not np.isin(labels[:, :13], [0, 1, 2, 3]).all()
            or not np.isin(labels[:, 13], [0, 1]).all()):
        raise ValueError("Expected nonempty (N,14) integer internal CheXbert codes")
    if (order.shape != (n, n) or order.dtype.kind not in "iu"
            or not np.all(np.sort(order, axis=1) == np.arange(n))
            or not ks or any(type(k) is not int or not 1 <= k <= n for k in ks)):
        raise ValueError("Expected complete gallery permutations and valid K values")
    positive, negative = labels[:, :13] == 1, labels[:, :13] == 2
    eligible = positive.any(axis=1)
    normal = (labels[:, 13] == 1) & ~eligible
    relevant = positive.astype(np.int8) @ positive.astype(np.int8).T > 0
    summary = {"eligible_positive_queries": int(eligible.sum()),
               "positive_query_coverage": float(eligible.mean()),
               "eligible_explicit_normal_queries": int(normal.sum()),
               "explicit_normal_query_coverage": float(normal.mean())}
    per_query = pd.DataFrame({"eligible_positive_query": eligible,
                              "eligible_explicit_normal_query": normal})
    for k in ks:
        value = np.take_along_axis(relevant, order[:, :k], axis=1).mean(axis=1)
        per_query[f"finding_P@{k}"] = np.where(eligible, value, np.nan)
        summary[f"finding_P@{k}"] = float(value[eligible].mean()) if eligible.any() else np.nan
    k = min(5, n)
    normal_precision = normal[order[:, :k]].mean(axis=1)
    per_query["explicit_normal_P@5"] = np.where(normal, normal_precision, np.nan)
    summary["explicit_normal_P@5"] = float(normal_precision[normal].mean()) if normal.any() else np.nan
    predicted = labels[order[:, 0], :13]
    counts = {"reference_positive": positive.sum(axis=1), "reference_negative": negative.sum(axis=1),
              "positive_preserved": (positive & (predicted == 1)).sum(axis=1),
              "positive_to_negative": (positive & (predicted == 2)).sum(axis=1),
              "positive_to_unknown": (positive & np.isin(predicted, [0, 3])).sum(axis=1),
              "negative_to_positive": (negative & (predicted == 1)).sum(axis=1)}
    for name, values in counts.items():
        per_query[f"{name}_count"] = values
        summary[f"{name}_count"] = int(values.sum())
    for name, numerator, denominator in (
            ("reference_positive_preservation", "positive_preserved", "reference_positive"),
            ("positive_to_negative", "positive_to_negative", "reference_positive"),
            ("positive_to_unknown", "positive_to_unknown", "reference_positive"),
            ("negative_to_positive", "negative_to_positive", "reference_negative")):
        total = summary[f"{denominator}_count"]
        summary[name] = summary[f"{numerator}_count"] / total if total else np.nan
        per_query[name] = np.divide(counts[numerator], counts[denominator],
            out=np.full(n, np.nan), where=counts[denominator] != 0)
    return summary, per_query
