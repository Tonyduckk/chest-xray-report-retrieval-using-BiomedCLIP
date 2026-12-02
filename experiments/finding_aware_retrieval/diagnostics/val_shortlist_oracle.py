"""Estimate how much a perfect report reranker could recover on Final D VAL.

These diagnostic oracles use the reference report labels. They are neither
deployable methods nor estimates of learned-reranker performance.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd
import torch

from retrieval.config import Config
from retrieval.final_model import load_final_model
from retrieval.radgraph import score_radgraph
from retrieval.report_evaluation import CONDITIONS, _load_labels
from retrieval.semantic import load_report_features


def summarize(rows, top, keep_pos, keep_neg, flip_pos, flip_neg, positive, negative, teacher):
    queries = np.arange(len(rows))
    matched_pos = keep_pos[queries, top]
    contradicted_pos = flip_pos[queries, top]
    matched_neg = keep_neg[queries, top]
    contradicted_neg = flip_neg[queries, top]
    has_positive = positive.any(axis=1)
    top_share = np.unique(top, return_counts=True)[1].max() / len(rows)
    abnormal_share = np.unique(top[has_positive], return_counts=True)[1].max() / has_positive.sum()
    group_share = (
        np.unique(rows.report_group.to_numpy()[top], return_counts=True)[1].max() / len(rows)
    )
    pos_keep = matched_pos.sum() / positive.sum()
    neg_keep = matched_neg.sum() / negative.sum()
    pos_flip = contradicted_pos.sum() / positive.sum()
    neg_flip = contradicted_neg.sum() / negative.sum()
    stats = {
        "clinical": 0.5 * (pos_keep + neg_keep - pos_flip - neg_flip),
        "pos_keep": pos_keep,
        "neg_keep": neg_keep,
        "pos_flip": pos_flip,
        "neg_flip": neg_flip,
        "queries_with_positive": int(has_positive.sum()),
        "positive_queries_with_a_match": np.mean(matched_pos[has_positive] > 0),
        "positive_queries_with_all_preserved": np.mean(
            matched_pos[has_positive] == positive[has_positive].sum(axis=1)
        ),
        "all_query_uid_concentration": top_share,
        "positive_query_uid_concentration": abnormal_share,
        "report_text_concentration": group_share,
        "teacher_report_cosine": np.einsum("ij,ij->i", teacher, teacher[top]).mean().item(),
    }
    frame = pd.DataFrame(
        {
            "query_uid": rows.uid,
            "top1_uid": rows.uid.to_numpy()[top],
            "reference_report": rows.report,
            "retrieved_report": rows.report.to_numpy()[top],
        }
    )
    return stats, frame


def main():
    torch.set_num_threads(2)
    cfg = Config()
    rows, scores = load_final_model(device="cpu").score_cached_queries(split="val")
    labels = _load_labels(cfg.run_dir / "val" / "chexbert_pairs.csv", rows)[:, :13]
    teacher = load_report_features(cfg, "val")
    positive, negative = labels == 1, labels == 2
    eligible = (rows.group_id.to_numpy()[:, None] != rows.group_id.to_numpy()) & (
        rows.report_group.to_numpy()[:, None] != rows.report_group.to_numpy()
    )
    perm = np.random.default_rng(cfg.gallery_seed).permutation(len(rows))
    allowed = eligible[:, perm]
    order = perm[np.argsort(-np.where(allowed, scores[:, perm], -np.inf), axis=1, kind="stable")]
    rank_eligible = np.take_along_axis(eligible, order, axis=1)
    if not rank_eligible[:, :20].all():
        raise ValueError("VAL shortlists have fewer than 20 eligible reports")

    keep_events = positive[:, None, :] & positive[None, :, :]
    pos_to_neg = positive[:, None, :] & negative[None, :, :]
    neg_to_pos = negative[:, None, :] & positive[None, :, :]
    keep_pos = keep_events.sum(axis=2)
    keep_neg = (negative[:, None, :] & negative[None, :, :]).sum(axis=2)
    flip_pos = pos_to_neg.sum(axis=2)
    flip_neg = neg_to_pos.sum(axis=2)
    clinical_units = (keep_pos - flip_pos) * negative.sum() + (keep_neg - flip_neg) * positive.sum()
    queries = np.arange(len(rows))
    baseline = order[:, 0]
    existing_flip = pos_to_neg[queries, baseline] | neg_to_pos[queries, baseline]
    safe = (
        ~((pos_to_neg | neg_to_pos) & ~existing_flip[:, None, :]).any(axis=2)
        & (clinical_units >= clinical_units[queries, baseline, None])
    )

    def portfolio(pick):
        return summarize(
            rows, pick, keep_pos, keep_neg, flip_pos, flip_neg, positive, negative, teacher
        )

    summaries, frames = {}, {}
    summaries["baseline"], frames["baseline"] = portfolio(baseline)
    availability = []
    by_finding = {}
    for k in (1, 5, 10, 20, len(rows)):
        candidates = order[:, :k]
        q = queries[:, None]
        valid = rank_eligible[:, :k]
        this_keep = keep_pos[q, candidates]
        this_clinical = clinical_units[q, candidates]
        any_positive_events = (keep_events[q, candidates] & valid[..., None]).any(axis=1)
        best_positive_count = np.where(valid, this_keep, -1).max(axis=1)
        availability.append(
            {
                "k": "entire_eligible_gallery" if k == len(rows) else k,
                "positive_event_coverage_across_reports": np.sum(any_positive_events) / positive.sum(),
                "max_single_report_positive_preservation": best_positive_count.sum() / positive.sum(),
                "positive_queries_with_any_match": np.mean(best_positive_count[positive.any(1)] > 0),
                "positive_queries_with_full_match": np.mean(
                    best_positive_count[positive.any(1)] == positive.sum(1)[positive.any(1)]
                ),
                "positive_queries_that_could_preserve_more": int(
                    np.sum(best_positive_count > keep_pos[queries, baseline])
                ),
            }
        )
        by_finding[str(k)] = {
            name: {"reference_positives": int(positive[:, j].sum()), "covered": int(any_positive_events[:, j].sum())}
            for j, name in enumerate(CONDITIONS[:13])
        }
        new_flip_safe = valid & safe[q, candidates]
        max_safe = np.where(new_flip_safe, this_keep, -1).max(axis=1)
        for name, selectable in (
            ("clinical_oracle", valid),
            ("positive_oracle", valid & (this_keep == best_positive_count[:, None])),
            (
                "no_new_flip_oracle",
                new_flip_safe & (this_keep == max_safe[:, None]),
            ),
        ):
            tag = f"{name}_{'gallery' if k == len(rows) else k}"
            selected = candidates[queries, np.argmax(np.where(selectable, this_clinical, -np.inf), axis=1)]
            summaries[tag], frames[tag] = portfolio(selected)
            summaries[tag]["reordered_queries"] = int(np.sum(selected != baseline))

    rg = score_radgraph(cfg, frames)
    for row in rg.itertuples(index=False):
        summaries[row.method]["RadGraph_ER_F1"] = row.RadGraph_ER_F1
    result = {
        "split": "VAL only",
        "query_count": len(rows),
        "reference_positive_events": int(positive.sum()),
        "reference_explicit_negative_events": int(negative.sum()),
        "reference_positive_queries": int(positive.any(1).sum()),
        "gallery_mask": "same study group and same normalized report excluded",
        "role": "hindsight oracle, diagnostic only; may use reference labels",
        "availability": availability,
        "per_finding_availability": by_finding,
        "oracle_scores": summaries,
    }
    path = Path(__file__).with_name("val_shortlist_oracle.json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(availability).round(4).to_string(index=False))
    print(pd.DataFrame(summaries).T.round(4).to_string())


if __name__ == "__main__":
    main()
