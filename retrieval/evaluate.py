"""验证/最终测试：同一完整候选库比较 random、frozen 和 adapter。"""

import numpy as np
import pandas as pd
import torch

from .features import load_features
from .models.biomedclip import load_adapter
from .utils import device, save_json


# query 与 gallery 都按 manifest 排列，每个 query 的原配对报告位于同一行号。
# 在整个 split 的候选库排名；固定随机 gallery 顺序消除相同分数的行号偏向。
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
        images = adapter(torch.from_numpy(images).to(device())).cpu().numpy()
    return images @ features.texts.T


# 每个方法选同一批 query，导出原报告及 top-K，供人工检查否定、侧别及病理差异。
def export_cases(cfg, features, result, directory, method):
    """
    Save top-K reports for a reproducible random subset of image queries.

    Args:
    - cfg: Config specifying case_count and top_k.
    - features: Features object containing the query/gallery manifest rows.
    - result: Dictionary returned by rank_scores for these same rows.
    - directory: Existing pathlib.Path directory for the output CSV.
    - method: Method name used in the output filename, such as "frozen".

    Returns:
    - None. Writes <method>_topk.csv with query paths, reference and retrieved
      reports, scores, and indicators of original-pair matches.
    """
    rows = features.rows
    selected = np.random.default_rng(42).choice(len(rows), min(cfg.case_count, len(rows)), replace=False)
    records = []
    for query in selected:
        for rank, candidate in enumerate(result["order"][query, :cfg.top_k], 1):
            records.append({"query_uid": rows.iloc[query].uid, "image_path": rows.iloc[query].image_path,
                "frontal_path": rows.iloc[query].frontal_path, "lateral_path": rows.iloc[query].lateral_path,
                "view": features.metadata["view"],
                "reference_report": rows.iloc[query].report, "rank": rank,
                "candidate_uid": rows.iloc[candidate].uid, "retrieved_report": rows.iloc[candidate].report,
                "score": float(result["scores"][query, candidate]), "paired_match": bool(query == candidate)})
    pd.DataFrame(records).to_csv(directory / f"{method}_topk.csv", index=False)


def evaluate(cfg, split="val", *, include_adapter=True, final_test=False):
    """
    Compare retrieval methods using the same full candidate-report gallery.

    Args:
    - cfg: Config specifying cached features, the selected run, and output paths.
    - split: "val" for model selection or "test" for final evaluation.
    - include_adapter: Whether to load and evaluate the saved adapter alongside
      the random-ranking and frozen-BiomedCLIP baselines.
    - final_test: Must be True to evaluate test after model selection.

    Returns:
    - A dictionary with features, per-method ranking results in methods,
      a comparison DataFrame in table, and the evaluated split name.

    Notes:
    - Saves comparison metrics, per-query ranks, and top-K cases under
      cfg.run_dir / split. No parameters are updated.
    """
    if split not in ("val", "test"):
        raise ValueError("Use val for tuning and test for final evaluation")
    if split == "test" and not final_test:
        raise ValueError("Select all hyperparameters on val before setting final_test=True")
    features = load_features(cfg, split)
    # 先校验 checkpoint，缺失或不匹配时不会悄悄把 frozen 当成训练结果。
    adapter = load_adapter(cfg, features.signature) if include_adapter else None
    n = len(features.rows)
    methods = {
        "random": rank_scores(np.random.default_rng(cfg.gallery_seed).random((n, n)), cfg.gallery_seed),
        "frozen": rank_scores(score_features(features), cfg.gallery_seed),
    }
    if include_adapter:
        methods["adapter"] = rank_scores(score_features(features, adapter), cfg.gallery_seed)
    directory = cfg.run_dir / split
    directory.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([{"method": method, "view": cfg.view, "queries": n, "gallery_size": n,
                          "split": split, **result["metrics"]}
                          for method, result in methods.items()])
    table.to_csv(directory / "comparison.csv", index=False)
    for method, result in methods.items():
        pd.DataFrame({"query_uid": features.rows.uid, "paired_rank": result["ranks"],
                      "top1_uid": features.rows.uid.to_numpy()[result["order"][:, 0]]}).to_csv(
                          directory / f"{method}_ranks.csv", index=False)
        export_cases(cfg, features, result, directory, method)
    save_json({"split": split, "feature_signature": features.signature,
               "gallery_seed": cfg.gallery_seed, "methods": list(methods),
               "relevance": "original paired study UID; one report per study"}, directory / "evaluation.json")
    print(table.to_string(index=False))
    return {"features": features, "methods": methods, "table": table, "split": split, "cfg": cfg}


# 可独立执行：python -m retrieval.evaluate --split val；最终测试额外传 --final-test。
if __name__ == "__main__":
    import argparse
    from .config import Config
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    evaluate(Config(), args.split, include_adapter=not args.baseline_only, final_test=args.final_test)
