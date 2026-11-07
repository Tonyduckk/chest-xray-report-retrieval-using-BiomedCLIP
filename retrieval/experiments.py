"""Coordinate A/B/C/D experiments, summaries and the final test protocol."""

from dataclasses import replace
import json

import numpy as np
import pandas as pd

from .evaluate import evaluate
from .features import load_features
from .models.biomedclip import load_adapter
from .protocol import training_indices, training_spec
from .utils import file_hash, save_json


def build_experiments(cfg):
    """Create A/C and independent B/D configurations for nested sample budgets.

    Args:
    - cfg: Base configuration whose run_name identifies the whole experiment.

    Returns:
    - Ordered mapping from labels (A, B_4, ..., C, D_all) to Config objects.
      Oversized budgets are explicitly omitted; 'all' is always present.
    """
    rows = pd.read_csv(cfg.manifest_path, dtype=str, keep_default_na=False)
    rows = rows.loc[rows.split.eq("train")].reset_index(drop=True)
    if len(rows) < 2 or any(not isinstance(n, int) or n < 2 for n in cfg.sample_budgets):
        raise ValueError("In-batch contrastive learning requires at least two studies")
    sizes = sorted({n for n in cfg.sample_budgets if n < len(rows)}) + [None]
    omitted = [n for n in cfg.sample_budgets if n >= len(rows)]
    if omitted:
        print("Budgets covered by 'all' or larger than train and omitted:", omitted)
    runs = {}
    selections = {}
    for family, view, baseline in (("B", "frontal", "A"), ("D", "dual", "C")):
        runs[baseline] = replace(cfg, run_name=f"{cfg.run_name}/{baseline}", view=view, train_samples=None)
        for n in sizes:
            label = f"{family}_{n if n is not None else 'all'}"
            run = replace(cfg, run_name=f"{cfg.run_name}/{label}", view=view, train_samples=n)
            runs[label] = run
            selections[label] = rows.iloc[training_indices(run, rows)].uid.tolist()
    plan = {"manifest_sha256": file_hash(cfg.manifest_path), "subset_seed": cfg.subset_seed,
            "unit": "paired studies, not samples per class", "training_uids": selections}
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    target = cfg.run_dir / "sampling_plan.json"
    if target.exists() and json.loads(target.read_text(encoding="utf-8")) != plan:
        raise FileExistsError("Sampling plan changed; choose a new base run_name")
    save_json(plan, target)
    return runs


def describe_experiments(runs):
    """Return the planned methods, views and actual training counts."""
    records = []
    for name, run in runs.items():
        rows = pd.read_csv(run.manifest_path, dtype=str, keep_default_na=False)
        n = int(rows.split.eq("train").sum()) if run.train_samples is None else run.train_samples
        records.append({"method": name, "view": run.view,
                        "train_samples": n if name.startswith(("B_", "D_")) else 0,
                        "updates_at_most": run.max_steps if name.startswith(("B_", "D_")) else 0})
    return pd.DataFrame(records)


def summarize_training(runs):
    """Summarize completed adapter runs and their selected checkpoints.

    Args:
    - runs: Mapping of B/D labels to the configurations used for training.
      Call train or load_training_history first to validate saved runs.

    Returns:
    - DataFrame with sample counts, training provenance, initial validation
      R@5, improvement in percentage points and an identity-selection flag.
      Runs without a completion record are omitted.
    """
    records = []
    for label, run in runs.items():
        summary_path = run.run_dir / "training_summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        history = pd.read_csv(run.run_dir / "history.csv")
        initial = float(history.loc[history.step.eq(0), "val_R@5"].iloc[0])
        records.append({
            "method": label,
            "train_samples": summary["training_spec"]["actual_train_samples"],
            **{key: value for key, value in summary.items() if key != "training_spec"},
            "initial_val_R@5": initial,
            "val_R@5_gain_pp": 100 * (summary["best_val_R@5"] - initial),
            "selected_identity": summary["best_step"] == 0,
        })
    return pd.DataFrame(records)


def retrieval_diagnostics(bundle):
    """Measure paired hits and concentration of already-computed top-1 results.

    Args:
    - bundle: Result of evaluate_experiments or combine_results for one split.

    Returns:
    - One row per method, including Random, with hit counts, distinct top-1
      study UIDs and the most frequently retrieved UID and its query share.
      Shares are fractions. Concentration is descriptive, not an accuracy
      score: a diverse random ranking can still have poor paired recall.
    """
    records = []
    first = next(iter(bundle["evaluations"].values()))
    entries = [("Random", first, first["methods"]["random"])]
    entries.extend((label, evaluation, evaluation["methods"][evaluation["selected_method"]])
                   for label, evaluation in bundle["evaluations"].items())
    for label, evaluation, result in entries:
        rows = evaluation["features"].rows
        counts = np.bincount(result["order"][:, 0], minlength=len(rows))
        most_frequent = int(counts.argmax())
        records.append({
            "method": label,
            "split": bundle["split"],
            "queries": len(rows),
            **{f"top{k}_hits": int(np.count_nonzero(result["ranks"] <= k))
               for k in (1, 5, 10)},
            "unique_top1_reports": int(np.count_nonzero(counts)),
            "most_frequent_top1_uid": rows.iloc[most_frequent].uid,
            "most_frequent_top1_count": int(counts[most_frequent]),
            "most_frequent_top1_share": float(counts[most_frequent] / len(rows)),
        })
    return pd.DataFrame(records)


def evaluate_experiments(cfg, runs, *, split="val", final_test=False):
    """Evaluate each named method against the same full split gallery.

    Args:
    - cfg: Base configuration for summary output.
    - runs: Named A/B/C/D configurations; partial families are allowed on val.
    - split: val for intermediate comparisons; test for the frozen final set.
    - final_test: Required for test and checked against the saved final protocol.

    Returns:
    - Bundle with table and evaluations. Each evaluation retains its own view
      and configuration for case displays and Grad-CAM.
    """
    if not runs:
        raise ValueError("No experiment configurations supplied")
    if split == "test":
        if not final_test:
            raise ValueError("Final-test switch must be explicitly enabled")
        freeze_final_protocol(cfg, runs, require_existing=True)
    evaluations, tables = {}, []
    common_uids, common_signature = None, None
    for label, run in runs.items():
        adapted = label.startswith(("B_", "D_"))
        result = evaluate(run, split, include_adapter=adapted, final_test=final_test)
        features = result["features"]
        uids, signature = features.rows.uid.tolist(), features.metadata["shared_signature"]
        if common_uids is None:
            common_uids, common_signature = uids, signature
            random_row = result["table"].loc[result["table"].method.eq("random")].copy()
            random_row["method"], random_row["view"], random_row["train_samples"] = "Random", "shared", 0
            tables.append(random_row)
        elif uids != common_uids or signature != common_signature:
            raise ValueError("Methods do not share the exact query/gallery and encoder protocol")
        selected = "adapter" if adapted else "frozen"
        table = result["table"].loc[result["table"].method.eq(selected)].copy()
        table["method"] = label
        table["train_samples"] = (training_spec(run, features.signature)["actual_train_samples"] if adapted else 0)
        result["selected_method"] = selected
        result["label"] = label
        evaluations[label] = result
        tables.append(table)
    table = pd.concat(tables, ignore_index=True)
    return {"table": table, "evaluations": evaluations, "split": split}


def combine_results(*bundles):
    """Combine compatible validation bundles, keeping one shared random reference."""
    if not bundles or len({bundle["split"] for bundle in bundles}) != 1:
        raise ValueError("Do not mix validation and test results")
    evaluations = {}
    for bundle in bundles:
        evaluations.update(bundle["evaluations"])
    signatures = {item["features"].metadata["shared_signature"] for item in evaluations.values()}
    uids = {tuple(item["features"].rows.uid) for item in evaluations.values()}
    if len(signatures) != 1 or len(uids) != 1:
        raise ValueError("Results use different data or feature protocols")
    table = pd.concat([bundle["table"] for bundle in bundles], ignore_index=True).drop_duplicates("method", keep="last")
    return {"table": table.reset_index(drop=True), "evaluations": evaluations, "split": bundles[0]["split"]}


def save_comparison(cfg, bundle, name):
    """Save a labeled score table and same-budget A/B/C/D differences."""
    directory = cfg.run_dir / bundle["split"]
    directory.mkdir(parents=True, exist_ok=True)
    bundle["table"].to_csv(directory / f"{name}.csv", index=False)
    deltas = comparison_deltas(bundle["table"])
    deltas.to_csv(directory / f"{name}_deltas.csv", index=False)
    return deltas


def comparison_deltas(table):
    """Return B-A, C-A, D-B and D-C differences at matching sample budgets."""
    indexed = table.set_index("method")
    pairs = [("C", "A")] if {"A", "C"}.issubset(indexed.index) else []
    for target, reference in (("B_tuned", "B_all"), ("D_tuned", "D_all")):
        if {target, reference}.issubset(indexed.index):
            pairs.append((target, reference))
    for name in indexed.index:
        if name.startswith("B_") and "A" in indexed.index:
            pairs.append((name, "A"))
        if name.startswith("D_"):
            if "C" in indexed.index:
                pairs.append((name, "C"))
            matching = "B_" + name[2:]
            if matching in indexed.index:
                pairs.append((name, matching))
    records = []
    for target, reference in pairs:
        record = {"comparison": f"{target} - {reference}"}
        for metric in ("R@1", "R@5", "R@10"):
            record[f"{metric}_percentage_points"] = 100 * (indexed.loc[target, metric] - indexed.loc[reference, metric])
        record["median_rank_change"] = indexed.loc[target, "median_rank"] - indexed.loc[reference, "median_rank"]
        records.append(record)
    return pd.DataFrame(records)


def freeze_final_protocol(cfg, runs, *, require_existing=False):
    """Record fixed configurations and checkpoint hashes before opening test.

    Args:
    - cfg: Base experiment configuration.
    - runs: Complete planned A/B/C/D mapping, including every sample budget.
    - require_existing: Used by evaluation to forbid implicit test unlocking.

    Returns:
    - The saved protocol. Subsequent mismatches raise instead of overwriting it.
    """
    expected = build_experiments(cfg)
    tuned = {"B_tuned", "D_tuned"}.intersection(runs)
    if tuned:
        from .search import load_search_winners
        expected.update(load_search_winners(cfg))
    if list(runs) != list(expected) or any(runs[key] != expected[key] for key in expected):
        raise ValueError("Freeze the complete current A/B/C/D plan")
    entries = {}
    for label, run in runs.items():
        features = load_features(run, "val")
        entry = {"view": run.view, "feature_signature": features.signature,
                 "gallery_seed": run.gallery_seed}
        if label.startswith(("B_", "D_")):
            summary = run.run_dir / "training_summary.json"
            if not summary.exists():
                raise FileNotFoundError(f"Complete training first: {label}")
            load_adapter(run, features.signature)
            entry.update(training_spec=training_spec(run, features.signature),
                         checkpoint_sha256=file_hash(run.run_dir / "best.pt"))
        entries[label] = entry
    record = {"manifest_sha256": file_hash(cfg.manifest_path),
              "feature_protocol_sha256": file_hash(cfg.feature_dir / "protocol.json"),
              "selection": "validation R@5 only; all predeclared sample budgets reported", "runs": entries}
    if tuned:
        record["parameter_search"] = {
            "search_name": cfg.search_name,
            "plan_sha256": file_hash(cfg.search_dir / "search_plan.json"),
            "selection_sha256": file_hash(cfg.search_dir / "best_parameters.json"),
        }
    target = cfg.run_dir / "final_protocol.json"
    if target.exists():
        if json.loads(target.read_text(encoding="utf-8")) != record:
            raise ValueError("Final protocol differs. Do not tune on test; retain the original final experiment.")
    elif require_existing:
        raise FileNotFoundError("Run the explicit final-protocol cell before evaluating test")
    else:
        save_json(record, target)
    return record


def clinical_bundle(bundle):
    """Adapt named results to the existing CheXbert text agreement interface."""
    first = next(iter(bundle["evaluations"].values()))
    methods = {"Random": first["methods"]["random"]}
    for label, evaluation in bundle["evaluations"].items():
        methods[label] = evaluation["methods"][evaluation["selected_method"]]
    return {"features": first["features"], "methods": methods, "split": bundle["split"]}


def fixed_case_indices(bundle, count=10, seed=42):
    """Choose reproducible cases without selecting by success or failure."""
    first = next(iter(bundle["evaluations"].values()))
    return np.random.default_rng(seed).choice(len(first["features"].rows),
                                            min(count, len(first["features"].rows)), replace=False).tolist()
