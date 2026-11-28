"""One fixed VAL evaluation: report relevance proxies, semantics and clinical content.

No training, image encoding, TEST access or checkpoint selection occurs here.
Completed bundles are verified and reused; incomplete bundles are never overwritten.
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .default_model import DEFAULT_MANIFEST, default_model_info, load_default_model
from .evaluate import rank_scores
from .features import load_features
from .utils import file_hash, save_json


CONDITIONS = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
              "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax",
              "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices", "No Finding"]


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


def _paths(cfg):
    metadata = default_model_info()
    if (cfg.run_dir.resolve() != Config().run_dir.resolve()
            or cfg.view != "dual" or cfg.fusion_alpha != 0.5):
        raise ValueError("This evaluation is fixed to selected V3 D_semantic, equal dual views")
    project = DEFAULT_MANIFEST.parents[2]
    sources = {name: project / binding["path"] for name, binding in metadata["bindings"].items()}
    sources.update(current_model=DEFAULT_MANIFEST,
                   labels=cfg.run_dir / "val/chexbert_pairs.csv",
                   clinical_protocol=cfg.run_dir / "val/clinical_protocol.json",
                   evaluation_code=Path(__file__),
                   bertscore_code=Path(__file__).with_name("report_scoring.py"),
                   radgraph_code=Path(__file__).with_name("radgraph.py"),
                   radgraph_reward=project / "external/RadGraph_metrics/rewards.py",
                   radgraph_annotations=cfg.output_dir / "report_features/radgraph_xl_v4/val.annotations.json",
                   radgraph_complete=cfg.output_dir / "report_features/radgraph_xl_v4/val.complete.json")
    if sources["manifest"].resolve() != cfg.manifest_path.resolve():
        raise ValueError("Configuration does not use the selected model's manifest")
    return metadata, sources


def _hashes(sources):
    return {name: {"path": str(path.resolve()), "sha256": file_hash(path)}
            for name, path in sources.items()}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _settings(cfg):
    return {name: getattr(cfg, name) for name in ("gallery_seed", "bertscore_model_repo",
        "bertscore_model_revision", "bertscore_num_layers")}


def load_report_evaluation(cfg=None, *, output_dir=None):
    """Read and verify a complete bundle without computing any new scores.

    Missing/empty output returns None; a nonempty incomplete directory is an error.
    Source identities, completion metadata and every saved output are verified.
    """
    cfg = cfg or Config()
    directory = Path(output_dir) if output_dir is not None else cfg.run_dir / "evaluation_v2"
    if not directory.exists() or not any(directory.iterdir()):
        return None
    completion = directory / "complete.json"
    if not completion.is_file():
        raise FileExistsError(f"Incomplete evaluation exists; refusing to overwrite: {directory}")
    record = json.loads(completion.read_text(encoding="utf-8"))
    checksum = record.pop("completion_sha256", None)
    if checksum != _digest(record):
        raise ValueError("Evaluation completion metadata has changed")
    _, sources = _paths(cfg)
    if record["sources"] != _hashes(sources):
        raise ValueError("Evaluation sources differ from the completed bundle")
    if record["evaluation_settings"] != _settings(cfg):
        raise ValueError("Requested evaluation settings differ from the completed bundle")
    for relative, expected in record["outputs"].items():
        target = (directory / relative).resolve()
        if not target.is_relative_to(directory.resolve()) or file_hash(target) != expected:
            raise ValueError(f"Saved evaluation output changed: {relative}")
    return pd.read_csv(directory / "comparison.csv")


def _load_labels(path, rows):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if (frame.query_uid.tolist() != rows.uid.tolist()
            or frame.reference_report.tolist() != rows.report.tolist()):
        raise ValueError("Saved CheXbert reference UIDs/text do not match ordered VAL gallery")
    by_uid = dict(zip(rows.uid, rows.report))
    if rows.uid.duplicated().any() or any(by_uid.get(uid) != text for uid, text in
            zip(frame.top1_uid, frame.retrieved_report)):
        raise ValueError("Saved CheXbert Top-1 UID/report binding is inconsistent")
    labels = frame[[f"reference_{name}" for name in CONDITIONS]].to_numpy(dtype=int)
    for text, group in pd.DataFrame(labels).groupby(rows.report, sort=False):
        if len(group.drop_duplicates()) != 1:
            raise ValueError("Identical report text has conflicting saved CheXbert labels")
    return labels


def _export(directory, name, rows, labels, ranking):
    summary, per_query = score_ranked_labels(labels, ranking["order"])
    first = ranking["order"][:, 0]
    frame = pd.DataFrame({"query_uid": rows.uid, "top1_uid": rows.uid.to_numpy()[first],
                          "reference_report": rows.report,
                          "retrieved_report": rows.report.to_numpy()[first]})
    per_query.insert(0, "query_uid", rows.uid)
    per_query["top1_uid"] = frame.top1_uid
    per_query["paired_rank"] = ranking["ranks"]
    per_query.to_csv(directory / f"{name}_perquery.csv", index=False)
    frame.to_csv(directory / f"{name}_top1_pairs.csv", index=False)
    q = np.repeat(np.arange(len(rows)), 10)
    candidate = ranking["order"][:, :10].reshape(-1)
    positives = labels[:, :13] == 1
    finding_names = [json.dumps([CONDITIONS[i] for i in np.flatnonzero(value)]) for value in positives]
    pd.DataFrame({"query_uid": rows.uid.to_numpy()[q], "rank": np.tile(np.arange(1, 11), len(rows)),
        "candidate_uid": rows.uid.to_numpy()[candidate], "reference_report": rows.report.to_numpy()[q],
        "retrieved_report": rows.report.to_numpy()[candidate],
        "score": ranking["scores"][q, candidate], "paired_uid_match": q == candidate,
        "eligible_positive_query": positives.any(axis=1)[q],
        "shared_positive_relevance": (positives[q] & positives[candidate]).any(axis=1),
        "query_positive_findings": np.asarray(finding_names)[q],
        "candidate_positive_findings": np.asarray(finding_names)[candidate]}).to_csv(
            directory / f"{name}_topk.csv", index=False)
    return summary, frame


def run_report_evaluation(cfg=None, *, output_dir=None, run_bertscore=True, run_radgraph=True):
    """Evaluate the fixed selected model and three baselines once on cached VAL507.

    Finding P@K is an automatic shared-positive-label proxy, NOT physician
    relevance and NOT directly comparable to single-disease 5x200 benchmarks.
    References/labels score retrieved outputs only; they never affect ranking.
    BERTScore and RadGraph are independent post-hoc text evaluators.
    """
    cfg = cfg or Config()
    directory = Path(output_dir) if output_dir is not None else cfg.run_dir / "evaluation_v2"
    loaded = load_report_evaluation(cfg, output_dir=directory)
    if loaded is not None:
        complete = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
        if complete["requested_metrics"] != {"bertscore": run_bertscore, "radgraph": run_radgraph}:
            raise ValueError("Completed bundle used different requested metrics; no automatic rerun")
        return loaded
    metadata, sources = _paths(cfg)
    before = _hashes(sources)
    features = load_features(cfg, "val")
    rows = features.rows
    if len(rows) != 507:
        raise ValueError("Expected the selected model's original 507-query VAL gallery")
    labels = _load_labels(sources["labels"], rows)
    protocol = {"format": "report_evaluation_v2", "split": "val", "queries": len(rows),
        "gallery_size": len(rows), "gallery_seed": cfg.gallery_seed, "ks": [1, 5, 10],
        "feature_signature": features.signature, "checkpoint_step": metadata["best_step"],
        "relevance": "Automatic finding-label overlap P@K: at least one shared code-1 finding among 13 heads; No Finding excluded",
        "finding_precision_queries": "Queries with at least one explicit positive finding only",
        "normal_relevance": "Both reports: No Finding=1 AND zero positives among 13 finding heads",
        "label_codes": {"0": "blank", "1": "positive", "2": "negative", "3": "uncertain"},
        "finding_conditions": CONDITIONS[:13], "unknown": "blank/uncertain are never negatives",
        "clinical_denominators": "Positive events for preservation/positive transitions; negative events for negative-to-positive",
        "interpretation": "Automatic report-label proxies, not physician relevance or diagnostic accuracy",
        "limitations": "Shared one finding is permissive; ignores additional mismatches, side, severity and time",
        "evaluation_only": True, "training_steps": 0, "test_accessed": False,
        "validation_was_used_for_historical_model_selection": True, "sources": before}
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "val"
    output.mkdir()
    save_json(protocol, directory / "metric_protocol.json")
    model_rows, selected_scores = load_default_model().score_cached_queries(split="val")
    if not model_rows.equals(rows):
        raise ValueError("Selected model query/gallery order differs from baseline order")
    frontal = load_features(replace(cfg, view="frontal"), "val")
    if not frontal.rows.equals(rows) or not np.array_equal(frontal.texts, features.texts):
        raise ValueError("Frontal and dual-view baselines do not share the same report gallery")
    scores = {"D_semantic": selected_scores, "Frozen_dual": features.images @ features.texts.T,
              "Frozen_frontal": frontal.images @ frontal.texts.T,
              "Random": np.random.default_rng(cfg.gallery_seed).random((len(rows), len(rows)))}
    records, frames = [], {}
    for name, values in scores.items():
        ranking = rank_scores(values, cfg.gallery_seed)
        summary, frames[name] = _export(output, name, rows, labels, ranking)
        records.append({"method": name, "split": "val", "queries": len(rows), "gallery_size": len(rows),
                        **ranking["metrics"], **summary})
    table = pd.DataFrame(records)
    if run_bertscore:
        from .report_scoring import evaluate_bertscore
        semantic = evaluate_bertscore(cfg, {"split": "val", "report_queries": frames}, output_dir=output)
        if set(semantic.method) != set(frames):
            raise ValueError("BERTScore evaluator returned inconsistent method names")
        table = table.merge(semantic, on="method", validate="one_to_one")
    if run_radgraph:
        from .radgraph import score_radgraph
        graph = score_radgraph(cfg, frames)
        if set(graph.method) != set(frames):
            raise ValueError("RadGraph evaluator returned inconsistent method names")
        save_json(graph.attrs["protocol"], directory / "radgraph_protocol.json")
        for name, values in graph.attrs["per_query"].items():
            values.to_csv(output / f"{name}_radgraph.csv", index=False)
            pairs_path = output / f"{name}_report_scores.csv"
            pairs = (pd.read_csv(pairs_path, dtype={"query_uid": str, "top1_uid": str}, keep_default_na=False)
                     if pairs_path.is_file() else frames[name])
            pairs.merge(values, on="query_uid", validate="one_to_one").to_csv(pairs_path, index=False)
        table = table.merge(graph, on="method", validate="one_to_one")
    if _hashes(sources) != before:
        raise RuntimeError("Selected model or original evidence changed during evaluation")
    table.to_csv(directory / "comparison.csv", index=False)
    record = {"format": "report_evaluation_v2", "sources": before,
              "evaluation_settings": _settings(cfg),
              "requested_metrics": {"bertscore": run_bertscore, "radgraph": run_radgraph},
              "outputs": {str(path.relative_to(directory)): file_hash(path)
                          for path in directory.rglob("*") if path.is_file()}}
    record["completion_sha256"] = _digest(record)
    pending = directory / "complete.pending.json"
    save_json(record, pending)
    pending.replace(directory / "complete.json")
    return table
