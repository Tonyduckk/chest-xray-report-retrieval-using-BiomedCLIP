"""Compare frozen fusion/residual checkpoints on the original ABCD TEST protocol."""

import importlib.util
import json
import os
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.evaluate import rank_scores
from retrieval.features import load_features
from retrieval.final_model import FINAL_DIR, FINAL_PROTOCOL_SHA256, load_final_test_table
from retrieval.radgraph import REWARD_SHA256
from retrieval.report_scoring import evaluate_bertscore
from retrieval.utils import file_hash
from train import CANDIDATES, CFG, RUN, load_model


BASELINE_IDS = {"A": "Frozen_A", "B": "Prior_B", "C": "Frozen_C", "D": "Final"}
GRAPH_FIELDS = ["RadGraph_E_F1", "RadGraph_ER_F1", "RadGraph_complete_F1"]
BERT_FIELDS = ["BERTScore_P", "BERTScore_R", "BERTScore_F1"]
PAIR_FIELDS = ["query_uid", "top1_uid", "reference_report", "retrieved_report"]
EVENT_FIELDS = ["positives", "negatives", "positive_kept", "negative_kept",
                "positive_reversed", "negative_reversed"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified(path, digest):
    if file_hash(path) != digest:
        raise ValueError(f"Unexpected contents in locked artifact {path}")
    return path


def atomic_csv(frame, path):
    pending = path.with_suffix(".pending")
    frame.to_csv(pending, index=False)
    pending.replace(path)


def atomic_json(value, path):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def frozen_checkpoints():
    """Verify all selected checkpoints before opening any TEST data."""
    lock_path = RUN / "val_selection.json"
    lock = read_json(lock_path)
    search_lock = RUN / "selection.json"
    verified(search_lock, lock["selection_sha256"])
    verified(RUN / "val_all.csv", lock["val_table_sha256"])
    settings = read_json(search_lock)["settings"]
    if set(lock["checkpoint_sha256"]) != set(CANDIDATES):
        raise ValueError("The VAL lock does not cover every candidate")
    if lock["ratio_nominee"] not in set(CANDIDATES) - {"residual", "ratio_50"}:
        raise ValueError("Expected a nominated unequal-ratio model")
    if lock["residual_nominee"] != "residual":
        raise ValueError("The residual nominee is absent")
    checkpoints = {}
    for name in CANDIDATES:
        path = verified(RUN / "checkpoints" / f"{name}_seed42.pt", lock["checkpoint_sha256"][name])
        package = torch.load(path, map_location="cpu", weights_only=True)
        choice = settings[name]
        if (package["seed"] != 42 or package["method"] != name
                or package["spec"] != choice["spec"] or package["step"] != choice["step"]
                or package["selection_sha256"] != lock["selection_sha256"]):
            raise ValueError(f"Checkpoint metadata is inconsistent for {name}")
        checkpoints[name] = package
    return lock, checkpoints


def load_test_assets():
    protocol = read_json(verified(FINAL_DIR / "protocol.json", FINAL_PROTOCOL_SHA256))
    marker = read_json(FINAL_DIR / "complete.json")
    if marker["protocol_sha256"] != FINAL_PROTOCOL_SHA256 or marker["split"] != "test":
        raise ValueError("Historical ABCD TEST provenance failed")
    paths = ("feature_cache/manifest.csv", "feature_cache/features/protocol.json",
             "feature_cache/features/test.npz", "test_labels.npz",
             "radgraph_annotations.json", "bertscore_protocol.json")
    for name in paths:
        verified(FINAL_DIR / name, marker["outputs"][name])
    feature_cfg = replace(CFG, output_dir=FINAL_DIR / "feature_cache")
    frontal = load_features(replace(feature_cfg, view="frontal"), "test")
    lateral = load_features(replace(feature_cfg, view="lateral"), "test")
    rows = frontal.rows
    if (len(rows) != marker["query_count"] or len(rows) != 507 or not rows.equals(lateral.rows)
            or not np.array_equal(frontal.texts, lateral.texts)):
        raise ValueError("TEST views or their report gallery differ")
    with np.load(FINAL_DIR / "test_labels.npz", allow_pickle=False) as saved:
        if saved["uids"].tolist() != rows.uid.tolist() or saved["labels"].shape != (len(rows), 14):
            raise ValueError("TEST CheXbert labels are misaligned")
        labels = saved["labels"][:, :13]
    if not np.isin(labels, [0, 1, 2, 3]).all():
        raise ValueError("The locked TEST labels have unknown codes")
    graph_archive = read_json(FINAL_DIR / "radgraph_annotations.json")
    reports = rows.report.drop_duplicates().tolist()
    expected_hashes = [sha256(text.encode("utf-8")).hexdigest() for text in reports]
    if graph_archive["report_hashes"] != expected_hashes or len(graph_archive["annotations"]) != len(reports):
        raise ValueError("TEST RadGraph annotations are misaligned")
    graphs = dict(zip(reports, graph_archive["annotations"], strict=True))
    reward_source = verified(ROOT / "external/RadGraph_metrics/rewards.py", REWARD_SHA256)
    reward_spec = importlib.util.spec_from_file_location("frozen_rg_reward", reward_source)
    reward = importlib.util.module_from_spec(reward_spec)
    reward_spec.loader.exec_module(reward)
    return frontal, lateral, labels, graphs, reward.compute_reward, protocol, marker


def measure_labels(labels, top):
    wanted_pos, wanted_neg = labels == 1, labels == 2
    retrieved = labels[top]
    return np.column_stack([
        wanted_pos.sum(1), wanted_neg.sum(1),
        (wanted_pos & (retrieved == 1)).sum(1), (wanted_neg & (retrieved == 2)).sum(1),
        (wanted_pos & (retrieved == 2)).sum(1), (wanted_neg & (retrieved == 1)).sum(1),
    ])


def label_rates(events):
    positives, negatives, kept_pos, kept_neg, reversed_pos, reversed_neg = np.moveaxis(events, -1, 0)
    pos_keep, neg_keep = kept_pos / positives, kept_neg / negatives
    pos_flip, neg_flip = reversed_pos / positives, reversed_neg / negatives
    return {
        "clinical": 0.5 * (pos_keep + neg_keep - pos_flip - neg_flip),
        "pos_keep": pos_keep, "neg_keep": neg_keep, "pos_flip": pos_flip, "neg_flip": neg_flip,
    }


def pair_summary(events, top, rows):
    uid_counts = np.bincount(top)
    _, text_counts = np.unique(rows.report_group.to_numpy()[top], return_counts=True)
    return {
        **{k: float(v) for k, v in label_rates(events.sum(axis=0)).items()},
        "queries": len(rows), "concentration": float(uid_counts.max() / len(rows)),
        "unique": int(np.count_nonzero(uid_counts)),
        "text_concentration": float(text_counts.max() / len(rows)),
    }


def baseline_records(rows, labels):
    table = load_final_test_table("comparison.csv").set_index(["model", "gallery"])
    uid_lookup = pd.Index(rows.uid)
    summaries, events, graphs, berts, predictions = {}, {}, {}, {}, {}
    for name, archived in BASELINE_IDS.items():
        prefix = f"{archived}_different_reports"
        archived_pairs = load_final_test_table(f"{prefix}_pairs.csv", dtype={"query_uid": str, "top1_uid": str})
        archived_graph = load_final_test_table(f"{prefix}_radgraph.csv", dtype={"query_uid": str})
        archived_bert = load_final_test_table(f"{prefix}_report_scores.csv", dtype={"query_uid": str, "top1_uid": str})
        if any(x.query_uid.to_list() != rows.uid.to_list() for x in (archived_pairs, archived_graph, archived_bert)):
            raise ValueError(f"TEST baseline {name} has misaligned query IDs")
        if not archived_pairs[PAIR_FIELDS].equals(archived_bert[PAIR_FIELDS]):
            raise ValueError(f"TEST baseline {name} BERTScore pairs differ")
        top = uid_lookup.get_indexer(archived_pairs.top1_uid)
        if (np.any(top < 0)
                or not np.array_equal(rows.report.to_numpy()[top], archived_pairs.retrieved_report.to_numpy())
                or not np.array_equal(rows.report.to_numpy(), archived_pairs.reference_report.to_numpy())):
            raise ValueError(f"TEST baseline {name} pairs differ from the locked report gallery")
        label_events = measure_labels(labels, top)
        stats = pair_summary(label_events, top, rows)
        published = table.loc[(archived, "different_reports")]
        for new, old in (("clinical", "clinical_score"), ("pos_keep", "reference_positive_preservation"),
                         ("neg_keep", "reference_negative_preservation"), ("pos_flip", "positive_to_negative"),
                         ("neg_flip", "negative_to_positive"), ("concentration", "most_frequent_top1_share")):
            if not np.isclose(stats[new], published[old], atol=1e-10, rtol=0):
                raise ValueError(f"Historical {name} {new} score could not be reproduced")
        for metric in GRAPH_FIELDS + BERT_FIELDS:
            per_query = archived_graph if metric in GRAPH_FIELDS else archived_bert
            if not np.isclose(per_query[metric].mean(), published[metric], atol=1e-10, rtol=0):
                raise ValueError(f"Historical {name} {metric} differs from its per-query scores")
        full = table.loc[(archived, "full")]
        stats.update(uid_r1=full["R@1"], uid_r5=full["R@5"], uid_r10=full["R@10"],
                     median_rank=full["median_rank"], seed=42 if name in ("B", "D") else None,
                     role="historical_baseline")
        summaries[name] = stats
        events[name], graphs[name], berts[name], predictions[name] = label_events, archived_graph, archived_bert, top
    return summaries, events, graphs, berts, predictions


@torch.inference_mode()
def retrieve(package, frontal, lateral, allowed):
    model = load_model(package, device="cpu").eval()
    result = model(torch.from_numpy(frontal.images), torch.from_numpy(lateral.images)).numpy()
    if result.shape != frontal.images.shape or not np.allclose(np.linalg.norm(result, axis=1), 1, atol=1e-4):
        raise ValueError(f"{package['method']} did not emit aligned unit vectors")
    raw = result @ frontal.texts.T
    ranking = rank_scores(raw, CFG.gallery_seed)
    order = ranking["order"]
    # Retain the stable full-gallery order, then take the first allowed report.
    allowed_order = np.take_along_axis(allowed, order, axis=1)
    if not allowed_order.any(axis=1).all():
        raise ValueError("A TEST query has no eligible reports")
    top = order[np.arange(len(order)), allowed_order.argmax(axis=1)]
    return top, ranking["metrics"]


def paired_group_bootstrap(rows, events, graphs, berts, predictions, cfg):
    """Use the original paired group bootstrap and fixed TEST report gallery."""
    units, membership = np.unique(rows.group_id, return_inverse=True)
    rng = np.random.default_rng(cfg["seed"])
    weights = rng.multinomial(len(units), np.full(len(units), 1 / len(units)), size=cfg["repeats"])
    sampled_queries = weights[:, membership]
    totals = sampled_queries.sum(axis=1)
    sampled = {}
    for method, event_counts in events.items():
        grouped = np.zeros((len(units), len(EVENT_FIELDS)))
        np.add.at(grouped, membership, event_counts)
        draw = label_rates(weights @ grouped)
        for fields, frame in ((GRAPH_FIELDS, graphs[method]), (BERT_FIELDS, berts[method])):
            for metric in fields:
                draw[metric] = (sampled_queries @ frame[metric].to_numpy()) / totals
        _, top_code = np.unique(predictions[method], return_inverse=True)
        counts = np.zeros((len(units), top_code.max() + 1))
        np.add.at(counts, (membership, top_code), 1.0)
        draw["concentration"] = (weights @ counts).max(axis=1) / totals
        sampled[method] = draw
    return sampled, len(units)


def score_new_models(frontal, lateral, labels, graph_by_text, graph_reward, checkpoints):
    rows = frontal.rows
    group = rows.group_id.to_numpy()
    text = rows.report_group.to_numpy()
    allowed = (group[:, None] != group[None, :]) & (text[:, None] != text[None, :])
    summaries, events, graphs, pairs, predictions = {}, {}, {}, {}, {}
    for name, package in checkpoints.items():
        top, ranks = retrieve(package, frontal, lateral, allowed)
        label_events = measure_labels(labels, top)
        stats = pair_summary(label_events, top, rows)
        stats.update(uid_r1=ranks["R@1"], uid_r5=ranks["R@5"], uid_r10=ranks["R@10"],
                     median_rank=ranks["median_rank"], seed=package["seed"], role="new_variant")
        matches = rows.iloc[top]
        pairs[name] = pd.DataFrame({"query_uid": rows.uid, "top1_uid": matches.uid.to_numpy(),
                                    "reference_report": rows.report, "retrieved_report": matches.report.to_numpy()})
        values = np.asarray([graph_reward(graph_by_text[match], graph_by_text[ref], "all")
                             for match, ref in zip(matches.report, rows.report, strict=True)])
        if values.shape != (len(rows), len(GRAPH_FIELDS)) or not np.isfinite(values).all():
            raise ValueError(f"{name} yielded invalid RadGraph scores")
        graphs[name] = pd.DataFrame(values, columns=GRAPH_FIELDS)
        summaries[name], events[name], predictions[name] = stats, label_events, top
        print(f"TEST retrieval and RadGraph scored for {name}.", flush=True)
    return summaries, events, graphs, pairs, predictions


def bertscore_for_pairs(pairs, marker):
    # Reuse scores for identical text pairs without writing to either reference cache.
    prior_protocol = read_json(verified(FINAL_DIR / "bertscore_protocol.json",
                                       marker["outputs"]["bertscore_protocol.json"]))
    cache_root = CFG.output_dir / "evalcache" / "f1130"
    for cache_name in ("9d7ec27ccbd1", "f30"):
        previous_root = CFG.output_dir / "evalcache" / cache_name / "report_metrics"
        for protocol_path in previous_root.glob("*/protocol.json"):
            if read_json(protocol_path) != prior_protocol:
                continue
            dest = cache_root / "report_metrics" / protocol_path.parent.name
            dest.mkdir(parents=True, exist_ok=True)
            protocol_copy = dest / "protocol.json"
            if not protocol_copy.exists():
                atomic_json(prior_protocol, protocol_copy)
            previous_scores, local_scores = protocol_path.with_name("pairs.json"), dest / "pairs.json"
            if previous_scores.exists():
                local = read_json(local_scores) if local_scores.exists() else {}
                seeded = read_json(previous_scores)
                if set(seeded) - set(local):
                    atomic_json(seeded | local, local_scores)
    output = RUN / "test_bert"
    eval_cfg = replace(CFG, output_dir=cache_root, bertscore_batch_size=12)
    evaluate_bertscore(eval_cfg, {"split": "test", "report_queries": pairs}, output_dir=output)
    if read_json(output / "bertscore_protocol.json") != prior_protocol:
        raise ValueError("New TEST BERTScore differs from the locked evaluators")
    records = {}
    for name, expected in pairs.items():
        file = output / f"{name}_report_scores.csv"
        scored = pd.read_csv(file, dtype={"query_uid": str, "top1_uid": str}, keep_default_na=False)
        if not scored[PAIR_FIELDS].equals(expected[PAIR_FIELDS]) or not np.isfinite(scored[BERT_FIELDS]).all().all():
            raise ValueError(f"{name} produced misaligned TEST BERTScore outputs")
        records[name] = scored
    return records


def main():
    torch.set_num_threads(4)
    lock, checkpoints = frozen_checkpoints()
    frontal, lateral, labels, graph_by_text, graph_reward, original_protocol, marker = load_test_assets()
    rows = frontal.rows
    summary, events, graphs, berts, predictions = baseline_records(rows, labels)
    results = score_new_models(frontal, lateral, labels, graph_by_text, graph_reward, checkpoints)
    new_summary, new_events, new_graphs, new_pairs, new_predictions = results
    summary.update(new_summary)
    events.update(new_events)
    graphs.update(new_graphs)
    predictions.update(new_predictions)
    berts.update(bertscore_for_pairs(new_pairs, marker))
    record_dir = RUN / "test_per_query"
    record_dir.mkdir(parents=True, exist_ok=True)
    for method in summary:
        summary[method].update(graphs[method][GRAPH_FIELDS].mean().to_dict())
        summary[method].update(berts[method][BERT_FIELDS].mean().to_dict())
        if method in new_pairs:
            frame = new_pairs[method].join(pd.DataFrame(events[method], columns=EVENT_FIELDS))
            frame = frame.join(graphs[method][GRAPH_FIELDS]).join(berts[method][BERT_FIELDS])
            atomic_csv(frame, record_dir / f"{method}.csv")
    table = pd.DataFrame.from_dict(summary, orient="index").rename_axis("method").reset_index()
    sampled, group_count = paired_group_bootstrap(
        rows, events, graphs, berts, predictions, original_protocol["bootstrap"])
    nominees = {lock["ratio_nominee"], lock["residual_nominee"]}
    comparisons = []
    for method in CANDIDATES:
        for baseline in ("D", "ratio_50"):
            if method == baseline:
                continue
            for metric in sampled[method]:
                draws = sampled[method][metric] - sampled[baseline][metric]
                lo, hi = np.quantile(draws, [0.025, 0.975])
                compare = {
                    "method": method, "baseline": baseline, "metric": metric,
                    "delta": float(summary[method][metric] - summary[baseline][metric]),
                    "ci_low": float(lo), "ci_high": float(hi), "groups": group_count,
                    "role": "val_nominated" if method in nominees else "descriptive",
                }
                if method in nominees and baseline == "D" and metric == "clinical":
                    lo_adjusted, hi_adjusted = np.quantile(draws, [0.0125, 0.9875])
                    compare.update(ci975_low=float(lo_adjusted), ci975_high=float(hi_adjusted))
                comparisons.append(compare)
    atomic_csv(table, RUN / "test_all.csv")
    atomic_json({
        "evaluation": "Retrospective fixed-checkpoint comparison on the original ABCD TEST cohort",
        "test_used_for_selection": False, "test_query_count": len(rows),
        "val_selection_sha256": file_hash(RUN / "val_selection.json"),
        "historical_test_protocol_sha256": FINAL_PROTOCOL_SHA256,
        "two_nominated_clinical_comparisons": "97.5% paired percentile CIs versus locked D",
        "bootstrap": original_protocol["bootstrap"], "comparisons": comparisons,
    }, RUN / "test_paired.json")
    print(table[["method", "clinical", "pos_keep", "RadGraph_ER_F1", "BERTScore_F1",
                 "uid_r5", "concentration"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
