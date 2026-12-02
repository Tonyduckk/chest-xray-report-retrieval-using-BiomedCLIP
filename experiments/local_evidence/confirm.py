"""Evaluate a validation-selected model on the historical Final D TEST cohort."""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import torch

from atom_experiment import graph_component, pick_top
from data import ROOT, RUN, base_weight, eligible, file_hash, read, save_table, score, seal, shortlist
from retrieval.final_model import final_model_info

sys.path.insert(0, str(ROOT / "experiments/fusion_residual"))
from test_eval import GRAPH_FIELDS, baseline_records, label_rates, load_test_assets, measure_labels, pair_summary


def finding_score(model, views, gallery_labels):
    probabilities = model.predict_proba(views)
    positives = np.maximum(probabilities[:, :, 1] - model.class_prior[None, :, 1] - 0.02, 0)
    negatives = np.maximum(probabilities[:, :, 2] - model.class_prior[None, :, 2], 0)
    positives /= 0.25 + positives.sum(axis=1, keepdims=True)
    negatives /= 0.50 + negatives.sum(axis=1, keepdims=True)
    candidate_positive = (gallery_labels == 1).astype(np.float32)
    candidate_negative = (gallery_labels == 2).astype(np.float32)
    return (positives @ (candidate_positive - 1.25 * candidate_negative).T
            + 0.30 * negatives @ (candidate_negative - candidate_positive).T)


def full_gallery_recall(setting, base, graph, finding):
    order = shortlist(base, np.ones(base.shape, dtype=bool), len(base))
    k = setting["k"]
    candidate = order[:, :k]
    row = np.arange(len(base))[:, None]
    refined = (base[row, candidate] + setting["weight"] * graph[row, candidate]
               + setting["clinical_weight"] * finding[row, candidate])
    order[:, :k] = np.take_along_axis(candidate, np.argsort(-refined, axis=1, kind="stable"), axis=1)
    ranks = (order == row).argmax(axis=1) + 1
    return {**{f"uid_r{k}": float(np.mean(ranks <= k)) for k in (1, 5, 10)},
            "median_rank": float(np.median(ranks))}


def paired_ci(rows, base_events, new_events, base_graph, new_graph, bootstrap):
    groups, membership = np.unique(rows.group_id, return_inverse=True)
    weights = np.random.default_rng(bootstrap["seed"]).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=bootstrap["repeats"])
    counts = weights[:, membership]
    differences = {
        "clinical": label_rates(counts @ new_events)["clinical"] - label_rates(counts @ base_events)["clinical"],
        "RadGraph_ER_F1": counts @ (new_graph - base_graph) / counts.sum(axis=1),
    }
    return pd.DataFrame([
        dict(metric=name, lower=np.percentile(delta, 2.5), upper=np.percentile(delta, 97.5))
        for name, delta in differences.items()
    ])


def run():
    torch.set_num_threads(3)
    out = RUN / "test"
    out.mkdir(exist_ok=True)
    method = "graph_plus_clinical"
    atoms = RUN / "atoms"
    files = [atoms / name for name in (
        "selection.json", "val.csv", f"{method}.joblib", "clinical_probe.joblib")]
    files += [Path(__file__), Path(__file__).with_name("data.py"), final_model_info()["checkpoint"]]
    setting = read(atoms / "selection.json")["chosen"][method]
    seal(out / "protocol.json", {
        "cohort": "Historical Final D IU X-Ray TEST (507 studies)",
        "clinical_goal": 0.50,
        "radgraph_er_goal": 0.35,
        "methods": ["Final_D", method],
        "selection": "Fixed TRAIN-fold winner in the joint graph and clinical family. "
                     "Among the frozen candidate methods it had the best clinical/ER balance on VAL.",
        "gallery": "Top 1 with same-group and identical normalized reports excluded. "
                   "Full gallery used for UID recall only.",
        "setting": setting,
        "assets": {str(path.relative_to(ROOT)): file_hash(path) for path in files},
    })
    front, side, labels, graph_by_text, reward, protocol, _ = load_test_assets()
    rows = front.rows
    views = np.stack([front.images, side.images], axis=1)
    gallery_graphs = [graph_by_text[text] for text in rows.report]
    base = score(base_weight(device="cpu"), views, front.texts)
    allowed = eligible(rows, rows)
    order = shortlist(base, allowed, setting["k"])
    baseline, base_events, base_graphs, _, base_top = baseline_records(rows, labels)
    if not np.array_equal(order[:, 0], base_top["D"]):
        raise ValueError("Final D ranking did not reproduce the archived TEST predictions")
    graph_head = joblib.load(atoms / f"{method}.joblib")
    clinical_head = joblib.load(atoms / "clinical_probe.joblib")
    graph = graph_component(graph_head, views, gallery_graphs, setting["mode"])
    finding = finding_score(clinical_head, views, labels)
    top = pick_top(setting, order, base, graph, finding)
    if not allowed[np.arange(len(top)), top].all():
        raise ValueError("A retrieved report is excluded by the locked gallery filter")
    events = measure_labels(labels, top)
    calculated = np.asarray([reward(gallery_graphs[i], gallery_graphs[j], "all")
                             for j, i in enumerate(top)])
    if calculated.shape != (len(top), len(GRAPH_FIELDS)) or not np.isfinite(calculated).all():
        raise ValueError("Invalid TEST RadGraph results")
    rg = pd.DataFrame(calculated, columns=GRAPH_FIELDS)
    candidate = dict(method=method, **pair_summary(events, top, rows),
                     **rg.mean().to_dict(), **full_gallery_recall(setting, base, graph, finding))
    original = dict(method="Final_D", **baseline["D"], **base_graphs["D"][GRAPH_FIELDS].mean().to_dict())
    table = pd.DataFrame([original, candidate])
    ci = paired_ci(rows, base_events["D"], events, base_graphs["D"]["RadGraph_ER_F1"].to_numpy(),
                   rg["RadGraph_ER_F1"].to_numpy(), protocol["bootstrap"])
    pairs = pd.DataFrame(dict(query_uid=rows.uid, top1_uid=rows.uid.iloc[top].to_numpy(),
                              reference_report=rows.report, retrieved_report=rows.report.iloc[top].to_numpy()))
    save_table(table, out / "comparison.csv")
    save_table(ci, out / "paired_95ci.csv")
    save_table(pairs.join(rg), out / "graph_plus_clinical_pairs.csv")
    print(table.round(5).to_string(index=False), flush=True)
    print(ci.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
