"""Retrieve by expected agreement with reports from similar training radiographs."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  save_table, score, seal, shortlist, stats, train_folds, write)

GEOMETRIES = ("paired_cosine", "whitened")
NEIGHBORS = tuple(product((12, 40, 120), (0.022, 0.055)))
RANKING = tuple(product((0.08, 0.24), (0.0, 0.35, 0.70), (0.0, 1.0)))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def visual_matches(train, query, geometry):
    a = train.reshape(len(train), -1)
    b = query.reshape(len(query), -1)
    if geometry == "whitened":
        # Center and shrink the covariance on TRAIN before comparing two views jointly.
        mean = a.mean(axis=0)
        a, b = a - mean, b - mean
        eig, basis = np.linalg.eigh(a.T @ a / len(a))
        scale = np.maximum(eig, 0) + eig[-1] * 0.055
        transform = (basis * scale**(-0.25)) @ basis.T
        a, b = a @ transform, b @ transform
    return unit(b) @ unit(a).T


def clinical_reward(reference, candidates):
    ref_pos = (reference == 1).astype(np.float32)
    ref_neg = (reference == 2).astype(np.float32)
    cand_pos = (candidates == 1).astype(np.float32)
    cand_neg = (candidates == 2).astype(np.float32)
    return (0.5 * (ref_pos @ (cand_pos - cand_neg).T / ref_pos.sum(axis=1).mean()
                   + ref_neg @ (cand_neg - cand_pos).T / ref_neg.sum(axis=1).mean()))


def votes(similarity, graph, clinical):
    """Expected report-to-report reward under the visual TRAIN-neighbor distribution."""
    count = max(k for k, _ in NEIGHBORS)
    neighbors = np.argsort(-similarity, axis=1, kind="stable")[:, :count]
    rows = np.arange(len(similarity))[:, None]
    output = {}
    for k, temperature in NEIGHBORS:
        subset = neighbors[:, :k]
        chosen = np.take_along_axis(similarity, subset, axis=1)
        mass = np.exp((chosen - chosen[:, :1]) / temperature)
        mass /= mass.sum(axis=1, keepdims=True)
        probability = np.zeros_like(similarity)
        probability[rows, subset] = mass
        output[k, temperature] = probability @ graph, probability @ clinical
    return output


def select_reports(weights, rewards, graph_prior, baseline, allowed):
    clinical_weight, centering, use_w = weights
    graph, clinical = rewards
    value = graph + clinical_weight * clinical - centering * graph_prior[None, :] + use_w * baseline
    return shortlist(value, allowed, 1)[:, 0]


def evaluate(train_rows, query_rows, train, query, train_graphs, gallery_graphs, baseline, reference, fixed=None):
    if any(set(train_rows[key]) & set(query_rows[key]) for key in ("group_id", "report_group")):
        raise ValueError("TRAIN visual neighbor pool overlaps held-out studies or reports")
    n = len(train_rows)
    graph_matrix = graph_rewards(train_graphs + gallery_graphs)[:n, n:]
    clinical = clinical_reward(train["labels"], query["labels"])
    graph_prior = graph_matrix.mean(axis=0)
    allowed = eligible(query_rows, query_rows)
    if fixed is None:
        choices = list(product(GEOMETRIES, NEIGHBORS, RANKING))
    else:
        choices = [fixed]
    with threadpool_limits(limits=3):
        vote_bank = {
            geometry: votes(visual_matches(train["views"], query["views"], geometry), graph_matrix, clinical)
            for geometry in set(geometry for geometry, _, _ in choices)
        }
    result, pairs = [], None
    for geometry, neighbor, weights in choices:
        positions = select_reports(weights, vote_bank[geometry][neighbor], graph_prior, baseline, allowed)
        metrics, pairs, _, _ = stats(positions, query_rows, query["labels"], reference, query["teacher"])
        result.append(metrics)
    return result, pairs


def run():
    torch.set_num_threads(3)
    out = RUN / "neighbor_reports_clean"
    out.mkdir(exist_ok=True)
    configs = list(product(GEOMETRIES, NEIGHBORS, RANKING))
    seal(out / "protocol.json", {
        "manifest": file_hash(CFG.manifest_path),
        "source": file_hash(Path(__file__)),
        "settings": [[geometry, list(neighbors), list(weights)] for geometry, neighbors, weights in configs],
        "selection": "Maximize the weaker normalized primary gain relative to the fold-specific Final D, "
                     "with a penalty proportional to increases in the frequency of the modal report.",
        "neighbor_pool": "Use TRAIN images and reports only. Remove all matching study and normalized-report "
                         "groups in the fixed held-out cohort before visual lookup.",
    })
    rows, bank = core("train")
    graphs = graph_bank(rows, "train")
    reference = graph_rewards(graphs)
    logs = []
    for fold, (a, b) in enumerate(train_folds(rows), 1):
        train, query = ({k: v[i] for k, v in bank.items()} for i in (a, b))
        tr, qr = rows.iloc[a].reset_index(drop=True), rows.iloc[b].reset_index(drop=True)
        graph_tr, graph_qr = ([graphs[i] for i in ix] for ix in (a, b))
        base = score(base_weight(fold, device="cpu"), query["views"], query["text"])
        target = reference[np.ix_(b, b)]
        original = shortlist(base, eligible(qr, qr), 1)[:, 0]
        initial, _, _, _ = stats(original, qr, query["labels"], target, query["teacher"])
        result, _ = evaluate(tr, qr, train, query, graph_tr, graph_qr, base, target)
        table = pd.DataFrame([dict(id=-1, **initial)] + [dict(id=i, **v) for i, v in enumerate(result)])
        logs.append(table)
        save_table(table, out / f"fold{fold}.csv")
        print(f"Neighbor report TRAIN fold {fold}: {len(result)} combinations", flush=True)
    means = pd.concat(logs).groupby("id").mean()
    baseline = means.loc[-1]
    means["selection"] = (
        np.minimum((means.clinical - baseline.clinical) / 0.045,
                   (means.radgraph_er - baseline.radgraph_er) / 0.04)
        - np.maximum(means.concentration - baseline.concentration, 0) * 0.5
    )
    ranking = means.drop(index=-1).sort_values(["selection", "clinical", "concentration"],
                                              ascending=[False, False, True])
    winners = {
        name: next(int(i) for i in ranking.index if configs[i][2][-1] == weight)
        for name, weight in (("neighbors_only", 0.0), ("neighbors_with_D", 1.0))
    }
    seal(out / "selection.json", {"winners": winners, "protocol_sha256": file_hash(out / "protocol.json")})
    save_table(means.reset_index(), out / "inner_means.csv")
    val_rows, val = core("val")
    val_graphs = graph_bank(val_rows, "val")
    target = graph_rewards(val_graphs)
    base = score(base_weight(device="cpu"), val["views"], val["text"])
    keep = ~(rows.group_id.isin(val_rows.group_id) | rows.report_group.isin(val_rows.report_group))
    retained = np.flatnonzero(keep)
    clean = {k: value[retained] for k, value in bank.items()}
    clean_rows = rows.iloc[retained].reset_index(drop=True)
    clean_graphs = [graphs[i] for i in retained]
    write(out / "val_audit.json", dict(train=len(rows), kept=len(retained), excluded=int((~keep).sum())))
    summaries = []
    for name, i in winners.items():
        result, pairs = evaluate(clean_rows, val_rows, clean, val, clean_graphs, val_graphs, base, target, configs[i])
        summaries.append(dict(method=name, id=i, **result[0]))
        save_table(pairs, out / f"{name}_val_pairs.csv")
    results = pd.DataFrame(summaries)
    save_table(results, out / "val.csv")
    print(results.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
