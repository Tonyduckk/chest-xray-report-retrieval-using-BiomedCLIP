"""Combine separately learned clinical utility and expected RadGraph agreement."""
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  read, save_table, score, seal, shortlist, stats, train_folds)
from graph_atoms import fit_atoms
from pair_utility import CONFIGS, learn_partition, take


GRID = list(product(
    (0.0, 0.35, 0.70, 1.0),  # Fraction of expected ER supplied by the atom predictor.
    (0.40, 0.85, 1.35),  # Positive utility weight.
    (0.25, 0.55, 0.85, 1.25),  # Clinical utility contribution relative to graph.
    (0.0, 0.40),  # Cosine score contribution.
    (None, 0.50, 0.95),  # Optional cap on predicted clinical utility loss.
))
ATOM = dict(feature="concat", regularization=0.16, min_count=5)


def scale(x):
    return (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True).clip(1e-4)


def choices(parts, allowed, setting, fallback_seed=2026):
    atom_fraction, positive_weight, clinical_weight, cosine_weight, floor = setting
    graph_pair, graph_atom, positive_centered, negative_centered, positive_prior, negative_prior, cosine = parts
    clinical = scale(positive_weight * (positive_centered + 0.65 * positive_prior[None, :])
                     + 0.40 * (negative_centered + 0.65 * negative_prior[None, :]))
    graph = (1 - atom_fraction) * graph_pair + atom_fraction * graph_atom
    if floor is not None:
        best_clinical = np.max(np.where(allowed, clinical, -np.inf), axis=1, keepdims=True)
        allowed = allowed & (clinical >= best_clinical - floor)
    total = graph + clinical_weight * clinical + cosine_weight * cosine
    return shortlist(total, allowed, 1, seed=fallback_seed)[:, 0]


def parts_from_outputs(scores, priors, graph_score, cosine):
    graph, positive, negative = scores
    return (scale(graph + priors[0][None, :]), scale(graph_score), positive, negative,
            priors[1], priors[2], scale(cosine))


def model_parts(a, b, ga, gb, aa, ab, train_rows, cosine, fit_id, output=None):
    learned = learn_partition(a, b, aa, ab, eligible(train_rows, train_rows), selected={fit_id}, save=output)
    image_kernel, penalty, _ = CONFIGS[fit_id]
    scores, priors = learned[image_kernel, penalty]
    with threadpool_limits(limits=3):
        atom = fit_atoms(a["views"], ga, **ATOM)
        graph_score = atom.score(b["views"], gb)
    if output is not None:
        joblib.dump(atom, output / "graph_probe.joblib")
    return parts_from_outputs(scores, priors, graph_score, cosine)


def metric(top, rows, bank, reward):
    return stats(top, rows, bank["labels"], reward, bank["teacher"])


def run():
    out = RUN / "joint_utility"
    out.mkdir(exist_ok=True)
    utility_selection = RUN / "pair_utility/selection.json"
    direct_id = read(utility_selection)["chosen"]["direct_utility"]
    seal(out / "protocol.json", {
        "manifest": file_hash(CFG.manifest_path),
        "source": {k: file_hash(Path(__file__).with_name(k))
                   for k in ("joint_utility.py", "pair_utility.py", "graph_atoms.py", "data.py")},
        "pair_utility_selection": file_hash(utility_selection),
        "settings": [list(x) for x in GRID], "atom_probe": ATOM,
        "selection": "Within each scoring family select the best minimum standardized gain over "
                     "the TRAIN fold baseline. Penalize concentration increases or positive preservation losses.",
        "validation": "Fit without TRAIN studies sharing VAL study or report groups; score both locked families.",
    })
    train_rows, bank = core("train")
    train_graphs = graph_bank(train_rows, "train")
    reward = graph_rewards(train_graphs)
    records = []
    for fold, (tr, va) in enumerate(train_folds(train_rows), 1):
        a, b = take(bank, tr), take(bank, va)
        rows_a, rows_b = (train_rows.iloc[ix].reset_index(drop=True) for ix in (tr, va))
        ga, gb = ([train_graphs[j] for j in ids] for ids in (tr, va))
        baseline = score(base_weight(fold, device="cpu"), b["views"], b["text"])
        allowed = eligible(rows_b, rows_b)
        truth = reward[np.ix_(va, va)]
        parts = model_parts(a, b, ga, gb, reward[np.ix_(tr, tr)], reward[np.ix_(tr, va)], rows_a, baseline, direct_id)
        before = metric(shortlist(baseline, allowed, 1)[:, 0], rows_b, b, truth)[0]
        log = [dict(id=-1, **before)]
        for i, setting in enumerate(GRID):
            top = choices(parts, allowed, setting)
            log.append(dict(id=i, **metric(top, rows_b, b, truth)[0]))
        frame = pd.DataFrame(log)
        records.append(frame)
        save_table(frame, out / f"fold{fold}.csv")
        print(f"Joint utility TRAIN fold {fold}: {len(GRID)} configurations", flush=True)
    means = pd.concat(records).groupby("id").mean()
    before = means.loc[-1]
    means["joint_gain"] = (
        np.minimum((means.clinical - before.clinical) / 0.045,
                   (means.radgraph_er - before.radgraph_er) / 0.04)
        - np.maximum(means.concentration - before.concentration, 0) * 0.65
        - np.maximum(before.pos_keep - means.pos_keep, 0) * 1.5
    )
    ranked = means.drop(index=-1).sort_values(["joint_gain", "clinical", "radgraph_er"], ascending=False)
    winners = {
        name: next(int(i) for i in ranked.index if (GRID[i][-1] is not None) == use_floor)
        for name, use_floor in (("weighted_joint", False), ("clinically_constrained", True))
    }
    val_rows, val = core("val")
    val_graphs = graph_bank(val_rows, "val")
    kept = np.flatnonzero(~(train_rows.group_id.isin(val_rows.group_id)
                          | train_rows.report_group.isin(val_rows.report_group)))
    seal(out / "selection.json", dict(direct=direct_id, winners=winners, eligible_train_uid=train_rows.uid.iloc[kept].tolist(),
                                      protocol_sha256=file_hash(out / "protocol.json")))
    save_table(means.reset_index(), out / "inner_means.csv")
    a = take(bank, kept)
    ga = [train_graphs[i] for i in kept]
    rg = graph_rewards(ga + val_graphs)
    n = len(ga)
    base = score(base_weight(device="cpu"), val["views"], val["text"])
    parts = model_parts(a, val, ga, val_graphs, rg[:n, :n], rg[:n, n:], train_rows.iloc[kept], base, direct_id, output=out)
    allowed = eligible(val_rows, val_rows)
    summaries = []
    for name, i in winners.items():
        top = choices(parts, allowed, GRID[i])
        value, pairs, _, _ = metric(top, val_rows, val, rg[n:, n:])
        summaries.append(dict(method=name, id=i, **value))
        save_table(pairs, out / f"{name}_val_pairs.csv")
    table = pd.DataFrame(summaries)
    save_table(table, out / "val.csv")
    print(table.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
