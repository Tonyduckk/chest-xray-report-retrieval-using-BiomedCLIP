"""Calibrate ranking evidence against the training-image background for each report."""
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from atom_experiment import PROBES, fit_probe
from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  read, save_table, score, seal, shortlist, stats, train_folds)
from graph_atoms import fit_atoms


GRAPH_OPTIONS = tuple(product((0.30, 0.65, 1.0), (1.0, 2.5)))
RANK_OPTIONS = tuple(product((20, 65, 140), (0.0, 0.20, 0.50), (0.15, 0.42),
                             (0.0, 0.12), (0.015, 0.050, None)))


def expected_clinical(probabilities, candidate_labels, reference_counts):
    """Expected dataset clinical utility, on the two TRAIN polarity scales."""
    polarity = (candidate_labels == 1).astype(np.float32) - (candidate_labels == 2)
    evidence = 0.5 * (probabilities[:, :, 1] / reference_counts[0] -
                      probabilities[:, :, 2] / reference_counts[1])
    return evidence @ polarity.T


def relative_image_support(base, background):
    mean, spread = background.mean(axis=0), background.std(axis=0)
    scale = np.median(spread)
    return (base - mean) * (scale / np.maximum(spread, 0.5 * scale)).clip(0.5, 2.0)


def components(weight, train, query, train_graphs, candidate_graphs, graph_config):
    graph = fit_atoms(train["views"], train_graphs, **graph_config)
    finding = fit_probe(train["views"], train["labels"], method="logistic", regularization=1.0)
    base = score(weight, query["views"], query["text"])
    background_base = score(weight, train["views"], query["text"])
    counts = np.array([(train["labels"] == polarity).sum() for polarity in (1, 2)]) / len(train["labels"])
    clinical = expected_clinical(finding.predict_proba(query["views"]), query["labels"], counts)
    background_graph = graph.score(train["views"], candidate_graphs).mean(axis=0)
    graph_delta = graph.score(query["views"], candidate_graphs) - background_graph
    n = len(train_graphs)
    graph_prior = graph_rewards(train_graphs + candidate_graphs)[:n, n:].mean(axis=0)
    return (base, relative_image_support(base, background_base), clinical, graph_prior, graph_delta), {
        "graph": graph, "finding": finding, "clinical_reference_counts": counts,
    }


def evaluate(options, row_data, bank, target, values, keep_pairs=False):
    base, relative, clinical, graph_prior, graph_delta = values
    allowed = eligible(row_data, row_data)
    first = shortlist(base, allowed, 1)[:, 0]
    query = np.arange(len(first))
    fixed = clinical[query, first, None]
    reports, positive = bank["labels"], bank["labels"] == 1
    negative = reports == 2
    positive_count, negative_count = positive.sum(), negative.sum()

    def metrics(indices):
        selected_pos, selected_neg = reports[indices] == 1, reports[indices] == 2
        pk, pf = (positive & selected_pos).sum() / positive_count, (positive & selected_neg).sum() / positive_count
        nk, nf = (negative & selected_neg).sum() / negative_count, (negative & selected_pos).sum() / negative_count
        return dict(clinical=0.5 * (pk + nk - pf - nf), radgraph_er=float(target[query, indices].mean()),
                    pos_keep=pk, neg_keep=nk, pos_flip=pf, neg_flip=nf,
                    concentration=np.bincount(indices).max() / len(indices))

    ranking = {}
    rows = query[:, None]
    for setting_id, (graph_option, rank_option) in options:
        prior_weight, evidence_weight = graph_option
        k, relative_weight, graph_weight, clinical_weight, tolerance = rank_option
        if relative_weight not in ranking:
            image = (1 - relative_weight) * base + relative_weight * relative
            ranking[relative_weight] = (image, shortlist(image, allowed, max(s[0] for s in RANK_OPTIONS)))
        image, order = ranking[relative_weight]
        candidates = order[:, :k]
        clinical_values = clinical[rows, candidates]
        graph_values = prior_weight * graph_prior[candidates] + evidence_weight * graph_delta[rows, candidates]
        utility = image[rows, candidates] + graph_weight * graph_values + clinical_weight * clinical_values
        if tolerance is not None:
            utility = np.where(clinical_values >= fixed - tolerance, utility, -np.inf)
        index = utility.argmax(axis=1)
        top = np.where(np.isfinite(utility[query, index]), candidates[query, index], first)
        yield setting_id, metrics(top), top if keep_pairs else None


def exclude_overlaps(train_rows, query_rows):
    clean = ~(train_rows.group_id.isin(query_rows.group_id) | train_rows.report_group.isin(query_rows.report_group))
    return np.flatnonzero(clean.to_numpy())


def run():
    torch.set_num_threads(2)
    out = RUN.parent / "utility_calibration_20261201"
    out.mkdir(exist_ok=True)
    rows, bank = core("train")
    graphs = graph_bank(rows, "train")
    atom_selection = RUN / "atoms" / "selection.json"
    graph_config = PROBES[read(atom_selection)["chosen"]["graph_plus_clinical"]["probe"]]
    settings = list(enumerate(product(GRAPH_OPTIONS, RANK_OPTIONS)))
    seal(out / "protocol.json", dict(
        manifest=file_hash(CFG.manifest_path), source=file_hash(Path(__file__)), graph_config=graph_config,
        prior_atom_selection=file_hash(atom_selection),
        options=[[list(g), list(r)] for _, (g, r) in settings], clinical_goal=0.50, radgraph_er_goal=0.35,
        calibration="Report-normalized image cosine and TRAIN expected RadGraph ER alongside graph-probe "
                    "deviations from TRAIN-image predictions. Screen by expected clinical utility relative "
                    "to Final D when enabled. Remove held-out report/study overlap from probe and calibration fits.",
        selection="Select separately for clinically constrained and unrestricted reranking using the weaker "
                  "normalized improvement on TRAIN folds, penalizing increasing modal concentration."))
    logs = []
    for fold, (train, query) in enumerate(train_folds(rows), 1):
        path = out / f"fold{fold}.csv"
        if path.exists():
            logs.append(pd.read_csv(path))
            continue
        query_rows = rows.iloc[query].reset_index(drop=True)
        train = train[exclude_overlaps(rows.iloc[train], query_rows)]
        a, b = ({key: value[ix] for key, value in bank.items()} for ix in (train, query))
        ga, gb = ([graphs[i] for i in ix] for ix in (train, query))
        target = graph_rewards(gb)
        with threadpool_limits(limits=2):
            values, _ = components(base_weight(fold, device="cpu"), a, b, ga, gb, graph_config)
            original = shortlist(values[0], eligible(query_rows, query_rows), 1)[:, 0]
            baseline = stats(original, query_rows, b["labels"], target, b["teacher"])[0]
            log = [dict(id=-1, fold=fold, **baseline)]
            log.extend(dict(id=i, fold=fold, **v) for i, v, _ in evaluate(settings, query_rows, b, target, values))
        frame = pd.DataFrame(log)
        save_table(frame, path)
        logs.append(frame)
        print(f"Calibration TRAIN fold {fold}: {len(settings)} configurations", flush=True)
    means = pd.concat(logs).groupby("id").mean(numeric_only=True)
    baseline = means.loc[-1]
    means["selection"] = (np.minimum((means.clinical - baseline.clinical) / 0.045,
                                     (means.radgraph_er - baseline.radgraph_er) / 0.04)
                          - np.maximum(means.concentration - baseline.concentration, 0) * 2.0)
    ranked = means.drop(index=-1).sort_values(["selection", "concentration"], ascending=[False, True])
    winners = {name: next(int(i) for i in ranked.index if (settings[i][1][1][-1] is not None) == use_guard)
               for name, use_guard in (("unrestricted", False), ("clinical_guard", True))}
    seal(out / "selection.json", dict(winners=winners, protocol_sha256=file_hash(out / "protocol.json")))
    save_table(means.reset_index(), out / "inner_means.csv")
    query_rows, b = core("val")
    train = exclude_overlaps(rows, query_rows)
    a = {key: value[train] for key, value in bank.items()}
    ga, gb = [graphs[i] for i in train], graph_bank(query_rows, "val")
    target = graph_rewards(gb)
    with threadpool_limits(limits=2):
        values, heads = components(base_weight(device="cpu"), a, b, ga, gb, graph_config)
    joblib.dump(dict(**heads, background_views=a["views"], background_graphs=ga, settings=winners), out / "heads.joblib")
    original = shortlist(values[0], eligible(query_rows, query_rows), 1)[:, 0]
    baseline = stats(original, query_rows, b["labels"], target, b["teacher"])[0]
    summaries = [dict(method="Final_D", id=-1, **baseline)]
    for name, setting in winners.items():
        (i, _, top), = evaluate([settings[setting]], query_rows, b, target, values, keep_pairs=True)
        value, pairs, _, _ = stats(top, query_rows, b["labels"], target, b["teacher"])
        summaries.append(dict(method=name, id=i, **value))
        save_table(pairs, out / f"{name}_val_pairs.csv")
    results = pd.DataFrame(summaries)
    save_table(results, out / "val.csv")
    print(results.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
