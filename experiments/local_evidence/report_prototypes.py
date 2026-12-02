"""Compare paired images against report-specific support and contradiction prototypes."""
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import torch

from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  save_table, score, seal, shortlist, stats, train_folds)
from neighbor_reports import unit
from utility_calibration import exclude_overlaps


GEOMETRIES = ("separate_views", "shared_variation")
PROTOTYPES = tuple(product((12, 28), (28, 70), (0.20, 0.44)))
RANK = tuple(product((0.0, 0.45, 0.95), (0.0, 0.50, 1.0), (0.025, 0.065)))
SETTINGS = tuple(product(GEOMETRIES, PROTOTYPES, RANK))


def train_geometry(train, query):
    pca = [PCA(n_components=96, svd_solver="randomized", random_state=42).fit(train[:, v]) for v in range(2)]
    fit, held = [np.stack([m.transform(images[:, i]) for i, m in enumerate(pca)], axis=1)
                 for images in (train, query)]
    original = (unit(fit), unit(held))
    # With ridge regularization, align the shared variation of the two views on TRAIN studies.
    variance = (fit ** 2).mean(axis=0)
    diagonal = 1 / np.sqrt(variance + 0.25 * variance.mean(axis=1, keepdims=True))
    a, b = (fit * diagonal[None]).transpose(1, 0, 2)
    left, corr, right = np.linalg.svd(a.T @ b / len(a), full_matrices=False)
    size = 64
    reduction = np.stack([left[:, :size], right.T[:, :size]]) * np.sqrt(corr[:size])
    reduction *= diagonal[:, :, None]
    canonical = tuple(unit(np.einsum("nvf,vfd->nvd", array, reduction)) for array in (fit, held))
    return dict(zip(GEOMETRIES, (original, canonical), strict=True)), dict(pca=pca, reduction=reduction)


def report_relations(reference, candidates):
    rp, rn, cp, cn = ((matrix == code).astype(np.float32) for matrix, code in
                      ((reference, 1), (reference, 2), (candidates, 1), (candidates, 2)))
    positive = rp @ cp.T
    negated = rp @ cn.T
    opposite = rn @ cp.T
    missed = rp.sum(axis=1, keepdims=True) - positive - negated
    pp = (positive - 1.20 * negated - 0.25 * missed) / np.maximum(rp.sum(axis=1, keepdims=True), 1)
    nn = (rn @ cn.T - 1.10 * opposite) / np.maximum(rn.sum(axis=1, keepdims=True), 1)
    return (pp + 0.28 * nn), negated + opposite


def top_mass(values, allowed, k, temperature=0.07):
    q = np.arange(values.shape[1])[None, :]
    valid_values = np.where(allowed, values, -np.inf)
    top = np.argsort(-valid_values, axis=0, kind="stable")[:k]
    sel = valid_values[top, q]
    seen = np.isfinite(sel)
    max_value = np.where(np.any(seen, axis=0), sel[0], 0)
    mass = np.exp((sel - max_value) / temperature)
    total = mass.sum(axis=0, keepdims=True)
    weight = np.zeros_like(values)
    weight[top, q] = np.divide(mass, total, out=np.zeros_like(mass), where=total > 0)
    return weight


def build_prototypes(weights, groups, n_groups, training):
    mass = np.zeros((weights.shape[1], n_groups), dtype=np.float32)
    centroids = np.empty((2, weights.shape[1], n_groups, training.shape[-1]), dtype=np.float32)
    for group in range(n_groups):
        group_rows = groups == group
        active = weights[group_rows]
        mass[:, group] = active.sum(axis=0)
        for view in range(2):
            centroids[view, :, group, :] = unit(active.T @ training[group_rows, view])
    return centroids, mass


def scores(prototypes, mass, images, agreement_weight=0.25):
    candidates, n_groups = mass.shape
    a, b = [(images[:, v] @ prototypes[v].reshape(candidates * n_groups, -1).T)
            .reshape(len(images), candidates, n_groups) for v in range(2)]
    # Favor modes supported by both projections of the same TRAIN cohort.
    return (a + b) * 0.5 - agreement_weight * np.abs(a - b)


def marginal(s, mass, temperature):
    logw = np.log(mass.clip(1e-25, 1.0))
    return temperature * logsumexp(s / temperature + logw[None], axis=2)


def components(train, query, graph, clin, contradictions, settings):
    geometry, transforms = train_geometry(train, query)
    result, retained = {}, {}
    for shape in dict.fromkeys(g for g, _, _ in settings):
        trained, exams = geometry[shape]
        configs = [p for g, p, _ in settings if g == shape]
        groups_by_size = {k: KMeans(n_clusters=k, n_init=4, random_state=42)
                          .fit_predict(trained.reshape(len(trained), -1)) for k in sorted({c[0] for c in configs})}
        for (groups, count, weight) in dict.fromkeys(configs):
            group = groups_by_size[groups]
            support = top_mass(graph + weight * clin, np.ones_like(contradictions, dtype=bool), count)
            rebut = top_mass(graph + 0.045 * np.minimum(contradictions, 3), contradictions > 0, count)
            support_p, support_w = build_prototypes(support, group, groups, trained)
            rebut_p, rebut_w = build_prototypes(rebut, group, groups, trained)
            sim_good = scores(support_p, support_w, exams)
            sim_bad = scores(rebut_p, rebut_w, exams)
            temperatures = {r[2] for s, p, r in settings if s == shape and p == (groups, count, weight)}
            has_rebuttals = rebut_w.sum(axis=1) > 0
            for temperature in temperatures:
                more = marginal(sim_good, support_w, temperature)
                less = marginal(sim_bad, rebut_w, temperature)
                result[shape, (groups, count, weight), temperature] = (
                    more, np.where(has_rebuttals[None], less, more))
            retained[shape, groups] = group
    return result, dict(transform=transforms, fitted_groups=retained)


def evaluate(train_rows, query_rows, train, query, ga, gb, weights, options):
    if any(set(train_rows[name]) & set(query_rows[name]) for name in ("group_id", "report_group")):
        raise ValueError("TRAIN prototype source overlaps held-out study or report groups")
    all_rewards = graph_rewards(ga + gb)
    n, count = len(ga), len(gb)
    agreement, contra = report_relations(train["labels"], query["labels"])
    values, state = components(train["views"], query["views"], all_rewards[:n, n:], agreement, contra,
                               [setting for _, setting in options])
    target = all_rewards[n:, n:]
    base = score(weights, query["views"], query["text"])
    allowed = eligible(query_rows, query_rows)
    first = shortlist(base, allowed, 1)[:, 0]
    records = [(-1, *stats(first, query_rows, query["labels"], target, query["teacher"])[:2])]
    pos, neg = query["labels"] == 1, query["labels"] == 2
    pn, nn = pos.sum(), neg.sum()
    q = np.arange(count)
    for i, (geometry, prototypes, ranking) in options:
        scale, w_final, temperature = ranking
        good, bad = values[geometry, prototypes, temperature]
        utility = good + scale * (good - bad) + w_final * base
        top = shortlist(utility, allowed, 1)[:, 0]
        pk, pf = (pos & pos[top]).sum() / pn, (pos & neg[top]).sum() / pn
        nk, nf = (neg & neg[top]).sum() / nn, (neg & pos[top]).sum() / nn
        record = dict(clinical=(pk + nk - pf - nf) / 2, radgraph_er=target[q, top].mean(),
                      pos_keep=pk, neg_keep=nk, pos_flip=pf, neg_flip=nf,
                      concentration=np.bincount(top).max() / count)
        records.append((i, record, top))
    return records, state, target


def run():
    torch.set_num_threads(2)
    out = RUN.parent / "report_prototypes_20261201"
    out.mkdir(exist_ok=True)
    options = list(enumerate(SETTINGS))
    seal(out / "protocol.json", dict(
        source=file_hash(Path(__file__)), manifest=file_hash(CFG.manifest_path),
        clinical_goal=0.50, radgraph_er_goal=0.35,
        options=[[g, list(p), list(r)] for _, (g, p, r) in options],
        construction="TRAIN-only visual clusters in part-specific or aligned dual-view spaces. For each candidate, "
                     "build centroids for TRAIN reports with compatible graphs/polarity and for close clinical opposites. "
                     "Score support and optionally compare with similar contradictory prototypes.",
        selection="Pick support-only and contrastive winners among the TRAIN-fold options by the weaker normalized "
                  "clinical/RadGraph gain, penalizing high modal concentration and loss of positive retention."))
    rows, bank = core("train")
    graphs = graph_bank(rows, "train")
    frames = []
    for fold, (a, b) in enumerate(train_folds(rows), 1):
        path = out / f"fold{fold}.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
            continue
        tr, qr = [rows.iloc[ix].reset_index(drop=True) for ix in (a, b)]
        train, query = ({k: v[ix] for k, v in bank.items()} for ix in (a, b))
        ga, gb = ([graphs[i] for i in ix] for ix in (a, b))
        with threadpool_limits(limits=2):
            result, _, _ = evaluate(tr, qr, train, query, ga, gb, base_weight(fold, device="cpu"), options)
        log = pd.DataFrame([dict(id=i, fold=fold, **m) for i, m, _ in result])
        save_table(log, path)
        frames.append(log)
        print(f"Report prototypes TRAIN fold {fold}: {len(options)} settings", flush=True)
    means = pd.concat(frames, ignore_index=True).groupby("id").mean(numeric_only=True)
    baseline = means.loc[-1]
    means["score"] = (np.minimum((means.clinical - baseline.clinical) / 0.045,
                                 (means.radgraph_er - baseline.radgraph_er) / 0.04)
                      - 1.6 * np.maximum(means.concentration - 0.35, 0)
                      - 8 * np.maximum(baseline.pos_keep - means.pos_keep, 0))
    ranking = means.drop(index=-1).sort_values("score", ascending=False)
    selected = {name: next(int(i) for i in ranking.index if (SETTINGS[i][2][0] > 0) == penalize)
                for name, penalize in (("support", False), ("support_minus_near_misses", True))}
    seal(out / "selection.json", dict(winners=selected, protocol_sha256=file_hash(out / "protocol.json")))
    save_table(means.reset_index(), out / "inner_means.csv")
    val_rows, val = core("val")
    val_graphs = graph_bank(val_rows, "val")
    indices = exclude_overlaps(rows, val_rows)
    train_rows = rows.iloc[indices].reset_index(drop=True)
    train = {key: value[indices] for key, value in bank.items()}
    train_graphs = [graphs[i] for i in indices]
    with threadpool_limits(limits=2):
        result, package, target = evaluate(train_rows, val_rows, train, val, train_graphs, val_graphs,
                                           base_weight(device="cpu"), [options[i] for i in selected.values()])
    joblib.dump(dict(**package, train_uids=train_rows.uid.to_list(),
                     settings={name: SETTINGS[i] for name, i in selected.items()}), out / "prototypes.joblib")
    names = (-1, *selected)
    table = []
    for (i, metric, top), name in zip(result, names, strict=True):
        if i == -1:
            values, pairs = metric, top
            name = "Final_D"
        else:
            values, pairs, _, _ = stats(top, val_rows, val["labels"], target, val["teacher"])
        table.append(dict(method=name, id=i, **values))
        save_table(pairs, out / f"{name}_val_pairs.csv")
    table = pd.DataFrame(table)
    save_table(table, out / "val.csv")
    print(table.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
