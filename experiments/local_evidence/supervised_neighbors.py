"""Learn which frozen image embeddings can transfer positive findings and graph evidence."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  save_table, score, seal, shortlist, stats, train_folds)
from neighbor_reports import clinical_reward, unit
from utility_calibration import exclude_overlaps


GRAPH_WEIGHTS = (0.55, 1.40)
STEPS = (90, 240)
VOTES = tuple(product((12, 50, 115), (0.035, 0.085)))
RANK = tuple(product((0.0, 1.0), (0.25, 0.55), (0.065, 0.17, 0.31)))
REPRESENTATIONS = ((0.0, 0),) + tuple(product(GRAPH_WEIGHTS, STEPS))
SETTINGS = tuple(product(REPRESENTATIONS, VOTES, RANK))


def polarity_target(labels):
    """Reward known agreement, explicitly distinguish missing and contradictory positives."""
    p, n = [(labels == code).astype(np.float32) for code in (1, 2)]
    rarity = (0.25 / (0.04 + p.mean(axis=0))).clip(0.65, 3.0)
    positive = p * rarity
    agreement = positive @ (p - 1.25 * n - 0.30 * (1 - p - n)).T
    return (agreement / np.maximum(positive.sum(axis=1, keepdims=True), 1.0)
            + 0.23 * (n @ (n - 1.20 * p).T) / np.maximum(n.sum(axis=1, keepdims=True), 1.0))


def project(head, x):
    return F.normalize(head(x), dim=1)


def train_metric(train, query, graphs, labels, allowed, graph_weight):
    """Fit an image-only low-rank projection with a balanced contrastive reference loss."""
    torch.manual_seed(442)
    generator = torch.Generator().manual_seed(517)
    head = nn.Linear(train.shape[1], 96, bias=False)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0020, weight_decay=0.02)
    wanted = torch.from_numpy(polarity_target(labels) + graph_weight * graphs)
    legal = torch.from_numpy(allowed)
    has_positive = np.any(labels == 1, axis=1)
    pools = [torch.from_numpy(np.flatnonzero(has_positive == flag)) for flag in (True, False)]
    similarities, weights, losses = {}, {}, []
    for step in range(1, max(STEPS) + 1):
        anchor = torch.cat([pool[torch.randint(len(pool), (40,), generator=generator)] for pool in pools])
        gallery = torch.randperm(len(train), generator=generator)[:384]
        selection = legal[anchor[:, None], gallery]
        raw_target = wanted[anchor[:, None], gallery].masked_fill(~selection, -1e4)
        target = (raw_target / 0.23).softmax(dim=1)
        score = (project(head, train[anchor]) @ project(head, train[gallery]).T) / 0.095
        prediction = score.masked_fill(~selection, -1e4).log_softmax(dim=1)
        loss = -(target * prediction).sum(dim=1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if step in STEPS:
            with torch.no_grad():
                similarities[graph_weight, step] = (project(head, query) @ project(head, train).T).numpy()
                weights[graph_weight, step] = head.weight.detach().clone()
    return similarities, weights, losses


def similarity_bank(train, query, fit_graph, allowed):
    a, b = [x["views"].reshape(len(x["views"]), -1) for x in (train, query)]
    output = {(0.0, 0): unit(b) @ unit(a).T}
    pca = PCA(n_components=192, svd_solver="randomized", random_state=42).fit(a)
    xa, xb = [torch.from_numpy(unit(pca.transform(x))) for x in (a, b)]
    heads, loss = {}, {}
    for weight in GRAPH_WEIGHTS:
        scores, weights, losses = train_metric(xa, xb, fit_graph, train["labels"], allowed, weight)
        output.update(scores)
        heads.update(weights)
        loss[str(weight)] = [np.mean(losses[:15]), np.mean(losses[-15:])]
    return output, (pca, heads), loss


def neighbor_mass(similarity, k, temperature):
    indices = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
    values = np.take_along_axis(similarity, indices, axis=1)
    mass = np.exp((values - values[:, :1]) / temperature)
    distribution = np.zeros_like(similarity)
    distribution[np.arange(len(indices))[:, None], indices] = mass / mass.sum(axis=1, keepdims=True)
    return distribution


def evaluate(options, train, query, rows, pair_graph, reference, base, similarities):
    pair_clinical = clinical_reward(train["labels"], query["labels"])
    train_label = [(train["labels"] == i).astype(np.float32) for i in (1, 2)]
    ref_pos, ref_neg = [query["labels"] == i for i in (1, 2)]
    pos_count, neg_count = ref_pos.sum(), ref_neg.sum()
    allowed = eligible(rows, rows)
    q = np.arange(len(rows))
    vote_bank = {}
    for r, v in dict.fromkeys((r, v) for _, (r, v, _) in options):
        mass = neighbor_mass(similarities[r], *v)
        neighbor_pos, neighbor_neg = [mass @ y for y in train_label]
        diagnostics = dict(neighbor_pos_keep=(ref_pos * neighbor_pos).sum() / pos_count,
                           neighbor_pos_flip=(ref_pos * neighbor_neg).sum() / pos_count)
        vote_bank[r, v] = mass @ pair_graph, mass @ pair_clinical, diagnostics
    for cfg_id, (r, v, rank) in options:
        graph, clinic, diagnostics = vote_bank[r, v]
        w_base, w_graph, w_clinic = rank
        values = w_base * base + w_graph * graph + w_clinic * clinic
        top = shortlist(values, allowed, 1)[:, 0]
        pos, neg = ref_pos[top], ref_neg[top]
        pk, pf = (ref_pos & pos).sum() / pos_count, (ref_pos & neg).sum() / pos_count
        nk, nf = (ref_neg & neg).sum() / neg_count, (ref_neg & pos).sum() / neg_count
        yield cfg_id, dict(clinical=0.5 * (pk + nk - pf - nf), radgraph_er=reference[q, top].mean(),
                           concentration=np.bincount(top).max() / len(top), pos_keep=pk, neg_keep=nk,
                           pos_flip=pf, neg_flip=nf, **diagnostics), top


def partition(a, b, rows, bank, graphs):
    query_rows = rows.iloc[b].reset_index(drop=True)
    a = a[exclude_overlaps(rows.iloc[a], query_rows)]
    fitted_rows = rows.iloc[a].reset_index(drop=True)
    train, query = ({key: value[ix] for key, value in bank.items()} for ix in (a, b))
    ga, gb = ([graphs[i] for i in ix] for ix in (a, b))
    return train, query, fitted_rows, query_rows, ga, gb


def fitted_evaluation(train, query, fitted_rows, query_rows, ga, gb, base, settings):
    truth = graph_rewards(ga + gb)
    n = len(ga)
    base_top = shortlist(base, eligible(query_rows, query_rows), 1)[:, 0]
    baseline = stats(base_top, query_rows, query["labels"], truth[n:, n:], query["teacher"])[0]
    similar, model, curves = similarity_bank(train, query, truth[:n, :n], eligible(fitted_rows, fitted_rows))
    pairs = evaluate(settings, train, query, query_rows, truth[:n, n:], truth[n:, n:], base, similar)
    return baseline, list(pairs), model, curves, truth[n:, n:]


def run():
    torch.set_num_threads(2)
    out = RUN.parent / "supervised_neighbors_20261201"
    out.mkdir(exist_ok=True)
    seal(out / "protocol.json", dict(
        source=file_hash(Path(__file__)), manifest=file_hash(CFG.manifest_path), clinical_goal=0.50, radgraph_goal=0.35,
        configurations=[[list(r), list(v), list(w)] for r, v, w in SETTINGS],
        projection="TRAIN-centered PCA with 192 directions and a supervised 192-to-96 linear metric, with equal "
        "positive and other anchor sampling. Use exact ER supervision and positive polarity preservation; distinguish "
        "missed and explicitly contradicted findings. Remove any held-out groups from metric and neighbor fitting.",
        selection="Separate raw and learned metric selection on TRAIN folds, maximizing weaker standardized "
        "clinical/RadGraph improvement, with penalties for reduced positive retention or higher modal concentration."))
    rows, bank = core("train")
    graphs = graph_bank(rows, "train")
    records = []
    for fold, (a, b) in enumerate(train_folds(rows), 1):
        path = out / f"fold{fold}.csv"
        if path.exists():
            records.append(pd.read_csv(path))
            continue
        train, query, fitted_rows, query_rows, ga, gb = partition(a, b, rows, bank, graphs)
        base = score(base_weight(fold, device="cpu"), query["views"], query["text"])
        with threadpool_limits(limits=2):
            initial, trials, _, curves, _ = fitted_evaluation(
                train, query, fitted_rows, query_rows, ga, gb, base, list(enumerate(SETTINGS)))
        log = pd.DataFrame([dict(id=-1, fold=fold, **initial)] +
                           [dict(id=i, fold=fold, **values) for i, values, _ in trials])
        save_table(log, path)
        records.append(log)
        print(f"Supervised image metrics TRAIN fold {fold}: {len(SETTINGS)} configurations, loss {curves}", flush=True)
    result = pd.concat(records, ignore_index=True)
    means = result.groupby("id").mean(numeric_only=True)
    control = means.loc[-1]
    means["criterion"] = (np.minimum((means.clinical - control.clinical) / 0.045,
                                     (means.radgraph_er - control.radgraph_er) / 0.04)
                          - 1.6 * np.maximum(means.concentration - 0.34, 0)
                          - 8.0 * np.maximum(control.pos_keep - means.pos_keep, 0))
    ordered = means.drop(index=-1).sort_values("criterion", ascending=False)
    chosen = {name: next(int(i) for i in ordered.index if (SETTINGS[i][0][1] != 0) == learned)
              for name, learned in (("raw_neighbors", False), ("supervised_neighbors", True))}
    seal(out / "selection.json", dict(selected=chosen, protocol_sha256=file_hash(out / "protocol.json")))
    save_table(means.reset_index(), out / "inner_means.csv")
    query_rows, query = core("val")
    clean = exclude_overlaps(rows, query_rows)
    train = {key: value[clean] for key, value in bank.items()}
    fitted_rows = rows.iloc[clean].reset_index(drop=True)
    ga, gb = [graphs[i] for i in clean], graph_bank(query_rows, "val")
    base = score(base_weight(device="cpu"), query["views"], query["text"])
    with threadpool_limits(limits=2):
        initial, trials, model, curves, truth = fitted_evaluation(train, query, fitted_rows, query_rows, ga, gb,
                                                               base, [(i, SETTINGS[i]) for i in chosen.values()])
    pca, heads = model
    torch.save(dict(mean=torch.from_numpy(pca.mean_), components=torch.from_numpy(pca.components_),
                    weights=heads, train_uids=fitted_rows.uid.to_list(), settings={name: SETTINGS[i] for name, i in chosen.items()}),
               out / "metric.pt")
    table = [dict(method="Final_D", id=-1, **initial)]
    for name, (i, diagnostic, top) in zip(chosen, trials, strict=True):
        values, pairs, _, _ = stats(top, query_rows, query["labels"], truth, query["teacher"])
        table.append(dict(method=name, id=i, **values, neighbor_pos_keep=diagnostic["neighbor_pos_keep"],
                          neighbor_pos_flip=diagnostic["neighbor_pos_flip"]))
        save_table(pairs, out / f"{name}_val_pairs.csv")
    table = pd.DataFrame(table)
    save_table(table, out / "val.csv")
    print(f"Full TRAIN losses {curves}\n{table.round(5).to_string(index=False)}", flush=True)


if __name__ == "__main__":
    run()
