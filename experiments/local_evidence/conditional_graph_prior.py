"""Estimate exact graph agreement by predicting report profiles from images."""
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
import torch

from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  read, save_table, score, seal, shortlist, stats, train_folds)
from graph_atoms import _incidence, fit_atoms
from utility_calibration import (PROBES, exclude_overlaps, expected_clinical, fit_probe,
                                 relative_image_support)


SETTINGS = tuple(product((2, 5, 10, 20), (0.60, 1.10), (0.0, 0.40), (0.0, 0.85),
                         (0.12, 0.26, 0.42), (0.04, 0.12), (65, 140)))


def graph_profiles(graphs, labels, groups, vocabulary):
    if groups == 2:
        return (labels == 1).any(axis=1).astype(np.int32)
    vectors, _ = _incidence(graphs, vocabulary)
    vectors = normalize(vectors).toarray()
    signs = (labels == 1).astype(np.float32) - 0.50 * (labels == 2)
    z = np.column_stack((vectors, signs * 0.32))
    return KMeans(n_clusters=groups, n_init=5, random_state=42).fit_predict(z)


def prepare(weight, train, query, train_graphs, candidate_graphs, graph_config, groups):
    base = score(weight, query["views"], query["text"])
    background_base = score(weight, train["views"], query["text"])
    relative = relative_image_support(base, background_base)
    n_train = len(train_graphs)
    report_utility = graph_rewards(train_graphs + candidate_graphs)[:n_train, n_train:]
    graph_prior = report_utility.mean(axis=0)
    train_vec, query_vec = (b["views"].reshape(len(b["views"]), -1) for b in (train, query))
    atom_model = fit_atoms(train["views"], train_graphs, **graph_config)
    finding_model = fit_probe(train["views"], train["labels"], method="logistic", regularization=1.0)
    counts = np.array([(train["labels"] == v).sum() for v in (1, 2)]) / n_train
    clinical = expected_clinical(finding_model.predict_proba(query["views"]), query["labels"], counts)
    atom_background = atom_model.score(train["views"], candidate_graphs).mean(axis=0)
    atom_signal = atom_model.score(query["views"], candidate_graphs) - atom_background
    estimates, profiles = {}, {}
    for k in groups:
        ids = graph_profiles(train_graphs, train["labels"], k, atom_model.atom_index)
        head = LogisticRegression(C=5.0, max_iter=250, random_state=42).fit(train_vec, ids)
        bank = np.stack([report_utility[ids == group].mean(axis=0) for group in head.classes_])
        log_prob = np.log(head.predict_proba(query_vec).clip(1e-9, 1.0))
        profiles[k] = (head, ids)
        for t in (0.60, 1.10):
            estimates[k, t] = softmax(log_prob / t, axis=1) @ bank
    state = dict(graph_atom_model=atom_model, finding_model=finding_model, background_views=train["views"],
                 graph_profiles=profiles, background_graphs=train_graphs, reference_counts=counts)
    return (base, relative, graph_prior, atom_signal, clinical, estimates), state


def evaluate(settings, rows, bank, target, values, keep_top=False):
    base, relative, graph_prior, atom_signal, clinical, estimates = values
    allowed = eligible(rows, rows)
    row = np.arange(len(base))[:, None]
    orders = {}
    for w in (0.0, 0.40):
        score_mix = (1 - w) * base + w * relative
        orders[w] = score_mix, shortlist(score_mix, allowed, 140)
    true_pos, true_neg = bank["labels"] == 1, bank["labels"] == 2
    denom_pos, denom_neg = true_pos.sum(), true_neg.sum()
    for i, config in settings:
        groups, temp, relative_weight, atom_weight, graph_weight, clinical_weight, k = config
        image, order = orders[relative_weight]
        candidate = order[:, :k]
        # One third of the general report prior is removed even for uncertain queries.
        joint_utility = (estimates[groups, temp][row, candidate] - graph_prior[candidate] / 3
                         + atom_weight * atom_signal[row, candidate])
        score_matrix = (image[row, candidate] + graph_weight * joint_utility
                        + clinical_weight * clinical[row, candidate])
        ix = candidate[row[:, 0], score_matrix.argmax(axis=1)]
        pos, neg = true_pos[ix], true_neg[ix]
        pk, pf = (true_pos & pos).sum() / denom_pos, (true_pos & neg).sum() / denom_pos
        nk, nf = (true_neg & neg).sum() / denom_neg, (true_neg & pos).sum() / denom_neg
        yield i, dict(clinical=(pk + nk - pf - nf) / 2, radgraph_er=target[row[:, 0], ix].mean(),
                      concentration=np.bincount(ix).max() / len(ix), pos_keep=pk, neg_keep=nk,
                      pos_flip=pf, neg_flip=nf), ix if keep_top else None


def run():
    torch.set_num_threads(2)
    out = RUN.parent / "conditional_graph_prior_20261201"
    out.mkdir(exist_ok=True)
    source = RUN / "atoms" / "selection.json"
    cfg = PROBES[read(source)["chosen"]["graph_plus_clinical"]["probe"]]
    seal(out / "protocol.json", dict(
        source=file_hash(Path(__file__)), calibration_source=file_hash(Path(__file__).with_name("utility_calibration.py")),
        manifest=file_hash(CFG.manifest_path), atom_selection=file_hash(source), graph_config=cfg,
        settings=[list(s) for s in SETTINGS], clinical_goal=0.50, radgraph_er_goal=0.35,
        profile="Predict partition memberships from BiomedCLIP image embeddings. Reweight the exact TRAIN RadGraph "
                "reward distribution for each candidate using profile probabilities. Subtract one third of the "
                "unconditional reward to dampen generic reports.",
        selection="Select one balanced and one diversity-weighted configuration on TRAIN folds using the weaker "
                   "normalized clinical/RadGraph gain, an explicit worst-fold concentration penalty, and no VAL tuning."))
    rows, bank = core("train")
    graphs = graph_bank(rows, "train")
    records = []
    for fold, (a, b) in enumerate(train_folds(rows), 1):
        path = out / f"fold{fold}.csv"
        if path.exists():
            records.append(pd.read_csv(path))
            continue
        query_rows = rows.iloc[b].reset_index(drop=True)
        a = a[exclude_overlaps(rows.iloc[a], query_rows)]
        train, query = ({key: value[ix] for key, value in bank.items()} for ix in (a, b))
        ga, gb = ([graphs[i] for i in ix] for ix in (a, b))
        target = graph_rewards(gb)
        with threadpool_limits(limits=2):
            values, _ = prepare(base_weight(fold, device="cpu"), train, query, ga, gb, cfg, (2, 5, 10, 20))
            base_top = shortlist(values[0], eligible(query_rows, query_rows), 1)[:, 0]
            baseline = stats(base_top, query_rows, query["labels"], target, query["teacher"])[0]
            result = [dict(id=-1, fold=fold, **baseline)]
            result.extend(dict(id=i, fold=fold, **s) for i, s, _ in evaluate(
                enumerate(SETTINGS), query_rows, query, target, values))
        log = pd.DataFrame(result)
        records.append(log)
        save_table(log, path)
        print(f"Conditional report profiles TRAIN fold {fold}: {len(SETTINGS)} configurations", flush=True)
    logs = pd.concat(records, ignore_index=True)
    means = logs.groupby("id").mean(numeric_only=True)
    mean_base = means.loc[-1]
    means["worst_concentration"] = logs.groupby("id").concentration.max()
    base_sel = np.minimum((means.clinical - mean_base.clinical) / 0.045,
                          (means.radgraph_er - mean_base.radgraph_er) / 0.04)
    means["balance"] = base_sel - 2.0 * np.maximum(means.worst_concentration - 0.4, 0)
    means["diversity"] = base_sel - 3.0 * np.maximum(means.worst_concentration - 0.25, 0)
    winners = {key: int(means.drop(index=-1)[key].idxmax()) for key in ("balance", "diversity")}
    seal(out / "selection.json", dict(winners=winners, protocol_sha256=file_hash(out / "protocol.json")))
    save_table(means.reset_index(), out / "inner_means.csv")
    query_rows, query = core("val")
    ix = exclude_overlaps(rows, query_rows)
    train = {key: value[ix] for key, value in bank.items()}
    ga, gb = [graphs[i] for i in ix], graph_bank(query_rows, "val")
    target = graph_rewards(gb)
    with threadpool_limits(limits=2):
        values, state = prepare(base_weight(device="cpu"), train, query, ga, gb, cfg,
                                sorted({SETTINGS[i][0] for i in winners.values()}))
    joblib.dump(dict(**state, options={name: SETTINGS[i] for name, i in winners.items()}), out / "profile_heads.joblib")
    base_top = shortlist(values[0], eligible(query_rows, query_rows), 1)[:, 0]
    baseline = stats(base_top, query_rows, query["labels"], target, query["teacher"])[0]
    vals = [dict(method="Final_D", id=-1, **baseline)]
    for name, i in winners.items():
        (_, _, top), = evaluate([(i, SETTINGS[i])], query_rows, query, target, values, keep_top=True)
        summary, pairs, _, _ = stats(top, query_rows, query["labels"], target, query["teacher"])
        vals.append(dict(method=name, id=i, **summary))
        save_table(pairs, out / f"{name}_val_pairs.csv")
    table = pd.DataFrame(vals)
    save_table(table, out / "val.csv")
    print(table.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
