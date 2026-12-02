"""Learn pairwise report selection from TRAIN out-of-fold specialist disagreements."""

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from data import (
    CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
    init, read, save_table, score, seal, shortlist, stats, train_folds,
)
from graph_atoms import fit_atoms
from neighbor_reports import visual_matches
from pair_utility import take
from region_moments import predict


OUT = RUN / "candidate_tournament"
KEEP = 2
GENERATOR_NAMES = ("final_d", "estimated_graph", "neighbor_graph", "joint_finding", "frontal", "lateral")
PAIR_CLINICAL_WEIGHT = 0.26
MINIMUM_MARGIN = 0.012
FINDING_MATCH_TOLERANCE = 0.20
REGULARIZATION = 0.18
TRAINED_METHODS = ("uniform_tournament", "same_labels_disagreement")


@dataclass
class Candidates:
    indices: np.ndarray
    valid: np.ndarray
    evidence: np.ndarray
    query: np.ndarray
    labels: np.ndarray
    clinical: np.ndarray
    graph: np.ndarray


def features(rows, split):
    path = RUN / "features" / f"{split}.npz"
    marker = read(path.with_suffix(".json"))
    if marker["sha256"] != file_hash(path) or marker["manifest_sha256"] != file_hash(CFG.manifest_path):
        raise ValueError(f"Unverified {split} image/text features")
    with np.load(path, allow_pickle=False) as source:
        if rows.uid.tolist() != source["uids"].tolist():
            raise ValueError(f"Unaligned {split} image/text features")
        return {name: source[name] for name in ("regions", "sentences", "sentence_mask")}


def unique_candidates(scores, allowed):
    proposals = np.concatenate([shortlist(value, allowed, KEEP) for value in scores], axis=1)
    valid = np.ones_like(proposals, dtype=bool)
    for index in range(1, proposals.shape[1]):
        valid[:, index] = np.all(proposals[:, index, None] != proposals[:, :index], axis=1)
    return proposals, valid


def regional_scores(local, indices):
    """Attention-free summaries of per-view sentence/region cosine compatibility."""
    result = np.empty((*indices.shape, 6), dtype=np.float32)
    region, sentence, mask = local["regions"], local["sentences"], local["sentence_mask"]
    for start in range(0, len(indices), 20):
        stop = min(start + 20, len(indices))
        indexed = indices[start:stop]
        image = region[start:stop].reshape(stop - start, 1, 32, 512).astype(np.float32)
        docs = sentence[indexed].astype(np.float32).swapaxes(-1, -2)
        dots = (image @ docs).reshape(stop - start, indices.shape[1], 2, 16, -1)
        valid = mask[indexed][:, :, None]
        counts = np.maximum(valid.sum(-1), 1)
        highest = dots.max(3)
        mean_top = np.partition(dots, 13, axis=3)[:, :, :, -3:].mean(3)
        mean_all = dots.mean(3)
        result[start:stop] = np.concatenate([(metric * valid).sum(-1) / counts
                                             for metric in (highest, mean_top, mean_all)], axis=-1)
    return result


def finding_probability(train, held):
    a = train["views"].reshape(len(train["views"]), -1)
    b = held["views"].reshape(len(held["views"]), -1)
    mean = a.mean(0)
    a, b = a - mean, b - mean
    scale = np.einsum("ij,ij->", a, a) / len(a)
    gram, cross = (a @ a.T) / scale, (b @ a.T) / scale
    probability = np.maximum(predict(train["labels"], (gram, gram), (cross, cross), 0, 2.8), 0)
    return probability / np.maximum(probability.sum(-1, keepdims=True), 1)


def adjustment(probability, signed, counts):
    return 0.5 * (probability[:, :, 0] @ signed.T / counts[0] - probability[:, :, 1] @ signed.T / counts[1])


def assemble(training, held, graphs_train, graphs_held, held_rows, local, weight):
    base = score(weight, held["views"], held["text"])
    graph_probe = fit_atoms(training["views"], graphs_train, feature="concat", regularization=0.16)
    expected = graph_probe.score(held["views"], graphs_held)
    full_reward = graph_rewards(graphs_train + graphs_held)
    size = len(graphs_train)
    reward = full_reward[size:, size:]
    train_to_candidate = full_reward[:size, size:]
    visual = visual_matches(training["views"], held["views"], "paired_cosine")
    neighbors = np.argsort(-visual, axis=1, kind="stable")[:, :40]
    values = np.take_along_axis(visual, neighbors, axis=1)
    mass = np.exp((values - values[:, :1]) / 0.055)
    mass /= mass.sum(1, keepdims=True)
    weights = np.zeros_like(visual)
    weights[np.arange(len(weights))[:, None], neighbors] = mass
    neighbor_graph = weights @ train_to_candidate - 0.35 * train_to_candidate.mean(0)
    probability = finding_probability(training, held)
    pos, neg = ((held["labels"] == code).astype(np.float32) for code in (1, 2))
    counts = [(training["labels"] == code).sum(1).mean() for code in (1, 2)]
    estimated_clinical = adjustment(probability, pos - neg, counts)
    supervised_clinical = adjustment(np.stack((pos, neg), axis=-1), pos - neg, counts)
    frontal = held["views"][:, 0] @ held["text"].T
    lateral = held["views"][:, 1] @ held["text"].T
    joint = base + 0.33 * expected + 0.33 * estimated_clinical
    allowed = eligible(held_rows, held_rows)
    generators = (base, expected + 0.12 * base, neighbor_graph + 0.12 * base, joint, frontal, lateral)
    indices, valid = unique_candidates(generators, allowed)
    row = np.arange(len(held_rows))[:, None]
    features = [matrix[row, indices] for matrix in (base, expected, neighbor_graph, estimated_clinical, frontal, lateral)]
    local_features = regional_scores(local, indices)
    groups = held["labels"][indices]
    counts_by_candidate = np.stack(((groups == 1).sum(2), (groups == 2).sum(2)), axis=-1)
    evidence = np.concatenate((np.stack(features, axis=-1), local_features, counts_by_candidate.astype(np.float32)), axis=-1)
    query = np.column_stack((probability[:, :, 0].sum(1), probability[:, :, 1].sum(1),
                             (held["views"][:, 0] * held["views"][:, 1]).sum(1),
                             (mass * values).sum(1), np.abs(local_features[:, :, 0] - local_features[:, :, 1]).mean(1)))
    return Candidates(indices, valid, evidence, query, groups, supervised_clinical[row, indices], reward[row, indices]), reward


def paired_features(bank):
    left, right = np.triu_indices(bank.indices.shape[1], k=1)
    features = bank.evidence
    available = bank.valid[:, :, None]
    count = available.sum(1, keepdims=True)
    center = (features * available).sum(1, keepdims=True) / count
    variance = ((features - center) ** 2 * available).sum(1, keepdims=True) / count
    spread = np.maximum(np.sqrt(variance), 1e-4)
    standardized = ((features - center) / spread).astype(np.float32)
    delta = standardized[:, left] - standardized[:, right]
    raw = features[:, left] - features[:, right]
    same = (bank.labels[:, left] == bank.labels[:, right]).all(2)
    disagreement = ((raw[:, :, 0] * raw[:, :, 1] < 0) | (raw[:, :, 4] * raw[:, :, 5] < 0))
    comparison = [delta, raw, delta * same[:, :, None], delta * disagreement[:, :, None]]
    for query_dimension in bank.query.T:
        comparison.append(delta * query_dimension[:, None, None])
    return np.concatenate(comparison, axis=2), left, right, same, disagreement


def fit_comparator(banks, matched):
    xs, ys, weights = [], [], []
    for bank in banks:
        x, left, right, same, opposed = paired_features(bank)
        target = bank.graph + PAIR_CLINICAL_WEIGHT * bank.clinical
        difference = target[:, left] - target[:, right]
        valid = bank.valid[:, left] & bank.valid[:, right] & (np.abs(difference) > MINIMUM_MARGIN)
        direction = np.sign(difference[valid])
        pair_weight = np.clip(np.abs(difference[valid]), 0.025, 0.4)
        if matched:
            pair_weight *= 1 + 1.0 * same[valid] + 2.5 * (same & opposed)[valid]
        xs.append(x[valid])
        ys.append(direction > 0)
        weights.append(pair_weight)
    x, y, w = np.concatenate(xs), np.concatenate(ys), np.concatenate(weights)
    # Opposite orientation gives the same learned preference with its sign reversed.
    scale = np.maximum(x.std(0), 0.015)
    x /= scale
    model = LogisticRegression(C=REGULARIZATION, fit_intercept=False, solver="newton-cholesky", max_iter=100)
    model.fit(np.concatenate((x, -x)), np.concatenate((y, ~y)), sample_weight=np.tile(w / w.mean(), 2))
    return model, scale, int(len(x))


def tournament(bank, model, scale, guarded=False):
    x, left, right, _, _ = paired_features(bank)
    preferences = expit((x / scale) @ model.coef_[0])
    valid = bank.valid.copy()
    if guarded:
        clinical = bank.evidence[:, :, 3]
        best = np.where(valid, clinical, -np.inf).max(1, keepdims=True)
        valid &= clinical >= best - FINDING_MATCH_TOLERANCE
    win = np.zeros_like(bank.clinical)
    count = np.zeros_like(win)
    for i, (a, b) in enumerate(zip(left, right)):
        eligible_pair = valid[:, a] & valid[:, b]
        win[:, a] += preferences[:, i] * eligible_pair
        win[:, b] += (1 - preferences[:, i]) * eligible_pair
        count[:, a] += eligible_pair
        count[:, b] += eligible_pair
    result = np.where(valid, win / np.maximum(count, 1), -np.inf)
    return bank.indices[np.arange(len(bank.indices)), result.argmax(1)]


def experiment():
    init()
    rows, training = core("train")
    train_graphs = graph_bank(rows, "train")
    raw = features(rows, "train")
    seal(OUT / "protocol.json", {
        "script_sha256": file_hash(__file__), "manifest_sha256": file_hash(CFG.manifest_path),
        "generators": list(GENERATOR_NAMES), "candidate_count_per_generator": KEEP,
        "paired_clinical_weight": PAIR_CLINICAL_WEIGHT, "min_preference_margin": MINIMUM_MARGIN,
        "clinical_guard_tolerance": FINDING_MATCH_TOLERANCE, "logistic_regularization": REGULARIZATION,
        "logistic_solver": "newton-cholesky",
        "preference": "From held-out TRAIN clinical agreement and true RadGraph. Upweight paired candidates with identical named clinical states when global and graph scores conflict or the two views disagree.",
        "selection": "No sweep. Uniform-pair arm is the matched control for the disagreement-weighted arm. Evaluate once on VAL, exclude report/study overlap from authors' training sources.",
    })
    banks = []
    for fold, (train, held) in enumerate(train_folds(rows), 1):
        result, _ = assemble(take(training, train), take(training, held),
                             [train_graphs[i] for i in train], [train_graphs[i] for i in held],
                             rows.iloc[held].reset_index(drop=True), take(raw, held), base_weight(fold, device="cpu"))
        banks.append(result)
        print(f"Fold {fold}: {len(held)} held queries; mean {result.valid.sum(1).mean():.2f} distinct reports", flush=True)
    trained = {name: fit_comparator(banks, name == "same_labels_disagreement") for name in TRAINED_METHODS}
    joblib.dump(trained, OUT / "comparators.joblib")
    seal(OUT / "selection.json", {
        "protocol_sha256": file_hash(OUT / "protocol.json"), "model_sha256": file_hash(OUT / "comparators.joblib"),
        "training_pairs": {name: trained[name][2] for name in trained},
    })

    held_rows, held = core("val")
    held_graphs = graph_bank(held_rows, "val")
    fit = np.flatnonzero(~(rows.uid.isin(held_rows.uid) | rows.group_id.isin(held_rows.group_id)
                           | rows.report_group.isin(held_rows.report_group)))
    candidate, reward = assemble(take(training, fit), held, [train_graphs[i] for i in fit], held_graphs,
                                 held_rows, features(held_rows, "val"), base_weight(device="cpu"))
    ranking = {name: candidate.indices[:, KEEP * index] for index, name in enumerate(GENERATOR_NAMES)}
    for name, (model, scale, _) in trained.items():
        ranking[name] = tournament(candidate, model, scale)
        ranking[name + "_clinical_guard"] = tournament(candidate, model, scale, guarded=True)
    output = []
    for name, top in ranking.items():
        measures, pairs, _, _ = stats(top, held_rows, held["labels"], reward, held["teacher"])
        output.append({"method": name, **measures})
        if name in TRAINED_METHODS:
            save_table(pairs, OUT / f"val_{name}_pairs.csv")
    table = pd.DataFrame(output)
    save_table(table, OUT / "val.csv")
    print(table.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(3):
        experiment()
