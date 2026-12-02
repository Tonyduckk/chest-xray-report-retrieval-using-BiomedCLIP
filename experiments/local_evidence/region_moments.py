"""Probe whether spatial statistics add finding signal to frozen BiomedCLIP."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from data import (
    CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
    init, read, save_table, score, seal, shortlist, stats, train_folds,
)
from neighbor_reports import (
    GEOMETRIES, NEIGHBORS, RANKING, clinical_reward, select_reports, visual_matches, votes,
)
from retrieval.report_evaluation import CONDITIONS


FEATURES = RUN / "features"
OUT = RUN / "region_moments"
MIXING = (0.0, 0.18, 0.40, 0.65)
RIDGE = (0.045, 0.18, 0.70, 2.8)
MINIMUM_SUPPORT = 5


def image_features(rows, views, split):
    path = FEATURES / f"{split}.npz"
    marker = read(path.with_suffix(".json"))
    if file_hash(path) != marker["sha256"] or file_hash(CFG.manifest_path) != marker["manifest_sha256"]:
        raise ValueError(f"The archived {split} region feature identity changed")
    with np.load(path, allow_pickle=False) as archive:
        if archive["uids"].tolist() != rows.uid.tolist() or not np.array_equal(archive["global_images"], views):
            raise ValueError(f"The {split} patch and global feature orders differ")
        patch = archive["regions"].astype(np.float32).reshape(len(rows), 2, 4, 4, 512)
    if not np.isfinite(patch).all():
        raise ValueError(f"The {split} patch features are nonfinite")
    blocks = patch.reshape(len(rows), 2, 2, 2, 2, 2, 512).transpose(0, 1, 2, 4, 3, 5, 6)
    return {
        "global": views.reshape(len(rows), -1),
        "view_mean": patch.mean((2, 3)).reshape(len(rows), -1),
        "view_std": patch.std((2, 3)).reshape(len(rows), -1),
        "quadrant_mean": blocks.mean((4, 5)).reshape(len(rows), -1),
        "quadrant_std": blocks.std((4, 5)).reshape(len(rows), -1),
    }


def kernels(training, evaluation):
    """Scale each feature family by its centered TRAIN kernel's mean diagonal."""
    gram, cross = {}, {}
    for key, descriptors in training.items():
        center = descriptors.mean(0)
        x, z = descriptors - center, evaluation[key] - center
        energy = np.einsum("ij,ij->", x, x) / len(x)
        if energy <= 0:
            raise ValueError(f"No TRAIN contrast in {key}")
        gram[key] = (x @ x.T) / energy
        cross[key] = (z @ x.T) / energy
    patch_keys = [key for key in training if key != "global"]
    grams = gram.pop("global"), sum(gram.values()) / len(patch_keys)
    crosses = cross.pop("global"), sum(cross.values()) / len(patch_keys)
    return grams, crosses


def predict(train_labels, gram, cross, mixing, penalty):
    targets = np.stack((train_labels == 1, train_labels == 2), axis=2).astype(np.float32)
    targets = targets.reshape(len(train_labels), -1)
    prior = targets.mean(0)
    training = ((1 - mixing) * gram[0] + mixing * gram[1]).astype(np.float32)
    training.flat[:: len(training) + 1] += penalty
    dual = cho_solve(cho_factor(training, overwrite_a=True, check_finite=False), targets - prior, check_finite=False)
    validation = (1 - mixing) * cross[0] + mixing * cross[1]
    return (validation @ dual + prior).reshape(len(validation), train_labels.shape[1], 2)


def assess(labels, prediction):
    result, records = {}, []
    for index, (name, code) in enumerate((("positive", 1), ("negative", 2))):
        binary = labels == code
        count = binary.sum(0)
        included = (count >= MINIMUM_SUPPORT) & (len(binary) - count >= MINIMUM_SUPPORT)
        if not included.any():
            raise ValueError(f"No supported {name} targets")
        probs = prediction[:, :, index]
        result[f"{name}_micro_ap"] = average_precision_score(binary.ravel(), probs.ravel())
        supported = average_precision_score(binary[:, included], probs[:, included], average=None)
        result[f"{name}_macro_ap"] = float(np.mean(supported))
        for condition, positives, ap in zip(np.asarray(CONDITIONS[:13])[included], count[included], supported):
            records.append({"state": name, "condition": condition, "support": int(positives), "AP": float(ap)})
    result["balanced_macro_ap"] = (result["positive_macro_ap"] + result["negative_macro_ap"]) / 2
    return result, records


def subset(features, ids):
    return {key: family[ids] for key, family in features.items()}


def neighbor_confirmation(train_rows, val_rows, train, val, train_ids, predictions):
    """Use the same locked graph-neighbor scores in both classification arms."""
    directory = RUN / "neighbor_reports_clean"
    lock = read(directory / "selection.json")
    if lock["protocol_sha256"] != file_hash(directory / "protocol.json"):
        raise ValueError("The existing neighbor selection does not match its protocol")
    configs = list(product(GEOMETRIES, NEIGHBORS, RANKING))
    mode, neighbor, weights = configs[lock["winners"]["neighbors_with_D"]]
    train_graphs = graph_bank(train_rows, "train")
    val_graphs = graph_bank(val_rows, "val")
    training_graphs = [train_graphs[i] for i in train_ids]
    graph = graph_rewards(training_graphs + val_graphs)[:len(train_ids), len(train_ids):]
    allowed = eligible(val_rows, val_rows)
    base = score(base_weight(device="cpu"), val["views"], val["text"])
    pool_labels = train["labels"][train_ids]
    similarity = visual_matches(train["views"][train_ids], val["views"], mode)
    graph_score, clinical_score = votes(similarity, graph, clinical_reward(pool_labels, val["labels"]))[neighbor]
    graph_prior = graph.mean(0)
    top = {"final_d": shortlist(base, allowed, 1)[:, 0]}
    top["locked_neighbor"] = select_reports(weights, (graph_score, clinical_score), graph_prior, base, allowed)
    pos, neg = (val["labels"] == 1).astype(np.float32), (val["labels"] == 2).astype(np.float32)
    signed = pos - neg
    pos_count, neg_count = (pool_labels == 1).sum(1).mean(), (pool_labels == 2).sum(1).mean()
    for method, prediction in predictions.items():
        probability = np.maximum(prediction, 0)
        probability /= np.maximum(probability.sum(2, keepdims=True), 1)
        clinical = 0.5 * (probability[:, :, 0] @ signed.T / pos_count - probability[:, :, 1] @ signed.T / neg_count)
        top[method] = select_reports(weights, (graph_score, clinical), graph_prior, base, allowed)
    reference = graph_rewards(val_graphs)
    return pd.DataFrame([
        {"method": method, **stats(index, val_rows, val["labels"], reference, val["teacher"])[0]}
        for method, index in top.items()
    ])


def experiment():
    init()
    rows, train = core("train")
    training = image_features(rows, train["views"], "train")
    seal(OUT / "protocol.json", {
        "script_sha256": file_hash(__file__),
        "mixing": list(MIXING), "ridge_penalties": list(RIDGE), "support_threshold": MINIMUM_SUPPORT,
        "features": list(training), "manifest_sha256": file_hash(CFG.manifest_path),
        "selection": "Select each arm on mean three-fold TRAIN macro AP of positive and negative states; use no reference labels for retrieval inference.",
        "outer_training": "Exclude any TRAIN study with a UID, group, or normalized report group shared with VAL.",
        "ranking": "Keep the previously locked graph-neighbor score and rank settings. Replace the neighbor clinical estimate with predicted clinical agreement.",
    })
    records = []
    for fold, (a, b) in enumerate(train_folds(rows), 1):
        gram, cross = kernels(subset(training, a), subset(training, b))
        for mixing, penalty in product(MIXING, RIDGE):
            prediction = predict(train["labels"][a], gram, cross, mixing, penalty)
            scores, _ = assess(train["labels"][b], prediction)
            records.append(dict(fold=fold, mixing=mixing, penalty=penalty, **scores))
        print(f"Fold {fold}: compared {len(MIXING) * len(RIDGE)} probe settings", flush=True)
    table = pd.DataFrame(records)
    save_table(table, OUT / "train_folds.csv")
    average = table.drop(columns="fold").groupby(["mixing", "penalty"], as_index=False).mean()
    average = average.sort_values(["balanced_macro_ap", "mixing", "penalty"], ascending=[False, True, False])
    save_table(average, OUT / "train_means.csv")
    arms = {"global_only": average[average.mixing == 0].iloc[0],
            "global_plus_regions": average[average.mixing > 0].iloc[0]}
    chosen = {name: [float(arm.mixing), float(arm.penalty)] for name, arm in arms.items()}
    seal(OUT / "selection.json", {"settings": chosen, "protocol_sha256": file_hash(OUT / "protocol.json")})
    print("TRAIN lock", chosen, flush=True)

    held, val = core("val")
    evaluation = image_features(held, val["views"], "val")
    fit = np.flatnonzero(~(rows.uid.isin(held.uid) | rows.group_id.isin(held.group_id)
                           | rows.report_group.isin(held.report_group)))
    gram, cross = kernels(subset(training, fit), evaluation)
    predictions, summary, findings = {}, [], []
    for method, setting in chosen.items():
        prediction = predict(train["labels"][fit], gram, cross, *setting)
        predictions[method] = prediction
        scores, records = assess(val["labels"], prediction)
        summary.append(dict(method=method, train_studies=len(fit), val_studies=len(held), **scores))
        findings.extend(dict(method=method, **record) for record in records)
    result = pd.DataFrame(summary)
    save_table(result, OUT / "val_ap.csv")
    save_table(pd.DataFrame(findings), OUT / "val_findings.csv")
    print(result.round(4).to_string(index=False), flush=True)
    reranking = neighbor_confirmation(rows, held, train, val, fit, predictions)
    save_table(reranking, OUT / "val_retrieval.csv")
    print(reranking.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(3):
        experiment()
