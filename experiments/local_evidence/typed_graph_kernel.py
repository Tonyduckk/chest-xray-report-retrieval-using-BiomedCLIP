"""Learn report utility with polarity-preserving semantic RadGraph kernels."""
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, eigh
from threadpoolctl import threadpool_limits

from augment_utility import load_extra
from data import (CFG, RUN, atom_set, base_weight, core, eligible, file_hash, graph_bank,
                  graph_rewards, read, save_table, score, seal, shortlist, stats, train_folds)
from entity_cache import load_atoms
from graph_atoms import fit_atoms
from joint_utility import ATOM, scale
from pair_utility import factor, image_kernel, take, targets


OUT = RUN / "entity_semantics" / "typed_kernel"
KERNEL = ((0.0, .32, .24), (.45, .32, .24), (.75, .32, .24), (.45, .12, .10))
RANKING = tuple(product((0., .30, .60), (.0, .4, .7), (.36, .66, .98), (.45, .9), (.0, .3)))


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-7)


def concept_bank(graphs, fitting_n, embeddings):
    counts = Counter(atom[0] for g in graphs[:fitting_n] for atom in atom_set(g))
    training_phrases = sorted(counts)
    original = np.stack([embeddings[t] for t in training_phrases])
    mean = original.mean(axis=0)
    centered = original - mean
    _, basis = eigh(centered.T @ centered, subset_by_index=(416, 511), check_finite=False)
    atoms = [sorted(atom_set(g)) for g in graphs]
    phrases = sorted({a[0] for row in atoms for a in row})
    vectors = normalize((np.stack([embeddings[p] for p in phrases]) - mean) @ basis)
    index = dict(zip(phrases, vectors, strict=True))
    labels = sorted({(a[1], a[2]) for row in atoms[:fitting_n] for a in row})
    label_position = {a: i for i, a in enumerate(labels)}
    signatures = np.zeros((len(graphs), len(labels), basis.shape[1]), dtype=np.float32)
    types = np.zeros((len(graphs), len(labels)), dtype=np.float32)
    for i, entries in enumerate(atoms):
        for phrase, label, has_relation in entries:
            position = label_position.get((label, has_relation))
            if position is not None:
                rarity = (np.log((fitting_n+1) / (counts[phrase]+1)) + 1.) ** .45
                signatures[i, position] += rarity * index[phrase]
                types[i, position] += 1
    # Different polarity or relation-presence slots never contribute to the same dot product.
    signatures = normalize(signatures) * np.sqrt(types[..., None])
    lengths = np.asarray([len(row) for row in atoms], dtype=np.float32)
    return signatures.reshape(len(graphs), -1), lengths


def semantic_reward(signatures, lengths):
    inner = signatures @ signatures.T
    total = lengths[:, None] + lengths[None, :]
    return np.divide(2 * inner, total, out=np.zeros_like(inner), where=total > 0)


def candidate_kernel(a, b, exact, sem, weight):
    cosine = (a["text"] @ b["text"].T).clip(-1, 1)
    structure = sum((a["labels"] == state).astype(np.float32) @ (b["labels"] == state).astype(np.float32).T
                    for state in (1, 2, 3)) / a["labels"].shape[1]
    return (.25 * cosine + .20 * np.exp((cosine-1)/.10)
            + .40 * ((1-weight) * exact + weight * sem) + .15 * structure)


def fit_scores(train, held, exact, semantic, fit_allowed, kernel, save=None):
    n = len(train["views"])
    share, image_penalty, text_penalty = kernel
    i_factor = factor(image_kernel(train["views"], train["views"], .075), image_penalty)
    i_right = image_kernel(train["views"], held["views"], .075)
    r_factor = factor(candidate_kernel(train, train, exact[:n, :n], semantic[:n, :n], share), text_penalty)
    r_right = candidate_kernel(train, held, exact[:n, n:], semantic[:n, n:], share)
    left = cho_solve(i_factor, i_right, check_finite=False).T
    right = cho_solve(r_factor, r_right, check_finite=False)
    exact_centers, means = targets(train["labels"], exact[:n, :n], fit_allowed)
    soft = semantic[:n, :n]
    soft_means = np.where(fit_allowed, soft, 0).sum(0) / fit_allowed.sum(0)
    centered = exact_centers + [np.where(fit_allowed, soft-soft_means, 0).astype(np.float32)]
    priors = np.vstack([means, soft_means])
    value = [left @ t @ right for t in centered]
    if save is not None:
        coeffs = [cho_solve(r_factor, cho_solve(i_factor, t, check_finite=False).T,
                            check_finite=False).T for t in centered]
        np.savez_compressed(save, coefficients=np.stack(coeffs),
                            prior_coefficients=cho_solve(r_factor, priors.T, check_finite=False).T)
    return value, priors @ right


def components(values, priors, atom, baseline):
    g, p, n, sem = values
    return (scale(g + priors[0]), scale(p + .65 * priors[1]), scale(n + .65 * priors[2]),
            scale(sem + priors[3]), scale(atom), scale(baseline))


def rank(parts, setting, allowed):
    exact, positive, negative, semantic, atom, cosine = parts
    concept_weight, atom_weight, clinical_weight, pos_weight, image_weight = setting
    graph = (1-atom_weight) * ((1-concept_weight) * exact + concept_weight * semantic) + atom_weight * atom
    clinical = scale(pos_weight * positive + .55 * negative)
    return shortlist(graph + clinical_weight * clinical + image_weight * cosine, allowed, 1)[:, 0]


def evidence(a, b, ar, br, ga, gb, xr, xb, xg, embeddings, base, selected=None, save=None):
    keep = np.flatnonzero(~(xr.uid.isin(br.uid) | xr.report_group.isin(br.report_group)))
    rows = pd.concat([ar, xr.iloc[keep]], ignore_index=True)
    bank = {k: np.concatenate([a[k], xb[k][keep]]) for k in ("views", "text", "labels")}
    graphs = ga + [xg[i] for i in keep] + gb
    n = len(rows)
    allowed = eligible(rows, rows)
    exact = graph_rewards(graphs)
    with threadpool_limits(limits=3):
        sem = semantic_reward(*concept_bank(graphs, n, embeddings))
        atom = fit_atoms(a["views"], ga, **ATOM).score(b["views"], gb)
        parts = {}
        for i in range(len(KERNEL)) if selected is None else sorted(selected):
            output = None if save is None else save / f"kernel_{i}.npz"
            values, priors = fit_scores(bank, b, exact, sem, allowed, KERNEL[i], save=output)
            parts[i] = components(values, priors, atom, base)
    return parts, exact[n:, n:], len(keep)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    trust = RUN / "entity_semantics" / "atoms.npz"
    seal(OUT / "protocol.json", {
        "manifest": file_hash(CFG.manifest_path), "entity_features": file_hash(trust),
        "model_sources": {p: file_hash(Path(__file__).with_name(p)) for p in
                          ("typed_graph_kernel.py", "entity_cache.py", "pair_utility.py", "graph_atoms.py")},
        "single_view_cache": file_hash(RUN / "single_view/labels.complete.json"),
        "kernel": [list(x) for x in KERNEL], "ranking": [list(x) for x in RANKING],
        "reference": "Metrics follow official exact ER and 13-finding Top-1 scoring.",
        "selection": "Select using TRAIN folds only. Compare fixed exact-only control against the best "
                     "configuration with a semantic report kernel or a soft graph utility. Penalize "
                     "increases in concentration and loss of explicit positive findings.",
    })
    embeddings = load_atoms()
    rows, train = core("train")
    graphs = graph_bank(rows, "train")
    xr, xb, xg = load_extra()
    logs = []
    for fold, (tr, va) in enumerate(train_folds(rows), 1):
        path = OUT / f"fold{fold}.csv"
        if path.exists():
            logs.append(pd.read_csv(path))
            continue
        a, b = take(train, tr), take(train, va)
        ar, br = (rows.iloc[ix].reset_index(drop=True) for ix in (tr, va))
        ga, gb = ([graphs[i] for i in ix] for ix in (tr, va))
        base = score(base_weight(fold, device="cpu"), b["views"], b["text"])
        parts, reference, _ = evidence(a, b, ar, br, ga, gb, xr, xb, xg, embeddings, base)
        allowed = eligible(br, br)
        before = stats(shortlist(base, allowed, 1)[:, 0], br, b["labels"], reference, b["teacher"])[0]
        log = [dict(kernel=-1, setting=-1, fold=fold, **before)]
        for k, f in parts.items():
            for j, config in enumerate(RANKING):
                top = rank(f, config, allowed)
                value = stats(top, br, b["labels"], reference, b["teacher"])[0]
                log.append(dict(kernel=k, setting=j, fold=fold, **value))
        result = pd.DataFrame(log)
        save_table(result, path)
        logs.append(result)
        print(f"Typed graph TRAIN fold {fold}: {len(result)-1} settings", flush=True)
    means = pd.concat(logs).groupby(["kernel", "setting"], as_index=False).mean(numeric_only=True)
    original = means[means.kernel.eq(-1)].iloc[0]
    means["monitor"] = (np.minimum((means.clinical-original.clinical)/.045,
                                   (means.radgraph_er-original.radgraph_er)/.04)
                        - .60*np.maximum(means.concentration-original.concentration, 0)
                        - 1.4*np.maximum(original.pos_keep-means.pos_keep, 0))
    order = means[means.kernel.ge(0)].sort_values(["monitor", "clinical", "radgraph_er"], ascending=False)
    picked = {}
    for entry in order.itertuples(index=False):
        k, j = int(entry.kernel), int(entry.setting)
        semantic_used = KERNEL[k][0] or (RANKING[j][0] and RANKING[j][1] != 1)
        family = "typed_semantic_graph" if semantic_used else "exact_control"
        picked.setdefault(family, [k, j])
    vr, val = core("val")
    vg = graph_bank(vr, "val")
    ix = np.flatnonzero(~(rows.group_id.isin(vr.group_id) | rows.report_group.isin(vr.report_group)))
    seal(OUT / "selection.json", dict(configs=picked, paired_uids=rows.uid.iloc[ix].tolist(),
                                      protocol_sha256=file_hash(OUT / "protocol.json")))
    save_table(means, OUT / "train_means.csv")
    base = score(base_weight(device="cpu"), val["views"], val["text"])
    parts, reference, count = evidence(take(train, ix), val, rows.iloc[ix], vr, [graphs[i] for i in ix],
                                        vg, xr, xb, xg, embeddings, base,
                                        selected={k for k, _ in picked.values()}, save=OUT)
    allowed = eligible(vr, vr)
    log = []
    for name, (k, j) in picked.items():
        top = rank(parts[k], RANKING[j], allowed)
        val_score, pairs, _, _ = stats(top, vr, val["labels"], reference, val["teacher"])
        log.append(dict(method=name, kernel=k, setting=j, extra_studies=count, **val_score))
        save_table(pairs, OUT / f"{name}_val_pairs.csv")
    table = pd.DataFrame(log)
    save_table(table, OUT / "val.csv")
    print(table.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
