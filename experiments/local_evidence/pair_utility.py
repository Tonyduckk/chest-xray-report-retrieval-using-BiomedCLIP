"""Learn report-pair utility directly from frozen BiomedCLIP images and reports."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits

from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  save_table, score, seal, shortlist, stats, train_folds)


IMAGE_KERNELS = (None, 0.075)
PENALTIES = ((0.035, 0.045), (0.12, 0.10), (0.32, 0.24))
SCORE_WEIGHTS = tuple(product((0.45, 0.90, 1.35), (0.30, 0.65, 1.0), (0.0, 0.65, 1.3)))
CONFIGS = list(product(range(len(IMAGE_KERNELS)), range(len(PENALTIES)), range(len(SCORE_WEIGHTS))))


def image_kernel(left, right, width):
    # Each view has unit embeddings. An all-zero missing view contributes no evidence.
    norms_a = (np.linalg.norm(left, axis=2) > 0).astype(np.float32)
    norms_b = (np.linalg.norm(right, axis=2) > 0).astype(np.float32)
    similarity = np.zeros((len(left), len(right)), dtype=np.float32)
    for view in range(2):
        cosine = np.clip(left[:, view] @ right[:, view].T, -1.0, 1.0)
        if width is not None:
            cosine = 0.40 * cosine + 0.60 * np.exp((cosine - 1) / width)
        similarity += cosine * norms_a[:, view, None] * norms_b[None, :, view]
    return similarity / np.sqrt(norms_a.sum(1)[:, None] * norms_b.sum(1)[None, :])


def text_kernel(left, right, graph):
    cosine = np.clip(left["text"] @ right["text"].T, -1.0, 1.0)
    # Share statistical strength across nearby texts and reports with overlapping clinical structure.
    structure = sum((left["labels"] == state).astype(np.float32)
                    @ (right["labels"] == state).astype(np.float32).T
                    for state in (1, 2, 3)) / left["labels"].shape[1]
    return 0.25 * cosine + 0.20 * np.exp((cosine - 1) / 0.10) + 0.40 * graph + 0.15 * structure


def factor(kernel, penalty):
    regularized = kernel.copy()
    regularized.flat[:: len(regularized) + 1] += penalty
    return cho_factor(regularized, lower=True, overwrite_a=True, check_finite=False)


def targets(labels, graph, allowed):
    pos = (labels == 1).astype(np.float32)
    neg = (labels == 2).astype(np.float32)
    signed = pos - neg
    # The separate targets expose the tradeoff between preserving pos and explicit neg.
    positive = pos @ signed.T / pos.sum(1).mean()
    negative = neg @ -signed.T / neg.sum(1).mean()
    mask = allowed.astype(np.float32)
    priors = np.stack([(mask * values).sum(0) / mask.sum(0) for values in (graph, positive, negative)])
    values = [np.where(allowed, v - prior, 0.0) for v, prior in zip((graph, positive, negative), priors, strict=True)]
    return values, priors


def learn_partition(a, b, aa, ab, allowed, selected=None, save=None):
    fit_text = text_kernel(a, a, aa)
    query_text = text_kernel(a, b, ab)
    values, priors = targets(a["labels"], aa, allowed)
    configs = CONFIGS if selected is None else [CONFIGS[i] for i in sorted(selected)]
    outputs = {}
    with threadpool_limits(limits=4):
        for ik in sorted({i for i, _, _ in configs}):
            width = IMAGE_KERNELS[ik]
            fit_image = image_kernel(a["views"], a["views"], width)
            query_image = image_kernel(a["views"], b["views"], width)
            for ip in sorted({p for i, p, _ in configs if i == ik}):
                px, pt = PENALTIES[ip]
                image_factor = factor(fit_image, px)
                report_factor = factor(fit_text, pt)
                left = cho_solve(image_factor, query_image, check_finite=False).T
                right = cho_solve(report_factor, query_text, check_finite=False)
                scores = [left @ value @ right for value in values]
                projection = priors @ right
                outputs[ik, ip] = scores, projection
                if save is not None:
                    # The sealed package can be queried without re-fitting or reading outcome scores.
                    coeff = [cho_solve(report_factor, cho_solve(image_factor, value,
                                check_finite=False).T, check_finite=False).T for value in values]
                    prior_weights = cho_solve(report_factor, priors.T, check_finite=False).T
                    np.savez_compressed(save / f"coefficients_{ik}_{ip}.npz", coefficient=np.stack(coeff),
                                        prior_weights=prior_weights)
    return outputs


def candidate_scores(scores, prior, baseline, settings):
    pos_weight, prior_weight, base_weight = settings
    graph, positive, negative = scores
    graph_prior, pos_prior, neg_prior = prior
    clinical = pos_weight * positive + 0.40 * negative
    prior_term = graph_prior + pos_weight * pos_prior + 0.40 * neg_prior
    return graph + clinical + prior_weight * prior_term[None, :] + base_weight * baseline


def evaluate(learned, ref, baseline, allowed, rows, bank, configs):
    records, pairs = [], {}
    for i in configs:
        kernel, penalty, weighting = CONFIGS[i]
        scores, prior = learned[kernel, penalty]
        candidates = candidate_scores(scores, prior, baseline, SCORE_WEIGHTS[weighting])
        top = shortlist(candidates, allowed, 1)[:, 0]
        metrics, pair, _, _ = stats(top, rows, bank["labels"], ref, bank["teacher"])
        records.append(dict(id=i, **metrics))
        pairs[i] = pair
    return records, pairs


def take(bank, indices):
    return {key: value[indices] for key, value in bank.items()}


def run():
    out = RUN / "pair_utility"
    out.mkdir(exist_ok=True)
    seal(out / "protocol.json", {
        "manifest": file_hash(CFG.manifest_path),
        "source": {p: file_hash(Path(__file__).with_name(p)) for p in ("pair_utility.py", "data.py")},
        "image_kernels": list(IMAGE_KERNELS), "penalties": [list(p) for p in PENALTIES],
        "score_weights": [list(s) for s in SCORE_WEIGHTS],
        "selection": "Use grouped TRAIN folds only. Choose one config with zero original D contribution "
                     "and one hybrid. Maximize weaker clinical and ER gain minus penalties for "
                     "concentration increases and positive preservation losses.",
        "validation": "For each frozen winner, refit on TRAIN after excluding groups that overlap "
                      "with VAL by study or normalized text. Use the original Top-1 filter.",
        "targets": "Direct paired RadGraph ER, positive net preservation, and negative net preservation. "
                   "Within-TRAIN same-group/same-text pairs get zero centered utility.",
    })
    rows, bank = core("train")
    graphs = graph_bank(rows, "train")
    graph = graph_rewards(graphs)
    records = []
    for fold, (tr, va) in enumerate(train_folds(rows), 1):
        path = out / f"fold{fold}.csv"
        if path.exists():
            records.append(pd.read_csv(path))
            continue
        train_rows, held_rows = rows.iloc[tr].reset_index(drop=True), rows.iloc[va].reset_index(drop=True)
        train, held = take(bank, tr), take(bank, va)
        base = score(base_weight(fold, device="cpu"), held["views"], held["text"])
        allowed = eligible(held_rows, held_rows)
        learned = learn_partition(train, held, graph[np.ix_(tr, tr)], graph[np.ix_(tr, va)],
                                  eligible(train_rows, train_rows))
        ref = graph[np.ix_(va, va)]
        original = stats(shortlist(base, allowed, 1)[:, 0], held_rows, held["labels"], ref, held["teacher"])[0]
        evaluated, _ = evaluate(learned, ref, base, allowed, held_rows, held, range(len(CONFIGS)))
        result = pd.DataFrame([dict(id=-1, **original)] + evaluated)
        save_table(result, path)
        records.append(result)
        print(f"Pair utility TRAIN fold {fold}: {len(CONFIGS)} configurations", flush=True)
    means = pd.concat(records).groupby("id").mean()
    baseline = means.loc[-1]
    means["joint_gain"] = (
        np.minimum((means["clinical"] - baseline.clinical) / 0.045,
                   (means["radgraph_er"] - baseline.radgraph_er) / 0.04)
        - np.maximum(means["concentration"] - baseline.concentration, 0) * 0.65
        - np.maximum(baseline.pos_keep - means["pos_keep"], 0) * 1.5
    )
    ranked = means.drop(index=-1).sort_values(["joint_gain", "clinical", "concentration"],
                                              ascending=[False, False, True])
    chosen = {
        name: next(int(i) for i in ranked.index if bool(SCORE_WEIGHTS[CONFIGS[i][2]][2]) == hybrid)
        for name, hybrid in (("direct_utility", False), ("direct_utility_plus_D", True))
    }
    val_rows, val = core("val")
    val_graphs = graph_bank(val_rows, "val")
    allowed = eligible(val_rows, val_rows)
    kept = np.flatnonzero(~(rows.group_id.isin(val_rows.group_id) | rows.report_group.isin(val_rows.report_group)))
    sealed = dict(chosen=chosen, train_uid=rows.uid.iloc[kept].tolist(), protocol_sha256=file_hash(out / "protocol.json"))
    seal(out / "selection.json", sealed)
    save_table(means.reset_index(), out / "inner_means.csv")
    train = take(bank, kept)
    train_rows = rows.iloc[kept].reset_index(drop=True)
    reward = graph_rewards([graphs[i] for i in kept] + val_graphs)
    n = len(kept)
    base = score(base_weight(device="cpu"), val["views"], val["text"])
    learned = learn_partition(train, val, reward[:n, :n], reward[:n, n:], eligible(train_rows, train_rows),
                              selected=set(chosen.values()), save=out)
    result, pairs = evaluate(learned, reward[n:, n:], base, allowed, val_rows, val, chosen.values())
    for name, i in chosen.items():
        save_table(pairs[i], out / f"{name}_val_pairs.csv")
    names = {value: key for key, value in chosen.items()}
    table = pd.DataFrame(result)
    table.insert(0, "method", table.id.map(names))
    save_table(table, out / "val.csv")
    print(table.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
