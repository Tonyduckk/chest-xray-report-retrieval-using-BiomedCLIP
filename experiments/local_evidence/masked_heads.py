"""Matched paired-only and single-view-augmented retrievers on frozen BiomedCLIP."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from data import (
    RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards, init,
    read, save_table, score, seal, shortlist, stats, train_folds,
)
from graph_atoms import _incidence, er_atoms


OUT = RUN / "masked_heads"
EXTRAS = RUN / "single_view"
ARMS = ("paired_only", "augmented")
CHECKPOINTS = (120, 360, 720)
SEEDS = (42, 137, 731)
GOAL_CLINICAL = 0.50
GOAL_GRAPH = 0.35
GRAPH_WEIGHTS = (0.20, 0.40, 0.65)
CLINICAL_WEIGHTS = (0.0, 0.045, 0.09)
SHORTLISTS = (35, 100, 180)
CENTERS = (0.0, 0.55)
WIDTH = 96
VIEW_DROPOUT = 0.25
BATCH = 80


class MaskedHeads(nn.Module):
    """Apply a shared visual projection with a small view-specific affine term."""

    def __init__(self, graph_prior, finding_prior):
        super().__init__()
        self.shared = nn.Linear(512, WIDTH)
        self.view_scale = nn.Parameter(torch.ones(2, WIDTH))
        self.view_bias = nn.Parameter(torch.zeros(2, WIDTH))
        self.norm = nn.LayerNorm(WIDTH)
        self.graph = nn.Linear(WIDTH, len(graph_prior))
        self.findings = nn.Linear(WIDTH, finding_prior.numel())
        self.register_buffer("graph_prior", graph_prior)
        self.register_buffer("finding_prior", finding_prior)
        for head in (self.graph, self.findings):
            nn.init.normal_(head.weight, std=0.002)
            nn.init.zeros_(head.bias)

    def forward(self, views, mask):
        per_view = self.shared(views) * self.view_scale + self.view_bias
        per_view = F.gelu(self.norm(per_view))
        pooled = (per_view * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        graph_logits = self.graph(pooled) + self.graph_prior.logit()
        finding_logits = self.findings(pooled).reshape(len(views), 13, 4) + self.finding_prior.log()
        return graph_logits, finding_logits


def load_extras():
    files = {name: EXTRAS / filename for name, filename in {
        "manifest": "manifest.csv", "feature": "train.npz", "label": "labels.npz",
        "annotation": "radgraph.json",
    }.items()}
    fingerprints = {name + "_sha256": file_hash(path) for name, path in files.items()}
    feature_seal = read(EXTRAS / "complete.json")
    label_seal = read(EXTRAS / "labels.complete.json")
    for marker in (feature_seal, label_seal):
        for key in ("manifest_sha256", "feature_sha256"):
            if marker[key] != fingerprints[key]:
                raise ValueError(f"Single-view {key} changed")
    for fingerprint_key, marker_key in (("label_sha256", "labels_sha256"), ("annotation_sha256", "annotation_sha256")):
        if fingerprints[fingerprint_key] != label_seal[marker_key]:
            raise ValueError(f"Single-view {marker_key} changed")
    rows = pd.read_csv(files["manifest"], dtype={"uid": str}, keep_default_na=False)
    if set(rows.split) != {"train"}:
        raise ValueError("Single-view augmentation requires TRAIN rows")
    with np.load(files["feature"], allow_pickle=False) as data:
        view_uids = data["uids"].tolist()
        views, mask = data["global_images"], data["view_mask"]
    with np.load(files["label"], allow_pickle=False) as data:
        label_uids, label_hashes = data["uids"].tolist(), data["report_hashes"].tolist()
        labels = data["chexbert"]
    graph = read(files["annotation"])
    uids = rows.uid.tolist()
    hashes = [sha256(report.encode("utf8")).hexdigest() for report in rows.report]
    if uids != view_uids or uids != label_uids or uids != graph["uids"]:
        raise ValueError("Single-view studies are misaligned")
    if hashes != label_hashes or hashes != graph["report_hashes"]:
        raise ValueError("Single-view reports are misaligned")
    mask_expected = np.column_stack((rows.projection.eq("frontal"), rows.projection.eq("lateral")))
    if not np.array_equal(mask, mask_expected) or not np.all(mask.sum(1) == 1):
        raise ValueError("Invalid single-view masks")
    if labels.shape != (len(rows), 13) or not np.isin(labels, range(4)).all():
        raise ValueError("Invalid single-view labels")
    graphs = [graph["annotations"][key] for key in hashes]
    return rows, views, mask, labels, graphs, fingerprints


def exclude_holdout(extras, held):
    hashes = set(held.frontal_hash) | set(held.lateral_hash)
    return np.flatnonzero(
        ~extras.uid.isin(held.uid) & ~extras.report_group.isin(held.report_group)
        & ~extras.image_hash.isin(hashes)
    )


def vocabulary(graphs):
    counts = Counter(atom for graph in graphs for atom in er_atoms(graph))
    return {atom: i for i, atom in enumerate(sorted(a for a, n in counts.items() if n >= 5))}


def tensor_inputs(views, masks, labels, graphs, vocab, device):
    signature, sizes = _incidence(graphs, vocab)
    graph = signature.toarray()
    unknown = float(np.mean(sizes - graph.sum(1)))
    return (
        torch.as_tensor(views, dtype=torch.float32, device=device),
        torch.as_tensor(masks, dtype=torch.bool, device=device),
        torch.as_tensor(labels, dtype=torch.long, device=device),
        torch.as_tensor(graph, dtype=torch.float32, device=device),
        unknown,
    )


def fit(training, evaluation, steps, seed):
    views, mask, findings, graph, unknown = training
    device = views.device
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed + 1)
    dropout_rng = torch.Generator(device=device).manual_seed(seed + 2)
    graph_prior = ((graph.sum(0) + 0.5) / (len(graph) + 1)).clamp(0.001, 0.999)
    counts = F.one_hot(findings, num_classes=4).sum(0)
    finding_prior = (counts + 0.5) / (len(findings) + 2)
    model = MaskedHeads(graph_prior, finding_prior).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    graph_weights = graph_prior.pow(-0.15)
    graph_weights /= graph_weights.mean()
    clinical_weights = finding_prior.pow(-0.15)
    clinical_weights /= (clinical_weights * finding_prior).sum(1, keepdim=True)
    checkpoint_steps = set(steps)
    for step in range(1, max(steps) + 1):
        batch = torch.randint(len(views), (BATCH,), generator=rng, device=device)
        mask_batch = mask[batch]
        draw = torch.rand(BATCH, generator=dropout_rng, device=device)
        can_drop = mask_batch.all(1) & (draw < VIEW_DROPOUT)
        mask_batch[:, 0] &= ~(can_drop & (draw < VIEW_DROPOUT / 2))
        mask_batch[:, 1] &= ~(can_drop & (draw >= VIEW_DROPOUT / 2))
        graph_logits, clinical_logits = model(views[batch], mask_batch)
        graph_loss = F.binary_cross_entropy_with_logits(graph_logits, graph[batch], weight=graph_weights)
        observed = findings[batch].unsqueeze(-1)
        weights = clinical_weights.expand(BATCH, -1, -1).gather(-1, observed).squeeze(-1)
        clinical_loss = -clinical_logits.log_softmax(-1).gather(-1, observed).squeeze(-1)
        loss = graph_loss + 0.4 * (clinical_loss * weights).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in checkpoint_steps:
            with torch.inference_mode():
                graph_logits, clinical_logits = model(*evaluation)
                predictions = (
                    graph_logits.sigmoid().cpu().numpy(), clinical_logits.softmax(-1).cpu().numpy(),
                    model.graph_prior.cpu().numpy(), model.finding_prior.cpu().numpy(), unknown,
                )
            yield step, predictions, model


def corrections(predictions, candidate, indices, sizes, labels):
    graph, findings, graph_prior, finding_prior, unknown = predictions
    denominator = graph.sum(1, keepdims=True) + unknown + sizes[indices]
    overlap = (candidate @ graph.T).T[np.arange(len(indices))[:, None], indices]
    expected = np.divide(2 * overlap, denominator, out=np.zeros_like(overlap), where=denominator > 0)
    prior_overlap = (candidate @ graph_prior)[indices]
    prior_denominator = graph_prior.sum() + unknown + sizes[indices]
    prior_expected = np.divide(2 * prior_overlap, prior_denominator, out=np.zeros_like(prior_overlap), where=prior_denominator > 0)
    positive, negative = labels == 1, labels == 2
    positive = positive.astype(np.float32)
    negative = negative.astype(np.float32)
    positive_value = positive - 1.25 * negative
    negative_value = negative - positive
    projected_positive = (findings[:, :, 1] - 0.55 * finding_prior[:, 1]) @ positive_value.T
    projected_negative = (findings[:, :, 2] - 0.55 * finding_prior[:, 2]) @ negative_value.T
    summed_positive = findings[:, :, 1].sum(1, keepdims=True).clip(0.5)
    summed_negative = findings[:, :, 2].sum(1, keepdims=True).clip(0.5)
    clinical = projected_positive / summed_positive + 0.65 * projected_negative / summed_negative
    return expected, prior_expected, clinical[np.arange(len(indices))[:, None], indices]


def make_targets(weight, split, graphs):
    rows, data = split
    scores = score(weight, data["views"], data["text"])
    allowed = eligible(rows, rows)
    if np.min(allowed.sum(1)) < max(SHORTLISTS):
        raise ValueError("Not enough eligible reports for the fixed shortlist")
    indices = shortlist(scores, allowed, max(SHORTLISTS))
    metrics = (rows, data["labels"], graph_rewards(graphs), data["teacher"])
    baseline = stats(indices[:, 0], *metrics)[0]
    return metrics, indices, scores[np.arange(len(rows))[:, None], indices], baseline


def ranked_records(predictions, targets, vocab, graphs, settings):
    metrics, indices, scores, _ = targets
    candidate, sizes = _incidence(graphs, vocab)
    expected, prior, clinical = corrections(predictions, candidate, indices, sizes, metrics[1])
    for graph_weight, clinical_weight, k, center in settings:
        corrected = scores + graph_weight * (expected - center * prior) + clinical_weight * clinical
        top = indices[np.arange(len(indices)), corrected[:, :k].argmax(1)]
        result, pairs, _, _ = stats(top, *metrics)
        yield dict(graph_weight=graph_weight, clinical_weight=clinical_weight, k=k, center=center, **result), pairs


def experiment(device, val_seeds):
    init()
    rows, data = core("train")
    graphs = graph_bank(rows, "train")
    extra_rows, extra_views, extra_mask, extra_labels, extra_graphs, fingerprints = load_extras()
    if set(rows.uid) & set(extra_rows.uid):
        raise ValueError("Added TRAIN studies overlap the paired TRAIN UIDs")
    seal(OUT / "protocol.json", {
        "code_sha256": file_hash(__file__), "extras": fingerprints,
        "steps": list(CHECKPOINTS), "seeds": list(SEEDS[:val_seeds]),
        "width": WIDTH, "view_dropout": VIEW_DROPOUT, "batch": BATCH,
        "graph_weights": list(GRAPH_WEIGHTS), "clinical_weights": list(CLINICAL_WEIGHTS),
        "shortlists": list(SHORTLISTS), "centers": list(CENTERS),
        "selection": "Common setting for both arms by mean normalized joint gains over Fold Final D",
        "decision": "Same locked setting on VAL. Goals evaluated jointly at 0.50 clinical and 0.35 RadGraph ER. Report concentration and contradiction directions.",
        "candidate_source": "Same split, leave-group-out and text deduplicated relative to each query. Added single-view studies provide supervision only.",
        "test_read": False,
    })

    def make_training(paired, extras, vocab):
        paired_views = data["views"][paired]
        paired_mask = np.ones(paired_views.shape[:2], bool)
        return tensor_inputs(
            np.concatenate((paired_views, extra_views[extras])),
            np.concatenate((paired_mask, extra_mask[extras])),
            np.concatenate((data["labels"][paired], extra_labels[extras])),
            [graphs[i] for i in paired] + [extra_graphs[i] for i in extras], vocab, device,
        )

    def evaluation_tensors(split):
        views = torch.as_tensor(split["views"], dtype=torch.float32, device=device)
        return views, torch.ones(views.shape[:2], dtype=torch.bool, device=device)

    settings = list(product(GRAPH_WEIGHTS, CLINICAL_WEIGHTS, SHORTLISTS, CENTERS))
    inner, baselines = [], []
    none = np.empty(0, dtype=int)
    for fold, (paired, held) in enumerate(train_folds(rows), 1):
        fold_rows = rows.iloc[held].reset_index(drop=True)
        fold_data = {key: value[held] for key, value in data.items()}
        fold_graphs = [graphs[i] for i in held]
        extras = exclude_holdout(extra_rows, fold_rows)
        vocab = vocabulary(graphs[i] for i in paired)
        targets = make_targets(base_weight(fold, device), (fold_rows, fold_data), fold_graphs)
        baselines.append(dict(fold=fold, **targets[-1]))
        for arm, arm_extras in zip(ARMS, (none, extras)):
            training = make_training(paired, arm_extras, vocab)
            evaluation = evaluation_tensors(fold_data)
            for step, predictions, _ in fit(training, evaluation, CHECKPOINTS, SEEDS[0]):
                print(f"Fold {fold} {arm} {step} updates, {len(paired)} paired + {len(arm_extras)} single", flush=True)
                for record, _ in ranked_records(predictions, targets, vocab, fold_graphs, settings):
                    record.update(
                        fold=fold, arm=arm, step=step, extras=len(arm_extras), atoms=len(vocab),
                        clinical_gain=record["clinical"] - targets[-1]["clinical"],
                        graph_gain=record["radgraph_er"] - targets[-1]["radgraph_er"],
                    )
                    inner.append(record)
        save_table(pd.DataFrame(inner), OUT / "inner_folds.csv")
    save_table(pd.DataFrame(baselines), OUT / "inner_baselines.csv")
    selection_keys = ["step", "graph_weight", "clinical_weight", "k", "center"]
    averaged = pd.DataFrame(inner).groupby(selection_keys, as_index=False).mean(numeric_only=True)
    # A clinical point and a RadGraph point are each measured against the gap left by Final D.
    averaged["joint_gain"] = np.minimum(averaged.clinical_gain / 0.045, averaged.graph_gain / 0.04)
    averaged = averaged.sort_values(["joint_gain", "concentration", "step"], ascending=[False, True, True])
    save_table(averaged, OUT / "inner_means.csv")
    selected = averaged.iloc[0]
    step = int(selected.step)
    setting = (float(selected.graph_weight), float(selected.clinical_weight), int(selected.k), float(selected.center))
    seal(OUT / "selection.json", {
        "steps": step, "graph_weight": setting[0], "clinical_weight": setting[1],
        "k": setting[2], "center": setting[3], "joint_gain": float(selected.joint_gain),
    })
    print(f"Locked at {step} updates; weights and shortlist {setting}", flush=True)

    val = core("val")
    val_graphs = graph_bank(val[0], "val")
    targets = make_targets(base_weight(device=device), val, val_graphs)
    evaluation = evaluation_tensors(val[1])
    vocab = vocabulary(graphs)
    outer = [dict(arm="final_d", seed=0, **targets[-1])]
    for arm, extras in zip(ARMS, (none, np.arange(len(extra_rows)))):
        training = make_training(np.arange(len(rows)), extras, vocab)
        for seed in SEEDS[:val_seeds]:
            _, predictions, model = next(fit(training, evaluation, (step,), seed))
            record, pairs = next(ranked_records(predictions, targets, vocab, val_graphs, [setting]))
            outer.append(dict(arm=arm, seed=seed, **record))
            pd.DataFrame(outer).to_csv(OUT / "val_seeds.csv", index=False)
            save_table(pairs, OUT / f"val_{arm}_{seed}.csv")
            torch.save({"state_dict": model.state_dict(), "vocabulary": vocab, "unknown_atoms": training[-1],
                        "setting": setting}, OUT / f"{arm}_{seed}.pt")
            print(f"VAL {arm} {seed}: {record['clinical']:.4f} clinical, {record['radgraph_er']:.4f} RadGraph", flush=True)
    report = pd.DataFrame(outer).groupby("arm", as_index=False).mean(numeric_only=True).drop(columns="seed")
    report["meets_targets"] = (report.clinical >= GOAL_CLINICAL) & (report.radgraph_er >= GOAL_GRAPH)
    save_table(report, OUT / "val_means.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--val-seeds", type=int, choices=range(1, len(SEEDS) + 1), default=len(SEEDS))
    args = parser.parse_args()
    with threadpool_limits(3):
        experiment(args.device, args.val_seeds)
