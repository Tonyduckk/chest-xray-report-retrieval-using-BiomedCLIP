"""Learn a shared neighbor space for paired and single-view chest radiographs."""
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards, read,
                  save_table, score, seal, shortlist, stats, train_folds)
from single_view_labels import GRAPHS, LABELS, MARKER, OUT, verified_inputs, verify_outputs
from supervised_neighbors import evaluate, polarity_target, unit
from utility_calibration import exclude_overlaps


FAMILIES = {"paired_masked": (False, False), "extra_fit": (True, False), "extra_fit_bank": (True, True)}
DROPOUT = (0.12, 0.34)
STEPS = (90, 230)
OPTIONS = tuple(product(product(DROPOUT, STEPS), product((35, 115), (0.045, 0.085)),
                        product((0.0, 1.0), (0.25, 0.50), (0.065, 0.15, 0.28))))


class ViewMetric(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList(nn.Linear(128, 96, bias=False) for _ in range(2))

    def forward(self, vectors, mask):
        views = torch.stack([F.normalize(layer(vectors[:, i]), dim=1)
                             for i, layer in enumerate(self.branches)], dim=1)
        return F.normalize((views * mask[:, :, None]).sum(dim=1), dim=1)


def load_extras():
    rows, audit = verified_inputs()
    hashes = [sha256(t.encode("utf8")).hexdigest() for t in rows.report]
    identity = {key: audit[key] for key in ("split", "manifest_sha256", "feature_sha256")}
    if not verify_outputs(rows.uid.tolist(), hashes, identity):
        raise ValueError("Audited SINGLE-VIEW TRAIN labels have not completed")
    with np.load(OUT / "train.npz", allow_pickle=False) as source:
        views, mask = source["global_images"], source["view_mask"]
    with np.load(LABELS, allow_pickle=False) as source:
        labels = source["chexbert"]
    graphs = read(GRAPHS)["annotations"]
    rows["group_id"] = rows.uid
    return rows, dict(views=views, mask=mask, labels=labels), [graphs[i] for i in hashes]


def remove_held(extras, held):
    keep = ~(extras.uid.isin(held.uid) | extras.group_id.isin(held.group_id)
             | extras.report_group.isin(held.report_group)
             | extras.image_hash.isin(set(held.frontal_hash) | set(held.lateral_hash)))
    return np.flatnonzero(keep.to_numpy())


def with_extra(rows, bank, graphs, extras, extra_bank, extra_graphs, held):
    keep = remove_held(extras, held)
    ex = extras.iloc[keep].reset_index(drop=True)
    # Keep visual identifiers explicit for positive-pair masking.
    for name in ("frontal", "lateral"):
        ex[f"{name}_hash"] = ex.image_hash.where(ex.projection.eq(name), "")
    return (pd.concat([rows, ex], ignore_index=True),
            {key: np.concatenate((bank[key], extra_bank[key][keep])) for key in ("views", "mask", "labels")},
            graphs + [extra_graphs[i] for i in keep])


def report_and_pixel_distinct(rows):
    allowed = eligible(rows, rows)
    for a, b in product(("frontal_hash", "lateral_hash"), repeat=2):
        x, y = rows[a].to_numpy(), rows[b].to_numpy()
        allowed &= (x[:, None] == "") | (x[:, None] != y[None, :])
    return allowed


def embed(pca, bank):
    output = np.zeros((len(bank["labels"]), 2, 128), dtype=np.float32)
    for view, transform in enumerate(pca):
        present = bank["mask"][:, view]
        output[present, view] = unit(transform.transform(bank["views"][present, view]))
    return torch.from_numpy(output), torch.from_numpy(bank["mask"])


def view_dropout(mask, rate, rng):
    keep = mask.clone()
    drop = torch.where(mask.all(dim=1) & (torch.rand(len(mask), generator=rng) < rate))[0]
    keep[drop, torch.randint(2, (len(drop),), generator=rng)] = False
    return keep


def fit_representations(train, query, legal, exact_graph):
    pca = [PCA(n_components=128, svd_solver="randomized", random_state=42)
           .fit(train["views"][train["mask"][:, i], i]) for i in range(2)]
    x, mask = embed(pca, train)
    q, qmask = embed(pca, query)
    labels = train["labels"]
    target = torch.from_numpy(polarity_target(labels) + 1.4 * exact_graph)
    legal = torch.from_numpy(legal)
    has_positive = (labels == 1).any(axis=1)
    pools = [torch.from_numpy(np.flatnonzero(has_positive == flag)) for flag in (True, False)]
    similarity, weights, histories = {}, {}, {}
    for rate in DROPOUT:
        torch.manual_seed(442)
        sampler = torch.Generator().manual_seed(517)
        dropout = torch.Generator().manual_seed(848)
        head = ViewMetric()
        optim = torch.optim.AdamW(head.parameters(), lr=0.0020, weight_decay=0.02)
        loss_history = []
        for step in range(1, max(STEPS) + 1):
            a = torch.cat([p[torch.randint(len(p), (40,), generator=sampler)] for p in pools])
            b = torch.randperm(len(x), generator=sampler)[:384]
            allowed = legal[a[:, None], b]
            desired = (target[a[:, None], b] / 0.23).masked_fill(~allowed, -1e4).softmax(dim=1)
            a_z = head(x[a], view_dropout(mask[a], rate, dropout))
            b_z = head(x[b], view_dropout(mask[b], rate, dropout))
            logits = (a_z @ b_z.T / 0.095).masked_fill(~allowed, -1e4).log_softmax(dim=1)
            loss = -(desired * logits).sum(dim=1).mean()
            with torch.no_grad():
                complete = head(x[a], mask[a])
            loss = loss + 0.08 * (1 - F.cosine_similarity(a_z, complete)).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            loss_history.append(float(loss.detach()))
            if step in STEPS:
                with torch.no_grad():
                    similarity[rate, step] = (head(q, qmask) @ head(x, mask).T).numpy()
                weights[rate, step] = {k: v.detach().clone() for k, v in head.state_dict().items()}
        histories[str(rate)] = [np.mean(loss_history[:15]), np.mean(loss_history[-15:])]
    return similarity, weights, pca, histories


def run_partition(train_rows, train, train_graphs, query_rows, query, query_graphs, extras, weights, settings):
    train = {**train, "mask": np.ones((len(train_rows), 2), dtype=bool)}
    query = {**query, "mask": np.ones((len(query_rows), 2), dtype=bool)}
    full_rows, full, all_graphs = with_extra(train_rows, train, train_graphs, *extras, query_rows)
    n_pair, n_all = len(train_rows), len(full_rows)
    true = graph_rewards(all_graphs + query_graphs)
    reference = true[n_all:, n_all:]
    base = score(weights, query["views"], query["text"])
    first = shortlist(base, eligible(query_rows, query_rows), 1)[:, 0]
    baseline = stats(first, query_rows, query["labels"], reference, query["teacher"])[0]
    result = [("Final_D", -1, baseline, first)]
    models, losses = {}, {}
    for augmented, fit_rows, inputs in ((False, train_rows, train), (True, full_rows, full)):
        families = [(name, extra_bank) for name, (extra_fit, extra_bank) in FAMILIES.items()
                    if extra_fit == augmented and name in settings]
        if not families:
            continue
        train_size = len(fit_rows)
        similarity, head, pca, histories = fit_representations(
            inputs, query, report_and_pixel_distinct(fit_rows), true[:train_size, :train_size])
        models[str(augmented)] = dict(
            uids=fit_rows.uid.tolist(), weights=head,
            pca=[dict(mean=torch.from_numpy(p.mean_), components=torch.from_numpy(p.components_)) for p in pca],
        )
        losses[str(augmented)] = histories
        for name, bigger in families:
            count = n_all if bigger else n_pair
            use = full if bigger else train
            sim = {key: value[:, :count] for key, value in similarity.items()}
            for i, val, top in evaluate(settings[name], use, query, query_rows, true[:count, n_all:],
                                        reference, base, sim):
                result.append((name, i, val, top))
    return result, models, reference, losses


def run():
    torch.set_num_threads(2)
    out = RUN.parent / "masked_neighbors_20261201"
    out.mkdir(exist_ok=True)
    protocols = {name: file_hash(Path(__file__).with_name(name)) for name in
                 ("masked_neighbors.py", "supervised_neighbors.py", "single_view_labels.py")}
    choices = list(enumerate(OPTIONS))
    seal(out / "protocol.json", dict(
        sources=protocols, manifest=file_hash(CFG.manifest_path), single_views_label_audit=file_hash(MARKER),
        feature_audit=file_hash(OUT / "complete.json"), families={k: list(v) for k, v in FAMILIES.items()},
        options=[[list(x) for x in option] for option in OPTIONS], clinical_goal=0.50, radgraph_goal=0.35,
        training="TRAIN-only masked frontal/lateral projections, balanced positive anchor sampling, cosine "
                 "cross-entropy over eligible image pairs; supervised target contains exact ER plus polarity agreement.",
        selection="Weaker normalized metric gain across TRAIN folds; penalize increases in modal share and worsening "
                  "positive preservation. Pick independently per family before VAL."))
    extra = load_extras()
    rows, bank = core("train")
    graphs = graph_bank(rows, "train")
    frames = []
    for fold, (a, b) in enumerate(train_folds(rows), 1):
        path = out / f"fold{fold}.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
            continue
        tr, qr = [rows.iloc[x].reset_index(drop=True) for x in (a, b)]
        train, query = ({k: v[ix] for k, v in bank.items()} for ix in (a, b))
        ga, gb = ([graphs[i] for i in x] for x in (a, b))
        with threadpool_limits(limits=2):
            metrics, _, _, losses = run_partition(tr, train, ga, qr, query, gb, extra,
                                                  base_weight(fold, device="cpu"), dict.fromkeys(FAMILIES, choices))
        table = pd.DataFrame([dict(family=name, id=i, fold=fold, **v) for name, i, v, _ in metrics])
        save_table(table, path)
        frames.append(table)
        print(f"Masked metric TRAIN {fold}: {len(metrics)} configurations, losses {losses}", flush=True)
    averages = pd.concat(frames, ignore_index=True).groupby(["family", "id"]).mean(numeric_only=True)
    start = averages.loc[("Final_D", -1)]
    averages["criterion"] = (np.minimum((averages.clinical - start.clinical) / 0.045,
                                        (averages.radgraph_er - start.radgraph_er) / 0.04)
                             - 1.6 * np.maximum(averages.concentration - 0.34, 0)
                             - 8.0 * np.maximum(start.pos_keep - averages.pos_keep, 0))
    winners = {name: int(averages.loc[name].criterion.idxmax()) for name in FAMILIES}
    seal(out / "selection.json", dict(winners=winners, protocol_sha256=file_hash(out / "protocol.json")))
    save_table(averages.reset_index(), out / "inner_means.csv")
    vr, val = core("val")
    gb = graph_bank(vr, "val")
    valid_fit = exclude_overlaps(rows, vr)
    tr = rows.iloc[valid_fit].reset_index(drop=True)
    fit = {k: v[valid_fit] for k, v in bank.items()}
    ga = [graphs[i] for i in valid_fit]
    with threadpool_limits(limits=2):
        metrics, model, reference, losses = run_partition(
            tr, fit, ga, vr, val, gb, extra, base_weight(device="cpu"),
            {name: [choices[i]] for name, i in winners.items()})
    chosen = {name: OPTIONS[i] for name, i in winners.items()}
    torch.save(dict(fits=model, paired_neighbor_uids=tr.uid.tolist(), options=chosen, families=FAMILIES), out / "metric.pt")
    results = []
    for name, i, values, top in metrics:
        pair_metrics, pairs, _, _ = stats(top, vr, val["labels"], reference, val["teacher"])
        results.append(dict(method=name, id=i, **{**values, **pair_metrics}))
        save_table(pairs, out / f"{name}_val_pairs.csv")
    table = pd.DataFrame(results)
    save_table(table, out / "val.csv")
    print(f"Masked metric full TRAIN losses {losses}\n{table.round(5).to_string(index=False)}", flush=True)


if __name__ == "__main__":
    run()
