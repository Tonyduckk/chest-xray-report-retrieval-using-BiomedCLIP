"""Align both BiomedCLIP embedding spaces with report graphs and polarity."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  save_table, seal, shortlist, stats, train_folds)
from report_prototypes import report_relations
from utility_calibration import exclude_overlaps


# Text training, report geometry weight, directed margin weight, shared whitening.
RECIPES = {
    "image_projection": (False, 0.0, 0.0, False),
    "dual_projection": (True, 0.0, 0.0, False),
    "clinical_geometry": (True, 0.30, 0.12, False),
    "clinical_geometry_whitened": (True, 0.30, 0.12, True),
}
STEPS = (95, 260)
RANK = (0.45, 0.75, 1.0)
SETTINGS = tuple(product(RECIPES, STEPS, RANK))


class ResidualProjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(512, 64, bias=False)
        self.decoder = nn.Linear(64, 512, bias=False)
        nn.init.zeros_(self.decoder.weight)

    def forward(self, x):
        return F.normalize(x + self.decoder(F.gelu(7 * self.encoder(x))), dim=1)


def base_embeddings(weight, bank):
    image = torch.as_tensor(bank["views"]).mean(dim=1)
    return F.normalize(F.linear(F.normalize(image, dim=1), weight), dim=1), torch.as_tensor(bank["text"])


def common_whitening(data):
    mean = [x.mean(0) for x in data]
    centered = [x - center for x, center in zip(data, mean, strict=True)]
    gram = sum(x.T @ x for x in centered) / (len(centered) * len(centered[0]))
    eigenvalues, basis = torch.linalg.eigh(gram)
    scale = (eigenvalues.clamp_min(0) + 0.065 * eigenvalues.max()) ** -0.22
    transform = (basis * scale) @ basis.T
    return mean, transform


def transform_features(data, mean, transform):
    return tuple(F.normalize((x - center) @ transform, dim=1) for x, center in zip(data, mean, strict=True))


def soft_loss(scores, desired, allowed):
    target = (desired / 0.18).masked_fill(~allowed, -1e4).softmax(dim=1)
    prediction = (scores / 0.075).masked_fill(~allowed, -1e4).log_softmax(dim=1)
    return -(target * prediction).sum(dim=1).mean()


def directed_margin(scores, utility, graph, contradiction, allowed):
    good = allowed & ~contradiction
    chosen_true = utility.masked_fill(~good, -1e4).argmax(dim=1, keepdim=True)
    # Hard negatives both contradict a finding and resemble the reference report.
    bad = allowed & contradiction & (graph > 0.10)
    chosen_bad = (scores.detach() + 0.30 * graph).masked_fill(~bad, -1e4).argmax(dim=1, keepdim=True)
    active = good.any(dim=1) & bad.any(dim=1)
    cost = F.relu(0.10 + scores.gather(1, chosen_bad) - scores.gather(1, chosen_true)).ravel()
    return (cost * active).sum() / active.sum().clamp_min(1)


def train_recipe(name, train, query, labels, graph_reward, allowed):
    use_text, text_weight, hard_weight, whitening = RECIPES[name]
    torch.manual_seed(442)
    rng = torch.Generator().manual_seed(2113)
    i_head = ResidualProjection()
    t_head = ResidualProjection() if use_text else nn.Identity()
    optimizer = torch.optim.AdamW([*i_head.parameters(), *t_head.parameters()], lr=0.0012, weight_decay=0.02)
    whitening_state = None
    if whitening:
        whitening_state = common_whitening(train)
        train, query = [transform_features(data, *whitening_state) for data in (train, query)]
    polarity, contradictions = report_relations(labels, labels)
    graph = torch.from_numpy(graph_reward)
    support = torch.from_numpy(polarity)
    target = 1.15 * graph + 0.62 * support
    text_target = graph + 0.33 * (support + support.T)
    hard = torch.from_numpy(contradictions > 0)
    allowed = torch.from_numpy(allowed)
    positive = np.any(labels == 1, axis=1)
    balance = [torch.from_numpy(np.flatnonzero(positive == outcome)) for outcome in (True, False)]
    ti, tt = train
    qi, qt = query
    results, states, history = {}, {}, []
    for step in range(1, max(STEPS) + 1):
        row = torch.cat([p[torch.randint(len(p), (40,), generator=rng)] for p in balance])
        col = torch.randperm(len(labels), generator=rng)[:320]
        pair = (row[:, None], col)
        ii, jj = i_head(ti[row]), t_head(tt[col])
        similarities = ii @ jj.T
        legal = allowed[pair]
        loss = soft_loss(similarities, target[pair], legal)
        if text_weight:
            text_scores = t_head(tt[row]) @ jj.T
            loss = loss + text_weight * soft_loss(text_scores, text_target[pair], legal)
        if hard_weight:
            loss = loss + hard_weight * directed_margin(similarities, target[pair], graph[pair], hard[pair], legal)
        similarity_to_base = (ti[row] * ii).sum(dim=1).mean() + (tt[col] * jj).sum(dim=1).mean()
        loss = loss + 0.10 * (2 - similarity_to_base)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
        if step in STEPS:
            if not np.isfinite(history[-1]):
                raise ValueError("Non-finite contrastive loss")
            with torch.no_grad():
                results[step] = (i_head(qi) @ t_head(qt).T).numpy()
            states[step] = dict(
                image={k: v.detach().clone() for k, v in i_head.state_dict().items()},
                report={k: v.detach().clone() for k, v in t_head.state_dict().items()},
            )
    return results, dict(states=states, whitening=whitening_state), [np.mean(history[:15]), np.mean(history[-15:])]


def rescale(evidence, base, allowed):
    # Put adapted cosine on a comparable scale using eligible gallery pairs only.
    def spread(matrix):
        masked = np.where(allowed, matrix, np.nan)
        return np.nanstd(masked, axis=1).mean()

    return evidence * (spread(base) / max(spread(evidence), 1e-8))


def evaluate(weight, train_rows, train, query_rows, query, ga, gb, options):
    fit, valid = (base_embeddings(weight, data) for data in (train, query))
    baseline = (valid[0] @ valid[1].T).numpy()
    allowed = eligible(query_rows, query_rows)
    base = shortlist(baseline, allowed, 1)[:, 0]
    g_train, g_val = graph_rewards(ga), graph_rewards(gb)
    metrics, pairs, _, _ = stats(base, query_rows, query["labels"], g_val, query["teacher"])
    result = [(-1, metrics, pairs)]
    train_geometry, legal = {}, eligible(train_rows, train_rows)
    for recipe in dict.fromkeys(s[0] for _, s in options):
        values, model, trace = train_recipe(recipe, fit, valid, train["labels"], g_train, legal)
        train_geometry[recipe] = dict(model=model, trace=trace)
        scale = {step: rescale(evidence, baseline, allowed) for step, evidence in values.items()}
        for i, (name, step, blend) in options:
            if name != recipe:
                continue
            retrieval = (1 - blend) * baseline + blend * scale[step]
            top = shortlist(retrieval, allowed, 1)[:, 0]
            m, p, _, _ = stats(top, query_rows, query["labels"], g_val, query["teacher"])
            result.append((i, m, p))
    return result, train_geometry


def run():
    torch.set_num_threads(2)
    out = RUN.parent / "joint_residual_metric_20261201"
    out.mkdir(exist_ok=True)
    options = list(enumerate(SETTINGS))
    seal(out / "protocol.json", dict(
        source=file_hash(Path(__file__)), reference_source=file_hash(Path(__file__).with_name("report_prototypes.py")),
        manifest=file_hash(CFG.manifest_path), clinical_goal=0.50, radgraph_goal=0.35,
        settings=[list(x) for x in SETTINGS], recipes={k: list(v) for k, v in RECIPES.items()},
        method="Train near-identity residual adapters on top of the same frozen BiomedCLIP and designated Final D W. "
               "The two geometry recipes add report-to-report graph/polarity contrast and directed near-miss negatives. "
               "Optional whitening uses shared TRAIN covariance from both modalities.",
        selection="Maximize weaker normalized clinical and RadGraph improvements in TRAIN folds, penalizing high "
                  "modal share and loss of positive preservation. Pick separately within each recipe before VAL."))
    rows, bank = core("train")
    graphs = graph_bank(rows, "train")
    fold_frames = []
    for fold, (a, b) in enumerate(train_folds(rows), 1):
        path = out / f"fold{fold}.csv"
        if path.exists():
            fold_frames.append(pd.read_csv(path))
            continue
        tr, qr = (rows.iloc[ix].reset_index(drop=True) for ix in (a, b))
        train, query = ({k: v[ix] for k, v in bank.items()} for ix in (a, b))
        ga, gb = ([graphs[i] for i in ix] for ix in (a, b))
        with threadpool_limits(limits=2):
            records, fit = evaluate(base_weight(fold, device="cpu"), tr, train, qr, query, ga, gb, options)
        log = pd.DataFrame([dict(id=i, fold=fold, **m) for i, m, _ in records])
        save_table(log, path)
        fold_frames.append(log)
        print(f"Joint residual TRAIN fold {fold}: {len(options)} settings and training losses "
              f"{ {k:v['trace'] for k,v in fit.items()} }", flush=True)
    means = pd.concat(fold_frames, ignore_index=True).groupby("id").mean(numeric_only=True)
    baseline = means.loc[-1]
    means["criterion"] = (np.minimum((means.clinical - baseline.clinical) / 0.045,
                                     (means.radgraph_er - baseline.radgraph_er) / 0.04)
                          - 1.6 * np.maximum(means.concentration - 0.34, 0)
                          - 8.0 * np.maximum(baseline.pos_keep - means.pos_keep, 0))
    ranking = means.drop(index=-1).sort_values("criterion", ascending=False)
    selected = {recipe: next(int(i) for i in ranking.index if SETTINGS[i][0] == recipe) for recipe in RECIPES}
    seal(out / "selection.json", dict(winners=selected, protocol_sha256=file_hash(out / "protocol.json")))
    save_table(means.reset_index(), out / "inner_means.csv")
    val_rows, val = core("val")
    val_graphs = graph_bank(val_rows, "val")
    ix = exclude_overlaps(rows, val_rows)
    tr = rows.iloc[ix].reset_index(drop=True)
    train = {k: v[ix] for k, v in bank.items()}
    ga = [graphs[i] for i in ix]
    weight = base_weight(device="cpu")
    with threadpool_limits(limits=2):
        results, models = evaluate(weight, tr, train, val_rows, val, ga, val_graphs,
                                   [options[i] for i in selected.values()])
    torch.save(dict(models=models, train_uids=tr.uid.tolist(), original_weight=weight,
                    settings={name: SETTINGS[i] for name, i in selected.items()}), out / "adapters.pt")
    summaries = []
    for i, m, p in results:
        name = "Final_D" if i == -1 else SETTINGS[i][0]
        summaries.append(dict(method=name, id=i, **m))
        save_table(p, out / f"{name}_val_pairs.csv")
    table = pd.DataFrame(summaries)
    save_table(table, out / "val.csv")
    print(table.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
