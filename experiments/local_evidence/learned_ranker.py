"""Learn a report ranking layer from out-of-fold graph and clinical predictions."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from augment_utility import load_extra
from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  read, save_table, score, seal, shortlist, stats, train_folds)
from graph_atoms import fit_atoms
from joint_utility import ATOM, scale
from pair_utility import CONFIGS, learn_partition, take


SETTINGS = tuple(product((0.32, 0.62, 0.94), (0.0, 0.009)))
CHECKPOINTS = (120, 300, 600)
SEEDS = (42, 43, 44)


def oof_components(train_rows, held_rows, a, b, ga, gb, extra_rows, extra, extra_graphs, fit_id, base):
    keep = np.flatnonzero(~(extra_rows.uid.isin(held_rows.uid) | extra_rows.report_group.isin(held_rows.report_group)))
    fitting = {name: np.concatenate((a[name], extra[name][keep])) for name in ("views", "text", "labels")}
    all_rows = pd.concat([train_rows, extra_rows.iloc[keep]], ignore_index=True)
    if all_rows.uid.duplicated().any():
        raise ValueError("A single-view study already exists in the paired set")
    all_graphs = ga + [extra_graphs[i] for i in keep]
    reward = graph_rewards(all_graphs + gb)
    n = len(all_graphs)
    learned = learn_partition(fitting, b, reward[:n, :n], reward[:n, n:], eligible(all_rows, all_rows),
                              selected={fit_id})
    kernel, penalties, _ = CONFIGS[fit_id]
    (g, p, q), (gp, pp, qp) = learned[kernel, penalties]
    graph_prob = fit_atoms(a["views"], ga, **ATOM)
    atom = graph_prob.score(b["views"], gb)
    centered_atom = graph_prob.score(b["views"], gb, centered=True)
    indicators = np.stack(((b["labels"] == 1).sum(1), (b["labels"] == 2).sum(1)), axis=1)
    broadcasts = np.broadcast_to(indicators[None, :, :], (*g.shape, 2))
    features = [
        scale(atom), scale(g + gp), scale(p + 0.65 * pp), scale(q + 0.65 * qp),
        scale(base), scale(centered_atom), scale(g),
        np.broadcast_to(np.clip((gp - 0.25) / 0.10, -4, 4), g.shape),
        (p + 0.65 * pp) * 2, (q + 0.65 * qp) * 2,
        broadcasts[:, :, 0] / 2, broadcasts[:, :, 1] / 5,
    ]
    return np.stack(features, axis=-1).astype(np.float32), reward[n:, n:], len(keep)


def pair_targets(labels, training_labels, er):
    pos = (labels == 1).astype(np.float32)
    neg = (labels == 2).astype(np.float32)
    signed = pos - neg
    count = np.stack([(training_labels == code).sum(1).mean() for code in (1, 2)])
    net_pos = (pos @ signed.T) / count[0]
    net_neg = (neg @ -signed.T) / count[1]
    return .5 * (net_pos + net_neg), er


class Ranker(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.adjust = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.adjust.weight)
        self.residual = nn.Sequential(nn.Linear(width, 24), nn.GELU(), nn.Linear(24, 1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x):
        base = .75 * x[..., 0] + .25 * x[..., 1] + .40 * x[..., 2] + .32 * x[..., 3] + .22 * x[..., 4]
        return base + self.adjust(x).squeeze(-1) + self.residual(x).squeeze(-1)


def optimize(folds, setting, times, seed):
    medical_weight, collision_weight = setting
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ranker = Ranker(folds[0][0].shape[-1]).cuda()
    optimizer = torch.optim.AdamW(ranker.parameters(), lr=0.002, weight_decay=0.03, fused=True)
    buffers = []
    for x, clinic, graph, allowed in folds:
        allowed = torch.as_tensor(allowed, device="cuda")
        quality = torch.as_tensor(graph + medical_weight * clinic, device="cuda")
        teacher = (quality / 0.17).masked_fill(~allowed, -torch.inf).softmax(dim=-1)
        buffers.append((torch.as_tensor(x, device="cuda"), allowed, teacher))
    for step in range(1, max(times) + 1):
        x, allowed, teacher = buffers[(step - 1) % len(buffers)]
        batch = rng.integers(len(x), size=32)
        logits = ranker(x[batch]).masked_fill(~allowed[batch], -1e4)
        log_prob = F.log_softmax(logits, dim=-1)
        ce = -(teacher[batch] * log_prob).sum(dim=1).mean()
        marginal = log_prob.exp().mean(dim=0)
        diversity_penalty = logits.shape[1] * marginal.square().sum()
        loss = ce + collision_weight * diversity_penalty
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(ranker.parameters(), 3)
        optimizer.step()
        if step in times:
            if not bool(torch.isfinite(loss)):
                raise ValueError("Ranker loss became nonfinite")
            yield step, ranker


@torch.inference_mode()
def predict(model, x):
    values = torch.as_tensor(x, device="cuda")
    return torch.cat([model(batch).cpu() for batch in values.split(64)]).numpy()


def measurements(value, data, seed=2026):
    rows, bank, er, allowed = data
    top = shortlist(value, allowed, 1, seed=seed)[:, 0]
    return stats(top, rows, bank["labels"], er, bank["teacher"])


def run():
    torch.set_num_threads(3)
    out = RUN / "learned_ranker"
    out.mkdir(exist_ok=True)
    pair = RUN / "pair_utility/selection.json"
    fit_id = read(pair)["chosen"]["direct_utility"]
    seal(out / "protocol.json", {
        "manifest": file_hash(CFG.manifest_path),
        "source": {p: file_hash(Path(__file__).with_name(p)) for p in (
            "learned_ranker.py", "augment_utility.py", "pair_utility.py", "joint_utility.py", "graph_atoms.py")},
        "single_view_labels": file_hash(RUN / "single_view/labels.complete.json"),
        "pair_config": file_hash(pair),
        "settings": [list(x) for x in SETTINGS], "checkpoints": list(CHECKPOINTS), "seeds": list(SEEDS),
        "selection": "Train on out-of-fold ranking targets from two TRAIN folds and assess the third. "
                     "Maximize smaller normalized gains with a penalty for increased concentration or "
                     "lost positives. Refit on all three OOF folds and mean-average logits across fixed seeds.",
        "training": "Soft report-level ranking targets combine exact official ER overlap and polarity-net "
                    "agreement. Scores are modalities of the existing BiomedCLIP backbone. "
                    "A marginal probability collision term penalizes batch-wide preference for a single report.",
    })
    rows, bank = core("train")
    graphs = graph_bank(rows, "train")
    xr, xb, xg = load_extra()
    folds, measure, logs = [], [], []
    for fold, (tr, va) in enumerate(train_folds(rows), 1):
        a, b = take(bank, tr), take(bank, va)
        tr_rows, va_rows = (rows.iloc[ix].reset_index(drop=True) for ix in (tr, va))
        ga, gb = ([graphs[i] for i in ix] for ix in (tr, va))
        baseline = score(base_weight(fold, device="cpu"), b["views"], b["text"])
        features, graph, count = oof_components(tr_rows, va_rows, a, b, ga, gb, xr, xb, xg, fit_id, baseline)
        clinic, er = pair_targets(b["labels"], a["labels"], graph)
        allowed = eligible(va_rows, va_rows)
        folds.append((features, clinic, er, allowed))
        data = va_rows, b, er, allowed
        measure.append(data)
        initial, _, _, _ = measurements(baseline, data)
        logs.append(dict(fold=fold, setting=-1, step=-1, **initial))
        print(f"Learned ranker OOF features {fold}/3; {count} extra images", flush=True)
    for index, held in enumerate(folds):
        fitting = [data for i, data in enumerate(folds) if i != index]
        for config, setting in enumerate(SETTINGS):
            for step, model in optimize(fitting, setting, CHECKPOINTS, SEEDS[0]):
                stats_, _, _, _ = measurements(predict(model, held[0]), measure[index])
                logs.append(dict(fold=index+1, setting=config, step=step, **stats_))
        print(f"Learned ranker TRAIN fold {index+1}/3 complete", flush=True)
    table = pd.DataFrame(logs)
    save_table(table, out / "inner_folds.csv")
    means = table.groupby(["setting", "step"], as_index=False).mean(numeric_only=True)
    original = means.loc[means.setting.eq(-1)].iloc[0]
    means["score"] = (np.minimum((means.clinical - original.clinical) / .045,
                                 (means.radgraph_er - original.radgraph_er) / .04)
                      - np.maximum(means.concentration - original.concentration, 0) * .55
                      - np.maximum(original.pos_keep - means.pos_keep, 0) * 1.3)
    winner = means[means.setting.ge(0)].sort_values(["score", "clinical", "radgraph_er"],
                                                   ascending=False).iloc[0]
    selected, step = int(winner.setting), int(winner.step)
    val_rows, val = core("val")
    val_graphs = graph_bank(val_rows, "val")
    train_ix = np.flatnonzero(~(rows.group_id.isin(val_rows.group_id) | rows.report_group.isin(val_rows.report_group)))
    seal(out / "selection.json", {"id": selected, "step": step, "config": list(SETTINGS[selected]),
                                  "seeds": list(SEEDS), "paired_uids": rows.uid.iloc[train_ix].tolist(),
                                  "protocol_sha256": file_hash(out / "protocol.json")})
    base = score(base_weight(device="cpu"), val["views"], val["text"])
    x, er, count = oof_components(rows.iloc[train_ix], val_rows, take(bank, train_ix), val,
                                  [graphs[i] for i in train_ix], val_graphs, xr, xb, xg, fit_id, base)
    evaluation = val_rows, val, er, eligible(val_rows, val_rows)
    summary, scores = [], []
    for seed in SEEDS:
        _, model = next(optimize(folds, SETTINGS[selected], (step,), seed))
        prediction = predict(model, x)
        scores.append(prediction)
        outcome, _, _, _ = measurements(prediction, evaluation)
        summary.append(dict(method=f"seed_{seed}", extras=count, **outcome))
        torch.save(model.state_dict(), out / f"ranker_{seed}.pt")
    outcome, pairs, _, _ = measurements(np.mean(scores, axis=0), evaluation)
    summary.append(dict(method="ensemble", extras=count, **outcome))
    save_table(pairs, out / "val_pairs.csv")
    result = pd.DataFrame(summary)
    save_table(result, out / "val.csv")
    print(result.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
