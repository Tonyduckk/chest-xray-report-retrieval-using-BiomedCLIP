"""Train a pairwise selector to estimate positive preservation and each polarity error."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from atom_experiment import fit_probe
from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, read,
                  save_table, score, seal, shortlist, stats, train_folds)
from specialist_router import EXPERTS, expert_bank, load_extra, take


OUT = RUN / "finding_router"
SETTINGS = tuple(product((.30, .60, 1.0), (1.0, 2.0)))
STEPS = (150, 380)
SEEDS = (39, 42, 137)


def events(reference, candidate, rate_pos, rate_neg):
    p, n = reference[..., 0], reference[..., 1]
    cp, cn = candidate[..., 0], candidate[..., 1]
    return np.stack([(p*cp).sum(-1)/rate_pos, (n*cn).sum(-1)/rate_neg,
                     (p*cn).sum(-1)/rate_pos, (n*cp).sum(-1)/rate_neg], axis=-1)


def build(ar, br, a, b, ga, gb, extra, cosine, direct, joint):
    expert = expert_bank(ar, br, a, b, ga, gb, *extra, cosine, direct, joint)
    views, traces, _, _, top, reference, _ = expert
    count = len(EXPERTS)
    reading = traces[:, :count*5].reshape(len(br), count, 5)
    tags = b["labels"][top]
    candidate = np.stack([tags == i for i in (1, 2)], axis=-1)
    rho = np.asarray([(a["labels"] == i).sum(axis=1).mean() for i in (1, 2)])
    probe = fit_probe(a["views"], a["labels"], method="ridge", feature="concat", regularization=1.0)
    probs = probe.predict_proba(b["views"])[:, None, :, 1:3]
    expected = events(probs, candidate, *rho)
    available = np.ones(top.shape, dtype=bool)
    for k in range(1, count):
        available[:, k] = (top[:, k, None] != top[:, :k]).all(axis=1)
    agreement = (top[:, :, None] == top[:, None, :]).astype(np.float32)
    cues = np.concatenate([reading * np.array([5, 5, 2, 2, 5]), expected,
                           traces[:, -2*count:].reshape(len(br), 2, count).transpose(0, 2, 1), agreement],
                          axis=-1).astype(np.float32)
    truth = np.stack([b["labels"] == i for i in (1, 2)], axis=-1)[:, None, :, :]
    target = np.concatenate([expert[3][..., None], events(truth, candidate, *rho)], axis=2).astype(np.float32)
    x = (views, b["text"][top], cues, available)
    return x, target, top, reference, truth[:, 0, :, 0].any(axis=1)


class FindingRouter(nn.Module):
    def __init__(self, cues):
        super().__init__()
        self.image = nn.Linear(1024, 48)
        self.report = nn.Linear(512, 48)
        self.joint = nn.Sequential(nn.Linear(48 * 3 + cues, 48), nn.LayerNorm(48),
                                   nn.GELU(), nn.Dropout(.12), nn.Linear(48, 5))
        nn.init.zeros_(self.joint[-1].weight)
        nn.init.zeros_(self.joint[-1].bias)

    def forward(self, views, text, cues):
        vi = self.image(views * 5)[:, None, :].expand(-1, text.shape[1], -1)
        report = self.report(text * 5)
        raw = torch.cat([vi, report, vi * report, cues], dim=-1)
        return torch.cat([cues[..., 0:1] / 5, cues[..., 5:9]], dim=-1) + self.joint(raw)


def utility(tensor, clinical):
    rg, pos, neg, pos_flip, neg_flip = tensor.unbind(dim=-1)
    return rg + .5 * clinical * (pos + neg - pos_flip - neg_flip)


def train(banks, config, seed, checkpoints):
    clinical, positive_boost = config
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = FindingRouter(banks[0][0][2].shape[-1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.06, fused=True)
    data = []
    for x, y, _, _, has_pos in banks:
        views, text, cues, keep = [torch.as_tensor(t, device="cuda") for t in x]
        target = torch.as_tensor(y, device="cuda")
        prob = (utility(target, clinical) / .19).masked_fill(~keep, -1e4).softmax(dim=1)
        weights = torch.as_tensor(np.where(has_pos, positive_boost, 1.), device="cuda", dtype=torch.float32)
        data.append((views, text, cues, keep, target, prob, weights))
    for step in range(1, max(checkpoints)+1):
        v, t, f, mask, y, prob, weights = data[(step-1) % len(banks)]
        ix = rng.integers(len(v), size=72)
        prediction = model(v[ix], t[ix], f[ix])
        logp = (utility(prediction, clinical) / .19).masked_fill(~mask[ix], -1e4).log_softmax(dim=1)
        ce = -(prob[ix] * logp).sum(dim=1)
        # Estimate relative event counts, so a shared finding across all candidates does not dominate the loss.
        m = mask[ix][..., None]
        delta = prediction-y[ix]
        centered = delta - (delta*m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True)
        regression = (F.smooth_l1_loss(centered, torch.zeros_like(centered), reduction="none")*m).sum(dim=(1, 2))
        loss = ((ce + .25*regression)*weights[ix]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3)
        opt.step()
        if step in checkpoints:
            if not torch.isfinite(loss.detach()):
                raise ValueError("Nonfinite selector objective")
            yield step, model


@torch.inference_mode()
def logits(model, bank, clinical):
    model.eval()
    v, t, f, mask = (torch.as_tensor(x, device="cuda") for x in bank[0])
    result = utility(model(v, t, f), clinical).masked_fill(~mask, -1e4).cpu().numpy()
    model.train()
    return result


def result(scores, bank, rows, raw):
    top = bank[2][np.arange(len(scores)), scores.argmax(axis=1)]
    return stats(top, rows, raw["labels"], bank[3], raw["teacher"])


def run():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    p_path, j_path = RUN / "pair_utility/selection.json", RUN / "joint_utility/selection.json"
    direct, joint = read(p_path)["chosen"], read(j_path)
    seal(OUT / "protocol.json", {
        "manifest": file_hash(CFG.manifest_path), "experts": list(EXPERTS), "settings": [list(s) for s in SETTINGS],
        "checkpoints": list(STEPS), "seeds": list(SEEDS),
        "parent_settings": {"direct": file_hash(p_path), "joint": file_hash(j_path)},
        "single_view_cache": file_hash(RUN / "single_view/labels.complete.json"),
        "sources": {p: file_hash(Path(__file__).with_name(p)) for p in ("finding_router.py", "specialist_router.py",
                     "augment_utility.py", "graph_atoms.py", "atom_experiment.py", "pair_utility.py", "joint_utility.py")},
        "selection": "TRAIN held predictions only; balance clinical and ER gains with concentration and "
                     "positive retention tracked. Refit on all OOF examples and average fixed-seed outputs.",
    })
    rows, raw = core("train")
    g = graph_bank(rows, "train")
    extra = load_extra()
    banks, hold, logs = [], [], []
    for fold, (a, b) in enumerate(train_folds(rows), 1):
        ar, br = (rows.iloc[ix].reset_index(drop=True) for ix in (a, b))
        ta, tb = take(raw, a), take(raw, b)
        ga, gb = ([g[i] for i in ix] for ix in (a, b))
        base = score(base_weight(fold, device="cpu"), tb["views"], tb["text"])
        bank = build(ar, br, ta, tb, ga, gb, extra, base, direct, joint)
        banks.append(bank)
        hold.append((br, tb))
        orig = stats(shortlist(base, eligible(br, br), 1)[:, 0], br, tb["labels"], bank[3], tb["teacher"])[0]
        logs.append(dict(fold=fold, id=-1, step=-1, **orig))
    for k, (b, (br, tb)) in enumerate(zip(banks, hold, strict=True)):
        others = [v for j, v in enumerate(banks) if j != k]
        for i, cfg in enumerate(SETTINGS):
            for step, model in train(others, cfg, SEEDS[0], STEPS):
                value, _, _, _ = result(logits(model, b, cfg[0]), b, br, tb)
                logs.append(dict(fold=k+1, id=i, step=step, **value))
        print(f"Finding router TRAIN fold {k+1} completed", flush=True)
    fold = pd.DataFrame(logs)
    save_table(fold, OUT / "inner_folds.csv")
    mean = fold.groupby(["id", "step"], as_index=False).mean(numeric_only=True)
    before = mean[mean.id.eq(-1)].iloc[0]
    mean["quality"] = (np.minimum((mean.clinical-before.clinical)/.045, (mean.radgraph_er-before.radgraph_er)/.04)
                       - .60*np.maximum(mean.concentration-before.concentration, 0)
                       - 1.40*np.maximum(before.pos_keep-mean.pos_keep, 0))
    best = mean[mean.id.ge(0)].sort_values(["quality", "clinical", "radgraph_er"], ascending=False).iloc[0]
    i, step = int(best.id), int(best.step)
    vr, v = core("val")
    vg = graph_bank(vr, "val")
    keep = np.flatnonzero(~(rows.group_id.isin(vr.group_id) | rows.report_group.isin(vr.report_group)))
    seal(OUT / "selection.json", dict(id=i, config=list(SETTINGS[i]), step=step, seeds=list(SEEDS),
                                      paired_uids=rows.uid.iloc[keep].tolist(),
                                      protocol_sha256=file_hash(OUT / "protocol.json")))
    base = score(base_weight(device="cpu"), v["views"], v["text"])
    bank = build(rows.iloc[keep], vr, take(raw, keep), v, [g[k] for k in keep], vg, extra, base, direct, joint)
    summary, predicted = [], []
    for seed in SEEDS:
        _, model = next(train(banks, SETTINGS[i], seed, (step,)))
        values = logits(model, bank, SETTINGS[i][0])
        predicted.append(values)
        measured, _, _, _ = result(values, bank, vr, v)
        summary.append(dict(method=f"seed_{seed}", **measured))
        torch.save({key: value.cpu() for key, value in model.state_dict().items()}, OUT / f"seed_{seed}.pt")
    value, pairs, _, _ = result(np.mean(predicted, axis=0), bank, vr, v)
    summary.append(dict(method="ensemble", **value))
    table = pd.DataFrame(summary)
    save_table(table, OUT / "val.csv")
    save_table(pairs, OUT / "val_pairs.csv")
    print(table.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
