"""Calibrate local and image-neighbor finding probabilities using held TRAIN folds."""
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from augment_utility import load_extra
from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, read,
                  save_table, score, seal, shortlist, stats, train_folds)
from neighbor_reports import unit
from prompt_finding import (OUT as PROMPT, REGIMES, SEEDS, pair_context, probabilities, read_regions, train_head)
from supervised_neighbors import neighbor_mass
from utility_calibration import exclude_overlaps


OUT = RUN / "finding_probability_fusion"
MODES = ("likelihood_blend", "logistic_stack")
RANK = tuple(product((.58, .88, 1.18), (.19, .26, .40), (.0, .17), (.0, .20)))


def neighbor_probabilities(pack, a, b):
    mean, projection, head = [pack[k].numpy() for k in ("mean", "pca", "head")]
    def representation(x):
        v = x.reshape(len(x), -1)
        return unit(unit(v @ projection.T - mean @ projection.T) @ head.T)
    aa, bb = (representation(data["views"]) for data in (a, b))
    vote = neighbor_mass(bb @ aa.T, 115, .085)
    return np.stack([vote @ (a["labels"] == i).astype(np.float32) for i in (1, 2)], axis=-1)


def oof_part(ar, br, a, b, ga, gb, ra, rb, extras, vec, regime, step):
    er, eb, regions = extras
    ids = np.flatnonzero(~(er.uid.isin(br.uid) | er.report_group.isin(br.report_group)
                           | er.image_hash.isin(set(br.frontal_hash) | set(br.lateral_hash))))
    images = np.concatenate([a["views"], eb["views"][ids]])
    patches = np.concatenate([ra, regions[ids]])
    target = np.concatenate([a["labels"], eb["labels"][ids]])
    with threadpool_limits(limits=2):
        g, _, actual, model = pair_context(a, b, ga, gb, eligible(ar, ar))
        neighbors = neighbor_probabilities(model, a, b)
    local = []
    for seed in SEEDS:
        _, head, weight = next(train_head(images, patches, target, vec, REGIMES[regime], seed, (step,)))
        local.append(probabilities(head, weight, b["views"], rb, 1.)[..., 1:3])
    incidence = np.stack([(target == i).sum(axis=1).mean() for i in (1, 2)])
    return neighbors, np.mean(local, axis=0), g, actual, incidence


def features(neighbor, region):
    def logit(p):
        x = p.clip(.008, .992)
        return np.log(x/(1-x))
    return np.stack([logit(neighbor), logit(region)], axis=-1)


def fit(mode, priors, actual):
    neighbor, local = (np.concatenate([p[i] for p in priors]) for i in (0, 1))
    observations = np.stack([np.concatenate(actual) == i for i in (1, 2)], axis=-1)
    if mode == "likelihood_blend":
        result = np.empty(observations.shape[1:], dtype=np.float32)
        def estimate(near, region, y, prior, coefficient):
            def loss(a):
                p = ((1-a)*near + a*region).clip(.002,.998)
                error = -(np.log(p[y]).sum() + np.log1p(-p[~y]).sum())
                return error + coefficient*(a-prior)**2
            return float(minimize_scalar(loss, method="bounded", bounds=(0, 1)).x)
        for k in range(2):
            global_weight = estimate(neighbor[..., k], local[..., k], observations[..., k], .5, 3.)
            for j in range(result.shape[0]):
                result[j,k] = estimate(neighbor[:,j,k], local[:,j,k], observations[:,j,k], global_weight, 4.)
        return result
    x = features(neighbor, local)
    models = []
    for j in range(x.shape[1]):
        pair = []
        for k in range(2):
            y = observations[:,j,k]
            model = LogisticRegression(C=1.1, solver="lbfgs", max_iter=100).fit(x[:,j,k], y) if y.any() and not y.all() else None
            pair.append(model)
        models.append(pair)
    return models


def combine(mode, model, neighbors, local):
    if mode == "likelihood_blend":
        return (1-model[None])*neighbors + model[None]*local
    x = features(neighbors, local)
    output = np.empty(neighbors.shape, np.float32)
    for j, pair in enumerate(model):
        for k, fitted in enumerate(pair):
            output[:,j,k] = (local[:,j,k] if fitted is None else fitted.predict_proba(x[:,j,k])[:,1])
    return output


def retrieve(probs, gallery, incidence, graph, cosine, allowed, config):
    pos_weight, clinic_weight, img, center = config
    p, n = ((gallery == k).astype(np.float32) for k in (1, 2))
    positive = probs[...,0] @ (p - n).T / incidence[0]
    negative = probs[...,1] @ (n - p).T / incidence[1]
    utility = .5 * (pos_weight * positive + negative)
    utility -= center * utility.mean(axis=0, keepdims=True)
    return shortlist(graph + clinic_weight*utility + img*cosine, allowed, 1)[:, 0]


def run():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    raw = read(PROMPT / "selection.json")
    regime = next(int(i) for i in raw["config"] if REGIMES[int(i)][0] == "prompt")
    step = raw["config"][str(regime)]["step"]
    seal(OUT / "protocol.json", {
        "manifest": file_hash(CFG.manifest_path), "parents": {p:file_hash(PROMPT / p) for p in ("protocol.json",
                  "selection.json", "prompts.npz", "prompt_val_probs.npy", "neighbor_projection.pt")},
        "sources": {p:file_hash(Path(__file__).with_name(p)) for p in ("finding_probability_fusion.py",
                    "prompt_finding.py", "supervised_neighbors.py", "data.py")},
        "modes": list(MODES), "ranking": [list(s) for s in RANK],
        "selection": "Grouped TRAIN cross-fit. Learn positive and negative probabilities separately. "
                     "Select each family using the smaller normalized target margin, with a penalty "
                     "for increased report concentration and lost positive findings.",
    })
    with np.load(PROMPT / "prompts.npz", allow_pickle=False) as f:
        vectors = f["vectors"]
    tr, raw_bank = core("train")
    gt = graph_bank(tr, "train")
    regions = read_regions(RUN / "features/train.npz", tr, raw_bank["views"])
    er, ex, _ = load_extra()
    extra = er, ex, read_regions(RUN / "single_view/train.npz", er, ex["views"], paired=False)
    def select(ids):
        return {k:v[ids] for k,v in raw_bank.items()}
    parts, met, labels = [], [], []
    for fold, (a, b) in enumerate(train_folds(tr), 1):
        a = a[exclude_overlaps(tr.iloc[a], tr.iloc[b])]
        ar, br = tr.iloc[a], tr.iloc[b]
        x, y = select(a), select(b)
        path = OUT / f"probabilities_fold{fold}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as f:
                if f["uids"].tolist() != br.uid.tolist():
                    raise ValueError("Cached fold estimates do not match the held cohort")
                item = tuple(f[k] for k in ("neighbors", "local", "graph", "reference", "incidence"))
        else:
            item = oof_part(ar, br, x, y, [gt[j] for j in a], [gt[j] for j in b],
                            regions[a], regions[b], extra, vectors, regime, step)
            np.savez(path, uids=br.uid.to_numpy(dtype=str),
                     **dict(zip(("neighbors","local","graph","reference","incidence"), item, strict=True)))
        base = score(base_weight(fold, device="cpu"), y["views"], y["text"])
        parts.append(item)
        met.append((br, y, base))
        labels.append(y["labels"])
        print(f"Prepared held TRAIN probabilities for fold {fold}", flush=True)
    logs = []
    for i, (item, (rows, b, base)) in enumerate(zip(parts, met, strict=True)):
        mask = eligible(rows, rows)
        for mode in MODES:
            model = fit(mode, [x for j,x in enumerate(parts) if j != i], [y for j,y in enumerate(labels) if j != i])
            probs = combine(mode, model, *item[:2])
            for j, setting in enumerate(RANK):
                top = retrieve(probs, b["labels"], item[4], item[2], base, mask, setting)
                result = stats(top, rows, b["labels"], item[3], b["teacher"])[0]
                logs.append(dict(fold=i+1, mode=mode, configuration=j, **result))
    logs = pd.DataFrame(logs)
    save_table(logs, OUT / "inner_folds.csv")
    means = logs.groupby(["mode", "configuration"], as_index=False).mean(numeric_only=True)
    means["goal"] = (np.minimum((means.clinical-.50)/.045,(means.radgraph_er-.35)/.04)
                     - .7*np.maximum(means.concentration-.33,0) - 1.3*np.maximum(.285-means.pos_keep,0))
    locked = means.sort_values(["goal","clinical","radgraph_er"], ascending=False).groupby("mode").first()
    choices = {m:int(locked.loc[m].configuration) for m in MODES}
    seal(OUT / "selection.json", {"winners": choices, "protocol_sha256": file_hash(OUT/"protocol.json")})
    save_table(means, OUT / "inner_means.csv")
    vr, val = core("val")
    vg = graph_bank(vr, "val")
    ix = pd.Index(tr.uid).get_indexer(raw["train_uids"])
    if (ix < 0).any():
        raise ValueError("Locked local training UIDs changed")
    train = select(ix)
    package = torch.load(PROMPT/"neighbor_projection.pt", weights_only=True)
    from data import graph_rewards
    full = graph_rewards([gt[i] for i in ix]+vg)
    n = len(ix)
    neighbor = neighbor_probabilities(package, train, val)
    incident = torch.load(PROMPT/f"regime{regime}_seed42.pt", weights_only=True)["incidence"]
    # Reconstruct votes for the graph component independently of any validation reference outcomes.
    pp = package["pca"].numpy().T
    mean = package["mean"].numpy() @ pp
    matrix = package["head"].numpy().T
    x, y = [unit(unit(k["views"].reshape(len(k["views"]), -1)@pp-mean)@matrix) for k in (train,val)]
    graph = neighbor_mass(y@x.T,115,.085) @ full[:n,n:]
    local = np.load(PROMPT/"prompt_val_probs.npy", allow_pickle=False)[...,1:3]
    baseline = score(base_weight(device="cpu"), val["views"], val["text"])
    gallery = eligible(vr,vr)
    result = []
    for mode, cfg in choices.items():
        model = fit(mode, parts, labels)
        probs = combine(mode, model, neighbor, local)
        top = retrieve(probs, val["labels"], incident, graph, baseline, gallery, RANK[cfg])
        metric, pairs, _, _ = stats(top, vr, val["labels"], full[n:,n:], val["teacher"])
        ap = average_precision_score(val["labels"]==1, probs[...,0], average="micro")
        result.append(dict(method=mode, configuration=cfg, positive_ap=ap, **metric))
        joblib.dump(model, OUT/f"{mode}.joblib")
        save_table(pairs, OUT/f"{mode}_val_pairs.csv")
    table = pd.DataFrame(result)
    save_table(table, OUT/"val.csv")
    print(table.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
