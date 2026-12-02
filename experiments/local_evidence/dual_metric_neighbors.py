"""Transfer graph and clinical evidence through differently trained visual similarities."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from scipy.linalg import cho_solve
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from data import CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards, save_table, score, seal, shortlist, stats, train_folds
from neighbor_reports import unit
from pair_utility import factor
from supervised_neighbors import neighbor_mass, train_metric
from utility_calibration import exclude_overlaps


OUT = RUN / "dual_metric_neighbors"
GEOMETRIES = ("shared", "separate")
SMOOTHERS = ("neighbors", "ridge", "blend")
RANKING = tuple(product((.16, .29, .42), (.40, .70, 1.), (0., .15, .35)))
SETTINGS = tuple(product(GEOMETRIES, SMOOTHERS, RANKING))
PROJECTIONS = (0., 1.4, 2.8)
STEP = 90


def fit_projection(train, gallery, train_graph, allow):
    x, y = (d["views"].reshape(len(d["views"]), -1) for d in (train, gallery))
    pca = PCA(n_components=192, svd_solver="randomized", random_state=42).fit(x)
    a, b = [torch.from_numpy(unit(pca.transform(v))) for v in (x, y)]
    projection, weights = {}, {}
    for importance in PROJECTIONS:
        similarities, heads, _ = train_metric(a, b, train_graph, train["labels"], allow, importance)
        matrix = heads[importance, STEP]
        z = F.normalize(F.linear(a, matrix), dim=-1).numpy()
        projection[importance] = z @ z.T, similarities[importance, STEP]
        weights[importance] = matrix
    model = dict(mean=torch.from_numpy(pca.mean_), pca=torch.from_numpy(pca.components_), heads=weights, step=STEP)
    return projection, model


def smooth(paired, cross, target):
    row_average = target.mean(axis=0, keepdims=True)
    neighbor = neighbor_mass(cross, 115, .085) @ target
    within_kernel = np.exp((paired.clip(-1., 1.)-1.)/.20)
    cross_kernel = np.exp((cross.clip(-1., 1.)-1.)/.20)
    coeff = cho_solve(factor(within_kernel, .23), cross_kernel.T, check_finite=False).T
    ridge = row_average + coeff @ (target - row_average)
    return {"neighbors": neighbor, "ridge": ridge, "blend": .55*neighbor + .45*ridge}


def components(projection, train_tags, candidate_tags, target_graph):
    tp, tn = [(train_tags == i).astype(np.float32) for i in (1, 2)]
    cp, cn = [(candidate_tags == i).astype(np.float32) for i in (1, 2)]
    output = {}
    for name, g, c in (("shared", 1.4, 1.4), ("separate", 2.8, 0.)):
        graph = smooth(*projection[g], target_graph)
        # Smooth truncated posterior support before applying the actual polarity cost.
        probability = smooth(*projection[c], np.concatenate([tp, tn], axis=1))
        for s in SMOOTHERS:
            pos, neg = np.split(probability[s].clip(0, 1), 2, axis=1)
            pos, neg = pos @ (cp-cn).T / tp.sum(1).mean(), neg @ (cn-cp).T / tn.sum(1).mean()
            output[name, s] = graph[s].clip(0, 1), pos, neg
    return output


def rank(part, setting, baseline, gallery):
    graph, clinical_positive, clinical_negative = part
    clinical_weight, positive_weight, base = setting
    value = graph + clinical_weight * (positive_weight*clinical_positive+.60*clinical_negative) + base*baseline
    return shortlist(value, gallery, 1)[:, 0]


def fit(ta, va, a, b, ga, gb, base, options):
    n = len(ta)
    reward = graph_rewards(ga + gb)
    ref = reward[n:, n:]
    gallery = eligible(va, va)
    with threadpool_limits(limits=2):
        similar, model = fit_projection(a, b, reward[:n, :n], eligible(ta, ta))
        parts = components(similar, a["labels"], b["labels"], reward[:n, n:])
    values, pairs = [], {}
    initial = stats(shortlist(base, gallery, 1)[:, 0], va, b["labels"], ref, b["teacher"])[0]
    values.append(dict(id=-1, **initial))
    for i in options:
        geometry, smoother, weights = SETTINGS[i]
        top = rank(parts[geometry, smoother], weights, base, gallery)
        metric, pair, _, _ = stats(top, va, b["labels"], ref, b["teacher"])
        values.append(dict(id=i, **metric))
        pairs[i] = pair
    return pd.DataFrame(values), pairs, model


def run():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    seal(OUT / "protocol.json", {
        "manifest": file_hash(CFG.manifest_path),
        "sources": {p: file_hash(Path(__file__).with_name(p)) for p in ("dual_metric_neighbors.py",
                     "supervised_neighbors.py", "neighbor_reports.py", "pair_utility.py", "data.py")},
        "projections": list(PROJECTIONS), "step": STEP, "configs": [[g, s, list(w)] for g, s, w in SETTINGS],
        "selection": "Each geometry selected by minimum standardized clinical and ER gain over group folds "
                     "in TRAIN. Penalize excess concentration and lost positives. Evaluate VAL once.",
        "dataset": "Paired TRAIN with same-report and same-study overlaps with held fold or VAL excluded.",
    })
    tr, bank = core("train")
    graph = graph_bank(tr, "train")
    logs = []
    def subset(ix):
        return {k: v[ix] for k, v in bank.items()}
    for fid, (a, b) in enumerate(train_folds(tr), 1):
        a = a[exclude_overlaps(tr.iloc[a], tr.iloc[b])]
        before = subset(b)
        base = score(base_weight(fid, device="cpu"), before["views"], before["text"])
        result, _, _ = fit(tr.iloc[a].reset_index(drop=True), tr.iloc[b].reset_index(drop=True), subset(a),
                           before, [graph[i] for i in a], [graph[i] for i in b], base, range(len(SETTINGS)))
        result["fold"] = fid
        save_table(result, OUT / f"fold{fid}.csv")
        logs.append(result)
        print(f"Dual metric neighbors completed TRAIN fold {fid}", flush=True)
    mean = pd.concat(logs).groupby("id").mean(numeric_only=True)
    original = mean.loc[-1]
    mean["score"] = (np.minimum((mean.clinical-original.clinical)/.045, (mean.radgraph_er-original.radgraph_er)/.04)
                     - .7*np.maximum(mean.concentration-original.concentration, 0)
                     - 2.*np.maximum(original.pos_keep-mean.pos_keep, 0))
    sorted_ids = mean.drop(index=-1).sort_values(["score", "clinical", "radgraph_er"], ascending=False).index
    chosen = {name: int(next(i for i in sorted_ids if SETTINGS[i][0] == name)) for name in GEOMETRIES}
    vr, val = core("val")
    vg = graph_bank(vr, "val")
    keep = exclude_overlaps(tr, vr)
    seal(OUT / "selection.json", dict(settings=chosen, train_uids=tr.uid.iloc[keep].tolist(),
                                      protocol_sha256=file_hash(OUT / "protocol.json")))
    save_table(mean.reset_index(), OUT / "inner_means.csv")
    base = score(base_weight(device="cpu"), val["views"], val["text"])
    result, pairs, model = fit(tr.iloc[keep], vr, subset(keep), val, [graph[i] for i in keep], vg, base, chosen.values())
    result["method"] = result.id.map({-1: "Final_D", **{i: method for method, i in chosen.items()}})
    for name, i in chosen.items():
        save_table(pairs[i], OUT / f"{name}_val_pairs.csv")
    torch.save(model, OUT / "projection.pt")
    save_table(result, OUT / "val.csv")
    print(result.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
