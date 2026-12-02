"""Select a clinical, structured, or balanced report using an image-conditioned router."""
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from augment_utility import load_extra, ranked_outputs
from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  read, save_table, score, seal, shortlist, stats, train_folds)
from graph_atoms import fit_atoms
from joint_utility import ATOM
from learned_ranker import pair_targets
from pair_utility import CONFIGS, learn_partition, take


SETTINGS = tuple(product((1.0, 7.5, 30.0), (0.25, 0.60, 1.0), (0.35, 0.75, 1.3)))
EXPERTS = ("direct_utility_plus_D", "weighted_joint", "clinically_constrained", "expected_graph_only")


def expert_bank(ar, br, a, b, ga, gb, xr, xb, xg, baseline, direct, joint):
    extras = np.flatnonzero(~(xr.uid.isin(br.uid) | xr.report_group.isin(br.report_group)))
    extra_rows = xr.iloc[extras]
    rows = pd.concat([ar, extra_rows], ignore_index=True)
    data = {k: np.concatenate([a[k], xb[k][extras]]) for k in ("views", "text", "labels")}
    n = len(rows)
    graph = graph_rewards(ga + [xg[i] for i in extras] + gb)
    allowed = eligible(br, br)
    with threadpool_limits(limits=4):
        head = fit_atoms(a["views"], ga, **ATOM)
        estimated = head.score(b["views"], gb)
    selected = {"direct_utility_plus_D": direct["direct_utility_plus_D"]}
    models = learn_partition(data, b, graph[:n, :n], graph[:n, n:], eligible(rows, rows),
                             selected=set(selected.values()) | {joint["direct"]})
    predictions = ranked_outputs(models, estimated, baseline, allowed, selected, joint)
    predictions["expected_graph_only"] = shortlist(estimated + .12 * baseline, allowed, 1)[:, 0]
    top = np.stack([predictions[name] for name in EXPERTS], axis=1)
    clin, rg = pair_targets(b["labels"], a["labels"], graph[n:, n:])
    row = np.arange(len(br))[:, None]
    # Candidate-specific features come from models that have not fitted the held study.
    family = CONFIGS[joint["direct"]][:2]
    (gp, pp, np_), (g0, p0, n0) = models[family]
    evidence = np.stack([s[row, top] for s in (
        estimated, gp+g0, pp+.65*p0, np_+.65*n0, baseline)], axis=-1)
    evidence = evidence.reshape(len(br), -1)
    size = (b["labels"] > 0).sum(1)[top]
    positives = (b["labels"] == 1).sum(1)[top]
    return (b["views"].reshape(len(br), -1), np.concatenate([evidence, size/8, positives/4], axis=1),
            clin[row, top], rg[row, top], top, graph[n:, n:], len(extras))


def fit_router(banks, config):
    penalty, image_weight, clinical_weight = config
    images = np.concatenate([b[0] for b in banks])
    evidence = np.concatenate([b[1] for b in banks])
    targets = np.concatenate([b[3] + clinical_weight * b[2] for b in banks])
    mean, std = evidence.mean(axis=0), evidence.std(axis=0).clip(0.02)
    x = np.concatenate([images * image_weight * 5, (evidence - mean) / std], axis=1)
    with threadpool_limits(limits=3):
        model = Ridge(alpha=penalty).fit(x, targets)
    return model, mean, std, image_weight


def route(model_bundle, bank):
    model, mean, std, image_weight = model_bundle
    x = np.concatenate([bank[0] * image_weight * 5, (bank[1] - mean) / std], axis=1)
    route_ids = model.predict(x).argmax(1)
    return bank[4][np.arange(len(x)), route_ids], route_ids


def run():
    out = RUN / "specialist_router"
    out.mkdir(exist_ok=True)
    pair_path, joint_path = RUN / "pair_utility/selection.json", RUN / "joint_utility/selection.json"
    direct, joint = read(pair_path)["chosen"], read(joint_path)
    seal(out / "protocol.json", {
        "manifest": file_hash(CFG.manifest_path), "experts": list(EXPERTS),
        "settings": [list(s) for s in SETTINGS],
        "sources": {p: file_hash(Path(__file__).with_name(p)) for p in (
            "specialist_router.py", "learned_ranker.py", "augment_utility.py", "pair_utility.py", "joint_utility.py")},
        "frozen_models": {"pair": file_hash(pair_path), "joint": file_hash(joint_path),
                          "extras": file_hash(RUN / "single_view/labels.complete.json")},
        "selection": "Learn which expert to use from OOF reward of each expert prediction on TRAIN. "
                     "Select using the weakest normalized gain in both objectives, with report "
                     "concentration and lost positives penalized.",
    })
    rows, train = core("train")
    graphs = graph_bank(rows, "train")
    xr, xb, xg = load_extra()
    banks, metadata = [], []
    for fold, (tr, va) in enumerate(train_folds(rows), 1):
        ar, br = rows.iloc[tr].reset_index(drop=True), rows.iloc[va].reset_index(drop=True)
        a, b = take(train, tr), take(train, va)
        ga, gb = ([graphs[i] for i in ids] for ids in (tr, va))
        base = score(base_weight(fold, device="cpu"), b["views"], b["text"])
        banks.append(expert_bank(ar, br, a, b, ga, gb, xr, xb, xg, base, direct, joint))
        metadata.append((br, b, shortlist(base, eligible(br, br), 1)[:, 0]))
        print(f"Expert bank {fold}/3 built from held TRAIN fold", flush=True)
    results = []
    for index, bank in enumerate(banks):
        fitting = [part for k, part in enumerate(banks) if k != index]
        rows_eval, b, base_top = metadata[index]
        values = stats(base_top, rows_eval, b["labels"], bank[5], b["teacher"])[0]
        results.append(dict(fold=index+1, id=-1, **values))
        for setting, cfg in enumerate(SETTINGS):
            top, _ = route(fit_router(fitting, cfg), bank)
            values = stats(top, rows_eval, b["labels"], bank[5], b["teacher"])[0]
            results.append(dict(fold=index+1, id=setting, **values))
    result = pd.DataFrame(results)
    save_table(result, out / "inner_folds.csv")
    means = result.groupby("id").mean()
    baseline = means.loc[-1]
    means["value"] = (np.minimum((means.clinical-baseline.clinical)/.045,
                                 (means.radgraph_er-baseline.radgraph_er)/.04)
                      - .75*np.maximum(means.concentration-baseline.concentration, 0)
                      - 1.5*np.maximum(baseline.pos_keep-means.pos_keep, 0))
    winner = int(means.drop(index=-1).sort_values(["value", "clinical", "radgraph_er"],
                                                 ascending=False).index[0])
    vr, val = core("val")
    vg = graph_bank(vr, "val")
    eligible_train = np.flatnonzero(~(rows.group_id.isin(vr.group_id) | rows.report_group.isin(vr.report_group)))
    seal(out / "selection.json", dict(id=winner, config=list(SETTINGS[winner]),
                                      paired_uids=rows.uid.iloc[eligible_train].tolist(),
                                      protocol_sha256=file_hash(out / "protocol.json")))
    save_table(means.reset_index(), out / "inner_means.csv")
    router = fit_router(banks, SETTINGS[winner])
    joblib.dump(router, out / "router.joblib")
    base = score(base_weight(device="cpu"), val["views"], val["text"])
    bank = expert_bank(rows.iloc[eligible_train], vr, take(train, eligible_train), val,
                       [graphs[i] for i in eligible_train], vg, xr, xb, xg, base, direct, joint)
    top, routes = route(router, bank)
    results = []
    for name, pred in [(name, bank[4][:, i]) for i, name in enumerate(EXPERTS)] + [("router", top)]:
        value, pairs, _, _ = stats(pred, vr, val["labels"], bank[5], val["teacher"])
        results.append(dict(method=name, **value))
        if name == "router":
            pairs["expert"] = np.asarray(EXPERTS)[routes]
            save_table(pairs, out / "val_pairs.csv")
    frame = pd.DataFrame(results)
    save_table(frame, out / "val.csv")
    print(frame.round(5).to_string(index=False), flush=True)
    print(dict(zip(EXPERTS, np.bincount(routes, minlength=len(EXPERTS)).tolist(), strict=True)), flush=True)


if __name__ == "__main__":
    run()
