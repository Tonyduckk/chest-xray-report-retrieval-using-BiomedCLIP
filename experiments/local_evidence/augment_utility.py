"""Measure the effect of extra single-view studies on learned report utility."""
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  read, save_table, score, seal, shortlist, stats, train_folds)
from graph_atoms import fit_atoms
from joint_utility import ATOM, GRID, choices, parts_from_outputs
from pair_utility import CONFIGS, SCORE_WEIGHTS, candidate_scores, learn_partition, take


def load_extra():
    directory = RUN / "single_view"
    marker = read(directory / "labels.complete.json")
    for name, key in (("manifest.csv", "manifest_sha256"), ("train.npz", "feature_sha256"),
                      ("labels.npz", "labels_sha256"), ("radgraph.json", "annotation_sha256")):
        if file_hash(directory / name) != marker[key]:
            raise ValueError(f"Single-view input changed: {name}")
    rows = pd.read_csv(directory / "manifest.csv", dtype=str, keep_default_na=False)
    rows["group_id"] = "single_view:" + rows.uid
    identities = rows.uid.tolist()
    hashes = [sha256(text.encode("utf-8")).hexdigest() for text in rows.report]
    payload = read(directory / "radgraph.json")
    with np.load(directory / "labels.npz", allow_pickle=False) as tags, np.load(
            directory / "train.npz", allow_pickle=False) as image:
        if (identities != tags["uids"].tolist() or identities != payload["uids"]
                or identities != image["uids"].tolist() or hashes != tags["report_hashes"].tolist()
                or hashes != payload["report_hashes"] or len(rows) != 366):
            raise ValueError("Single-view report labels and feature order differ")
        views = image["global_images"].astype(np.float32)
        mask = np.linalg.norm(views, axis=2) > 0
        if not np.array_equal(mask, image["view_mask"]) or not (mask.sum(1) == 1).all():
            raise ValueError("Each extra study must have exactly one available view")
        bank = {"views": views, "text": image["global_texts"].astype(np.float32),
                "labels": tags["chexbert"].astype(np.int32)}
    return rows, bank, [payload["annotations"][key] for key in hashes]


def ranked_outputs(learned, candidate_graph_score, baseline, allowed, direct, joint):
    result = {}
    for name, i in direct.items():
        kernel, penalty, setting = CONFIGS[i]
        scores, prior = learned[kernel, penalty]
        values = candidate_scores(scores, prior, baseline, SCORE_WEIGHTS[setting])
        result[name] = shortlist(values, allowed, 1)[:, 0]
    kernel, penalty, _ = CONFIGS[joint["direct"]]
    scores, priors = learned[kernel, penalty]
    parts = parts_from_outputs(scores, priors, candidate_graph_score, baseline)
    for name, i in joint["winners"].items():
        result[name] = choices(parts, allowed, GRID[i])
    return result


def run_partition(train_rows, valid_rows, a, b, ga, gb, extra_rows, extra, extra_graphs,
                  baseline, direct, joint, fold, output):
    available = ~(extra_rows.uid.isin(valid_rows.uid) | extra_rows.report_group.isin(valid_rows.report_group))
    kept = np.flatnonzero(available)
    extras_used = extra_rows.iloc[kept]
    if len(set(train_rows.uid) & set(extras_used.uid)):
        raise ValueError("Additional studies reuse paired TRAIN IDs")
    fit_rows = pd.concat([train_rows, extras_used], ignore_index=True)
    expanded = {k: np.concatenate([a[k], extra[k][kept]]) for k in ("views", "text", "labels")}
    g_fit = ga + [extra_graphs[i] for i in kept]
    n = len(ga)
    m = len(g_fit)
    reward = graph_rewards(g_fit + gb)
    allowed = eligible(valid_rows, valid_rows)
    settings = set(direct.values()) | {joint["direct"]}
    with threadpool_limits(limits=4):
        atom = fit_atoms(a["views"], ga, **ATOM)
        atom_score = atom.score(b["views"], gb)
    if output is not None:
        joblib.dump(atom, output / "graph_probe.joblib")
        seal(output / "fit_ids.json", {
            "paired": train_rows.uid.tolist(), "extra": extras_used.uid.tolist(), "coverage": m,
        })
    comparisons = []
    for tag, size, data, rows in (("paired", n, a, train_rows), ("augmented", m, expanded, fit_rows)):
        fit = learn_partition(data, b, reward[:size, :size], reward[:size, m:], eligible(rows, rows),
                              selected=settings, save=output if tag == "augmented" else None)
        tops = ranked_outputs(fit, atom_score, baseline, allowed, direct, joint)
        for name, top in tops.items():
            metrics, pairs, _, _ = stats(top, valid_rows, b["labels"], reward[m:, m:], b["teacher"])
            comparisons.append(dict(method=name, data=tag, split=fold, training_studies=size,
                                    extra_studies=size-n, **metrics))
            if output is not None:
                save_table(pairs, output / f"{name}_{tag}_val_pairs.csv")
    return pd.DataFrame(comparisons)


def run():
    out = RUN / "augment_utility"
    out.mkdir(exist_ok=True)
    pair_path = RUN / "pair_utility/selection.json"
    joint_path = RUN / "joint_utility/selection.json"
    direct = read(pair_path)["chosen"]
    joint = read(joint_path)
    seal(out / "protocol.json", {
        "manifest": file_hash(CFG.manifest_path),
        "source": {p: file_hash(Path(__file__).with_name(p)) for p in
                   ("augment_utility.py", "pair_utility.py", "joint_utility.py", "graph_atoms.py")},
        "feature_source": file_hash(RUN / "single_view/labels.complete.json"),
        "prior_settings": {"pair": file_hash(pair_path), "joint": file_hash(joint_path)},
        "treatment": "Reuse each frozen TRAIN-selected setting, adding audited single-view TRAIN examples "
                     "to the direct report-pair model only. Match the original train partition, base D, "
                     "dual-view atom probe, gallery, and candidate ranking. The normalized image kernel "
                     "uses only available views. Exclude added studies with duplicate text in each held fold.",
        "selection": "Compare paired and augmented on each of three TRAIN folds and report all frozen "
                     "matched VAL pairs. Use both predeclared thresholds for TEST consideration.",
    })
    train_rows, train = core("train")
    train_graphs = graph_bank(train_rows, "train")
    extra_rows, extra, extra_graphs = load_extra()
    logs = []
    for fold, (tr, va) in enumerate(train_folds(train_rows), 1):
        tr_rows, va_rows = (train_rows.iloc[x].reset_index(drop=True) for x in (tr, va))
        a, b = take(train, tr), take(train, va)
        ga, gb = ([train_graphs[i] for i in index] for index in (tr, va))
        baseline = score(base_weight(fold, device="cpu"), b["views"], b["text"])
        table = run_partition(tr_rows, va_rows, a, b, ga, gb, extra_rows, extra, extra_graphs, baseline,
                              direct, joint, f"train_fold_{fold}", None)
        logs.append(table)
        save_table(table, out / f"fold{fold}.csv")
        print(f"Augmented report utility TRAIN fold {fold}: {table.extra_studies.max()} extra studies", flush=True)
    save_table(pd.concat(logs, ignore_index=True), out / "inner_folds.csv")
    val_rows, val = core("val")
    val_graphs = graph_bank(val_rows, "val")
    keep = np.flatnonzero(~(train_rows.group_id.isin(val_rows.group_id)
                           | train_rows.report_group.isin(val_rows.report_group)))
    base = score(base_weight(device="cpu"), val["views"], val["text"])
    table = run_partition(train_rows.iloc[keep].reset_index(drop=True), val_rows, take(train, keep),
                          val, [train_graphs[i] for i in keep], val_graphs, extra_rows, extra, extra_graphs,
                          base, direct, joint, "val", out)
    save_table(table, out / "val.csv")
    print(table.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
