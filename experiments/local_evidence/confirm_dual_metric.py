"""Verify the TRAIN-selected image metric and transfer rule against the original TEST."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from confirm import GRAPH_FIELDS, baseline_records, load_test_assets, measure_labels, pair_summary, paired_ci
from data import (CFG, ROOT, TRAIN_LABELS, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  read, save_table, score, seal)
from dual_metric_neighbors import OUT, SETTINGS, components, rank
from neighbor_reports import unit
from retrieval.final_model import FINAL_PROTOCOL_SHA256, final_model_info


def predict(package, a, b, ga, gb, rows, base, config):
    def latent(bank):
        x = bank["views"].reshape(len(bank["views"]), -1)
        basis = package["pca"].numpy().T
        return torch.from_numpy(unit(x @ basis - package["mean"].numpy() @ basis))
    with torch.inference_mode(), threadpool_limits(limits=2):
        train, gallery = latent(a), latent(b)
        similarity = {}
        for kind, matrix in package["heads"].items():
            p, q = [F.normalize(F.linear(x, matrix), dim=-1).numpy() for x in (train, gallery)]
            similarity[kind] = p @ p.T, q @ p.T
        n = len(ga)
        exact = graph_rewards(ga + gb)[:n, n:]
        parts = components(similarity, a["labels"], b["labels"], exact)
    k, smoothing, weights = config
    return rank(parts[k, smoothing], weights, base, eligible(rows, rows))


def run():
    torch.set_num_threads(2)
    selection = read(OUT / "selection.json")
    val = pd.read_csv(OUT / "val.csv")
    matches = val[(val.id >= 0) & (val.clinical >= .50) & (val.radgraph_er >= .35)]
    if selection["protocol_sha256"] != file_hash(OUT / "protocol.json") or len(matches) != 1:
        raise ValueError("Expected exactly one locked model satisfying both VAL targets")
    chosen = matches.iloc[0]
    model, index = chosen.method, int(chosen.id)
    if selection["settings"][model] != index:
        raise ValueError("The VAL results do not match the TRAIN-selected model")
    config = SETTINGS[index]
    saved = torch.load(OUT / "projection.pt", map_location="cpu", weights_only=True)
    tr, train = core("train")
    train_graph = graph_bank(tr, "train")
    indices = pd.Index(tr.uid).get_indexer(selection["train_uids"])
    if (indices < 0).any() or len(np.unique(indices)) != len(indices):
        raise ValueError("Frozen TRAIN IDs could not be loaded")
    a = {k: v[indices] for k, v in train.items()}
    ga = [train_graph[i] for i in indices]
    vr, b = core("val")
    gb = graph_bank(vr, "val")
    w = base_weight(device="cpu")
    base = score(w, b["views"], b["text"])
    top = predict(saved, a, b, ga, gb, vr, base, config)
    recorded = pd.read_csv(OUT / f"{model}_val_pairs.csv", dtype=str)
    if recorded.query_uid.tolist() != vr.uid.tolist() or recorded.top1_uid.tolist() != vr.uid.iloc[top].tolist():
        raise ValueError("Frozen model could not reproduce its saved VAL rankings")
    directory = OUT / "test"
    directory.mkdir(exist_ok=True)
    assets = [OUT / name for name in ("protocol.json", "projection.pt", "selection.json", "val.csv",
                                     f"{model}_val_pairs.csv")]
    assets += [Path(__file__).with_name(p) for p in ("confirm_dual_metric.py", "dual_metric_neighbors.py",
               "supervised_neighbors.py", "neighbor_reports.py", "data.py", "confirm.py")]
    assets += [CFG.manifest_path, CFG.feature_dir / "train.npz", TRAIN_LABELS, final_model_info()["checkpoint"],
               CFG.output_dir / "runs/radgraph_guided_20261125/train_graphs.json"]
    seal(directory / "protocol.json", {
        "historical_test_protocol_sha256": FINAL_PROTOCOL_SHA256,
        "selection": "Only the TRAIN-selected result reaching both targets on VAL, after full VAL ranking reproduction.",
        "val": {"clinical": float(chosen.clinical), "RadGraph_ER_F1": float(chosen.radgraph_er)},
        "config": [config[0], config[1], list(config[2])],
        "assets": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in assets},
    })
    f, l, tags, source, reward, protocol, _ = load_test_assets()
    rows = f.rows
    b = {"views": np.stack([f.images, l.images], axis=1), "text": f.texts, "labels": tags}
    gb = [source[text] for text in rows.report]
    base = score(w, b["views"], b["text"])
    top = predict(saved, a, b, ga, gb, rows, base, config)
    if not eligible(rows, rows)[np.arange(len(top)), top].all():
        raise ValueError("Predictions were outside the fixed eligible gallery")
    baseline, orig_events, orig_graph, _, _ = baseline_records(rows, tags)
    events = measure_labels(tags, top)
    quality = np.asarray([reward(gb[j], gb[i], "all") for i, j in enumerate(top)])
    if quality.shape != (len(rows), len(GRAPH_FIELDS)) or not np.isfinite(quality).all():
        raise ValueError("Official RadGraph scoring failed")
    by_graph = pd.DataFrame(quality, columns=GRAPH_FIELDS)
    summary = pd.DataFrame([
        dict(method="Final D", **baseline["D"], **orig_graph["D"][GRAPH_FIELDS].mean().to_dict()),
        dict(method="metric_ridge", **pair_summary(events, top, rows), **by_graph.mean().to_dict()),
    ])
    ci = paired_ci(rows, orig_events["D"], events, orig_graph["D"].RadGraph_ER_F1.to_numpy(),
                   by_graph.RadGraph_ER_F1.to_numpy(), protocol["bootstrap"])
    scored = pd.DataFrame(dict(query_uid=rows.uid, top1_uid=rows.uid.iloc[top].to_numpy())).join(by_graph)
    save_table(summary, directory / "comparison.csv")
    save_table(ci, directory / "paired_95ci.csv")
    save_table(scored, directory / "top1.csv")
    print(summary.round(6).to_string(index=False), flush=True)
    print(ci.round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
