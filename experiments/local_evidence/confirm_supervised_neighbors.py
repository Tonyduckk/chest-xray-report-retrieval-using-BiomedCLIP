"""Verify the frozen supervised image-neighbor model on the original TEST cohort."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F

from confirm import GRAPH_FIELDS, baseline_records, load_test_assets, measure_labels, pair_summary, paired_ci
from data import (CFG, ROOT, RUN, TRAIN_LABELS, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  read, save_table, score, seal, shortlist)
from neighbor_reports import clinical_reward, unit
from retrieval.final_model import FINAL_PROTOCOL_SHA256, final_model_info
from supervised_neighbors import SETTINGS, neighbor_mass


METHOD = "supervised_neighbors"
SOURCE = RUN.parent / "supervised_neighbors_20261201"


def retrieve(package, train, gallery, rows, train_graphs, gallery_graphs, base):
    spec = package["settings"][METHOD]
    head, neighbors, weights = spec
    mean = package["mean"].numpy()
    projection = package["components"].numpy()
    a, b = [h["views"].reshape(len(h["views"]), -1) for h in (train, gallery)]
    x, y = [torch.from_numpy(unit(h @ projection.T - mean @ projection.T)) for h in (a, b)]
    with torch.inference_mode():
        s, t = [F.normalize(F.linear(u, package["weights"][head]), dim=1) for u in (x, y)]
        similarity = (t @ s.T).numpy()
    votes = neighbor_mass(similarity, *neighbors)
    references = graph_rewards(train_graphs + gallery_graphs)[:len(train_graphs), len(train_graphs):]
    compatibility = clinical_reward(train["labels"], gallery["labels"])
    base_weight, graph_weight, clinic_weight = weights
    values = base_weight * base + graph_weight * (votes @ references) + clinic_weight * (votes @ compatibility)
    return shortlist(values, eligible(rows, rows), 1)[:, 0]


def run():
    torch.set_num_threads(2)
    package = torch.load(SOURCE / "metric.pt", map_location="cpu", weights_only=True)
    locked = read(SOURCE / "selection.json")
    if (locked["protocol_sha256"] != file_hash(SOURCE / "protocol.json")
            or package["settings"][METHOD] != SETTINGS[locked["selected"][METHOD]]
            or read(SOURCE / "protocol.json")["manifest"] != file_hash(CFG.manifest_path)):
        raise ValueError("Selected image projection no longer matches TRAIN selection")
    passed = pd.read_csv(SOURCE / "val.csv").set_index("method").loc[METHOD]
    if passed.clinical < .50 or passed.radgraph_er < .35:
        raise ValueError("Validation did not meet both locked requirements")
    rows, training = core("train")
    graph = graph_bank(rows, "train")
    ids = pd.Index(rows.uid).get_indexer(package["train_uids"])
    if (ids < 0).any() or len(np.unique(ids)) != len(ids):
        raise ValueError("Training IDs changed")
    train = {key: value[ids] for key, value in training.items()}
    ga = [graph[i] for i in ids]
    weight = base_weight(device="cpu")
    vr, val = core("val")
    vg = graph_bank(vr, "val")
    baseline = score(weight, val["views"], val["text"])
    with threadpool_limits(limits=2):
        val_top = retrieve(package, train, val, vr, ga, vg, baseline)
    original_val = pd.read_csv(SOURCE / f"{METHOD}_val_pairs.csv", dtype=str)
    if (original_val.query_uid.tolist() != vr.uid.tolist()
            or original_val.top1_uid.tolist() != vr.uid.iloc[val_top].tolist()):
        raise ValueError("Serialized model did not reproduce all locked VAL rankings")
    assets = [SOURCE / name for name in ("metric.pt", "selection.json", "protocol.json", "val.csv",
                                         f"{METHOD}_val_pairs.csv")]
    assets += [Path(__file__).with_name(name) for name in
               ("confirm_supervised_neighbors.py", "supervised_neighbors.py", "neighbor_reports.py",
                "utility_calibration.py", "data.py", "confirm.py")]
    assets += [CFG.manifest_path, CFG.feature_dir / "train.npz", TRAIN_LABELS,
               CFG.output_dir / "runs/radgraph_guided_20261125/train_graphs.json",
               final_model_info()["checkpoint"]]
    folder = SOURCE / "test"
    folder.mkdir(exist_ok=True)
    seal(folder / "protocol.json", {
        "historical_test_protocol_sha256": FINAL_PROTOCOL_SHA256,
        "selection": "The supervised family was chosen using TRAIN folds. The locked model independently "
                     "passed both thresholds on VAL and reproduced all its saved rankings before TEST.",
        "setting": [list(x) for x in package["settings"][METHOD]],
        "validation": {"clinical": float(passed.clinical), "radgraph": float(passed.radgraph_er)},
        "same_gallery": "Locked historical Top-1 eligible candidate report gallery, 507 studies.",
        "assets": {p.relative_to(ROOT).as_posix(): file_hash(p) for p in assets},
    })
    frontal, lateral, labels, saved_graphs, reward, protocol, _ = load_test_assets()
    test_rows = frontal.rows
    test = {"views": np.stack([frontal.images, lateral.images], axis=1),
            "text": frontal.texts, "labels": labels}
    gb = [saved_graphs[text] for text in test_rows.report]
    base = score(weight, test["views"], test["text"])
    with threadpool_limits(limits=2):
        top = retrieve(package, train, test, test_rows, ga, gb, base)
    if not eligible(test_rows, test_rows)[np.arange(len(top)), top].all():
        raise ValueError("Selected an excluded candidate report")
    original, original_events, original_graphs, _, _ = baseline_records(test_rows, labels)
    events = measure_labels(labels, top)
    measured = np.asarray([reward(gb[j], gb[i], "all") for i, j in enumerate(top)])
    if measured.shape != (len(test_rows), len(GRAPH_FIELDS)) or not np.isfinite(measured).all():
        raise ValueError("Invalid official TEST graph scores")
    graph = pd.DataFrame(measured, columns=GRAPH_FIELDS)
    changed = dict(method=METHOD, **pair_summary(events, top, test_rows), **graph.mean().to_dict())
    before = dict(method="Final D", **original["D"], **original_graphs["D"][GRAPH_FIELDS].mean().to_dict())
    ci = paired_ci(test_rows, original_events["D"], events, original_graphs["D"].RadGraph_ER_F1.to_numpy(),
                   graph.RadGraph_ER_F1.to_numpy(), protocol["bootstrap"])
    predictions = pd.DataFrame(dict(query_uid=test_rows.uid, top1_uid=test_rows.uid.iloc[top].to_numpy()))
    table = pd.DataFrame([before, changed])
    save_table(table, folder / "comparison.csv")
    save_table(ci, folder / "paired_95ci.csv")
    save_table(predictions.join(graph), folder / "top1.csv")
    print(table.round(6).to_string(index=False), flush=True)
    print(ci.round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
