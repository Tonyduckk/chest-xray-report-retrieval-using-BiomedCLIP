"""Confirm the validation-qualified specialist router on the historical TEST protocol."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from confirm import GRAPH_FIELDS, baseline_records, load_test_assets, measure_labels, pair_summary, paired_ci
from data import CFG, ROOT, RUN, TRAIN_LABELS, base_weight, core, eligible, file_hash, graph_bank, read, save_table, score, seal
from retrieval.final_model import FINAL_PROTOCOL_SHA256, final_model_info
from specialist_router import EXPERTS, expert_bank, load_extra, route, take


def run():
    root = RUN / "specialist_router"
    out = root / "test"
    val_summary = pd.read_csv(root / "val.csv").set_index("method").loc["router"]
    if val_summary.clinical < .50 or val_summary.radgraph_er < .35:
        raise ValueError("The locked VAL router did not meet both goals")
    lock = read(root / "selection.json")
    if file_hash(root / "protocol.json") != lock["protocol_sha256"]:
        raise ValueError("The router selection protocol changed")
    direct = read(RUN / "pair_utility/selection.json")["chosen"]
    joint = read(RUN / "joint_utility/selection.json")
    router = joblib.load(root / "router.joblib")
    tr, bank = core("train")
    train_graphs = graph_bank(tr, "train")
    index = pd.Index(tr.uid).get_indexer(lock["paired_uids"])
    if (index < 0).any() or len(np.unique(index)) != len(index):
        raise ValueError("The frozen training cohort has missing or repeated studies")
    ar = tr.iloc[index]
    a = take(bank, index)
    ga = [train_graphs[i] for i in index]
    xr, xb, xg = load_extra()
    val_rows, bv = core("val")
    gv = graph_bank(val_rows, "val")
    w = base_weight(device="cpu")
    val_base = score(w, bv["views"], bv["text"])
    val_bank = expert_bank(ar, val_rows, a, bv, ga, gv, xr, xb, xg, val_base, direct, joint)
    val_top, val_routes = route(router, val_bank)
    recorded = pd.read_csv(root / "val_pairs.csv", dtype=str)
    if (recorded.query_uid.tolist() != val_rows.uid.tolist()
            or recorded.top1_uid.tolist() != val_rows.uid.iloc[val_top].tolist()
            or recorded.expert.tolist() != np.asarray(EXPERTS)[val_routes].tolist()):
        raise ValueError("The locked router could not reproduce its saved VAL rankings")
    sources = [Path(__file__).with_name(name) for name in ("confirm_router.py", "specialist_router.py",
               "augment_utility.py", "pair_utility.py", "joint_utility.py", "learned_ranker.py",
               "graph_atoms.py", "data.py", "confirm.py")]
    assets = [root / name for name in ("selection.json", "protocol.json", "router.joblib", "val.csv", "val_pairs.csv")]
    assets += [RUN / "pair_utility/selection.json", RUN / "joint_utility/selection.json",
               RUN / "single_view/labels.complete.json", CFG.manifest_path, CFG.feature_dir / "train.npz",
               CFG.output_dir / "runs/radgraph_guided_20261125/train_graphs.json", TRAIN_LABELS,
               final_model_info()["checkpoint"]]
    out.mkdir(exist_ok=True)
    seal(out / "protocol.json", {
        "historical_test_protocol_sha256": FINAL_PROTOCOL_SHA256,
        "selection": "Evaluate one TRAIN-selected router after the frozen candidate met both goals in VAL "
                     "and its saved VAL assignments were reproduced exactly.",
        "methods": ["Final D", "Specialist Router"],
        "val": {"clinical": float(val_summary.clinical), "RadGraph_ER_F1": float(val_summary.radgraph_er)},
        "goals": {"clinical": .50, "RadGraph_ER_F1": .35},
        "gallery": "Original 507-query historical cohort, matching eligibility and Top-1 tie handling.",
        "assets": {str(path.relative_to(ROOT)): file_hash(path) for path in sources + assets},
    })
    frontal, lateral, labels, graph_by_text, reward, protocol, _ = load_test_assets()
    rows = frontal.rows
    b = {"views": np.stack([frontal.images, lateral.images], axis=1), "text": frontal.texts, "labels": labels}
    gb = [graph_by_text[text] for text in rows.report]
    base = score(w, b["views"], b["text"])
    test_bank = expert_bank(ar, rows, a, b, ga, gb, xr, xb, xg, base, direct, joint)
    top, routes = route(router, test_bank)
    if test_bank[-1] != val_bank[-1] or not eligible(rows, rows)[np.arange(len(top)), top].all():
        raise ValueError("TEST retrieval deviated from the training set or gallery rules")
    original, original_events, original_graph, _, _ = baseline_records(rows, labels)
    events = measure_labels(labels, top)
    values = np.asarray([reward(gb[j], gb[i], "all") for i, j in enumerate(top)])
    graph = pd.DataFrame(values, columns=GRAPH_FIELDS)
    if (values.shape != (len(rows), len(GRAPH_FIELDS)) or not np.isfinite(values).all()
            or not np.allclose(graph.RadGraph_ER_F1, test_bank[5][np.arange(len(top)), top], atol=1e-7)):
        raise ValueError("Frozen TEST RadGraph annotations or scores are misaligned")
    baseline = dict(method="Final D", **original["D"], **original_graph["D"][GRAPH_FIELDS].mean().to_dict())
    candidate = dict(method="Specialist Router", **pair_summary(events, top, rows), **graph.mean().to_dict())
    summary = pd.DataFrame([baseline, candidate])
    ci = paired_ci(rows, original_events["D"], events, original_graph["D"].RadGraph_ER_F1.to_numpy(),
                   graph.RadGraph_ER_F1.to_numpy(), protocol["bootstrap"])
    predictions = pd.DataFrame(dict(query_uid=rows.uid, top1_uid=rows.uid.iloc[top].to_numpy(),
                                    expert=np.asarray(EXPERTS)[routes]))
    save_table(summary, out / "comparison.csv")
    save_table(ci, out / "paired_95ci.csv")
    save_table(predictions.join(graph), out / "top1.csv")
    print(summary.round(6).to_string(index=False), flush=True)
    print(ci.round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
