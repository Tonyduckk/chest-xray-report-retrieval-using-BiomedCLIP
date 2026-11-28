"""Official RadGraph scores from verified, already-extracted VAL report graphs."""
import hashlib
import importlib.util
import json

import numpy as np
import pandas as pd

from .config import PROJECT_DIR
from .utils import file_hash


REWARD_SHA256 = "9a80881d4185044fdbc585a37c9d232b34be3a50322eb66f47241aadb478340f"


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def score_radgraph(cfg, frames):
    """Compare actual Top-1 reports without an encoder, worker or new inference.

    The cached protocol is VAL queries against VAL reports. RG_ER matches
    entities/states plus relation existence; complete adds relation/target text.
    Neither score proves clinical equivalence or verifies the input radiograph.
    """
    directory = cfg.output_dir / "report_features" / "radgraph_xl_v4"
    cache_path = directory / "val.annotations.json"
    marker = json.loads((directory / "val.complete.json").read_text(encoding="utf-8"))
    if file_hash(cache_path) != marker["annotation_sha256"]:
        raise ValueError("RadGraph annotations differ from their complete marker")
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    identity = payload["identity"]
    rows = pd.read_csv(cfg.manifest_path, dtype=str, keep_default_na=False)
    rows = rows.loc[rows.split.eq("val")].reset_index(drop=True)
    if (identity["split"] != "val" or identity["manifest_sha256"] != file_hash(cfg.manifest_path)
            or identity["uids"] != rows.uid.tolist()
            or identity["report_hashes"] != [_text_hash(text) for text in rows.report]
            or _digest(identity) != marker["identity_sha256"]):
        raise ValueError("RadGraph cache and current VAL reports do not match")
    reward_path = PROJECT_DIR / "external" / "RadGraph_metrics" / "rewards.py"
    if file_hash(reward_path) != REWARD_SHA256:
        raise ValueError("The official RadGraph scoring source changed")
    spec = importlib.util.spec_from_file_location("_official_radgraph_rewards", reward_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reports = dict(zip(rows.uid, rows.report))
    graphs = {uid: payload["annotations"][_text_hash(text)] for uid, text in reports.items()}
    names = ["RadGraph_E_F1", "RadGraph_ER_F1", "RadGraph_complete_F1"]
    summaries, per_query = [], {}
    for method, frame in frames.items():
        if (frame.query_uid.astype(str).tolist() != rows.uid.tolist()
                or frame.reference_report.tolist() != rows.report.tolist()
                or any(reports.get(str(uid)) != text for uid, text in
                       zip(frame.top1_uid, frame.retrieved_report))):
            raise ValueError(f"{method}: report pairs do not match the VAL gallery")
        values = np.asarray([module.compute_reward(graphs[str(candidate)], graphs[str(query)], "all")
                             for query, candidate in zip(frame.query_uid, frame.top1_uid)], dtype=float)
        if values.shape != (len(rows), 3) or not np.isfinite(values).all():
            raise ValueError("Invalid RadGraph score shape or value")
        summaries.append({"method": method, **dict(zip(names, values.mean(axis=0)))})
        per_query[method] = pd.DataFrame(values, columns=names).assign(query_uid=rows.uid)
    table = pd.DataFrame(summaries)
    table.attrs["protocol"] = {
        "annotation_sha256": marker["annotation_sha256"], "reward_sha256": REWARD_SHA256,
        "annotation_identity": identity, "queries": len(rows), "split": "val",
        "role": "post-hoc; no ranking, training or checkpoint selection",
        "metric": "official radgraph 0.1.18 compute_reward(all), mean over queries",
        "limitation": "Exact-token automated report agreement; ER is partial, not full clinical equivalence",
    }
    table.attrs["per_query"] = per_query
    return table
