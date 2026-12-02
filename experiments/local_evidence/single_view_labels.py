"""Annotate the audited extra TRAIN reports with the existing frozen evaluators."""
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from experiments.radgraph_guided.prepare_graphs import (
    RUN as GRAPH_TRAIN, file_digest, scratch_workspace, stage, text_key, train_rows, write_json,
)
from retrieval.chexbert_assets import SOURCE_HASHES, TOKENIZER_REPO
from retrieval.clinical import _digest, label_reports
from retrieval.config import Config

CFG = Config()
OUT = CFG.output_dir / "runs/local_evidence_20261201/single_view"
LABELS = OUT / "labels.npz"
GRAPHS = OUT / "radgraph.json"
MARKER = OUT / "labels.complete.json"
SPLIT = "train_single_view"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_inputs():
    manifest = OUT / "manifest.csv"
    features = OUT / "train.npz"
    audit = read_json(OUT / "complete.json")
    if (audit["split"] != SPLIT or audit["manifest_sha256"] != file_digest(manifest)
            or audit["feature_sha256"] != file_digest(features)
            or audit["source_manifest_sha256"] != file_digest(CFG.manifest_path)):
        raise ValueError("Single-view inputs differ from the verified feature audit")
    rows = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    with np.load(features, allow_pickle=False) as archive:
        if (rows.uid.tolist() != archive["uids"].tolist() or rows.uid.duplicated().any()
                or not rows.split.eq("train").all() or len(rows) != audit["retained"]
                or not np.all(archive["view_mask"].sum(axis=1) == 1)):
            raise ValueError("Unaligned single-view TRAIN feature rows")
    if rows.report.str.strip().eq("").any():
        raise ValueError("Single-view labels require nonempty reports")
    return rows, audit


def chexbert(reports, workspace):
    """Run the existing evaluator with a private working cache."""
    repo = workspace / "cb"
    model_dir = workspace / "models"
    for name in SOURCE_HASHES:
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(CFG.chexbert_repo / name, target)
    tokenizer = "models--" + TOKENIZER_REPO.replace("/", "--")
    shutil.copytree(CFG.model_dir / "hf_cache" / tokenizer, model_dir / "hf_cache" / tokenizer)
    keys = {_digest(report) for report in reports}
    cache = CFG.model_dir / "chexbert_label_cache"
    reused = {}
    for protocol_path in cache.glob("*/protocol.json"):
        protocol = read_json(protocol_path)
        if protocol_path.parent.name != _digest(protocol):
            raise ValueError("CheXbert label cache has an invalid protocol fingerprint")
        previous = read_json(protocol_path.with_name("labels.json"))
        selected = {key: previous[key] for key in keys & previous.keys()}
        reused[protocol_path.parent.name] = len(selected)
        write_json(model_dir / "chexbert_label_cache" / protocol_path.parent.name / "labels.json", selected)
    config = replace(CFG, model_dir=model_dir, chexbert_repo=repo)
    labels, protocol = label_reports(config, list(reports), batch_size=8)
    return labels, protocol, reused.get(_digest(protocol), 0)


def prior_graphs():
    target = GRAPH_TRAIN / "train_graphs.json"
    marker = read_json(GRAPH_TRAIN / "train_graphs.complete.json")
    prior = read_json(target)
    rows = train_rows()
    hashes = [text_key(report) for report in rows.report]
    if (marker["manifest_sha256"] != file_digest(CFG.manifest_path)
            or marker["annotation_sha256"] != file_digest(target)
            or prior["split"] != "train" or prior["uids"] != rows.uid.tolist()
            or prior["report_hashes"] != hashes or set(prior["annotations"]) != set(hashes)):
        raise ValueError("Unverified prior TRAIN graph cache")
    return prior["annotations"], marker


def radgraph(reports, workspace, prior, protocol):
    annotations = {key: prior[key] for key in reports.keys() & prior.keys()}
    reused = len(annotations)
    pending = {key: report for key, report in reports.items() if key not in annotations}
    if pending:
        worker, assets, provenance = stage(workspace)
        if provenance != protocol["assets"] or file_digest(worker) != protocol["worker_sha256"]:
            raise ValueError("RadGraph assets or worker differ from the cached TRAIN evaluator")
        request = workspace / "single_view_request.json"
        result = workspace / "single_view_result.json"
        write_json(request, {"reports": list(pending.values())})
        print(f"RadGraph-XL: infer {len(pending)}, reuse {reused} prior TRAIN reports", flush=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([sys.executable, str(worker), "--input", str(request), "--output", str(result),
                        "--asset-dir", str(assets), "--cuda", "0"], cwd=workspace, env=env, check=True)
        output = read_json(result)
        if output["report_hashes"] != list(pending):
            raise ValueError("RadGraph returned mismatched single-view report hashes")
        annotations.update(zip(pending, output["annotations"], strict=True))
    if set(annotations) != set(reports) or any(
            not isinstance(record.get("entities"), dict) for record in annotations.values()):
        raise ValueError("Invalid single-view graph annotations")
    return {key: annotations[key] for key in reports}, reused


def verify_outputs(uids, hashes, identity):
    if not MARKER.exists():
        return False
    record = read_json(MARKER)
    if any(record.get(key) != value for key, value in identity.items()):
        raise ValueError("Existing single-view label completion marker has different inputs")
    if (record["labels_sha256"] != file_digest(LABELS)
            or record["annotation_sha256"] != file_digest(GRAPHS)):
        raise ValueError("Single-view annotation files differ from completion marker")
    with np.load(LABELS, allow_pickle=False) as archive:
        labels = archive["chexbert"]
        if (archive["uids"].tolist() != uids or archive["report_hashes"].tolist() != hashes
                or labels.shape != (len(uids), 13) or not np.isin(labels, [0, 1, 2, 3]).all()):
            raise ValueError("Single-view CheXbert labels differ from expected TRAIN order")
    graphs = read_json(GRAPHS)
    if (graphs["split"] != SPLIT or graphs["uids"] != uids or graphs["report_hashes"] != hashes
            or set(graphs["annotations"]) != set(hashes)):
        raise ValueError("Single-view RadGraph annotations differ from expected TRAIN order")
    return True


def main():
    torch.set_num_threads(3)
    rows, audit = verified_inputs()
    texts = rows.report.tolist()
    uids, hashes = rows.uid.tolist(), [text_key(t) for t in texts]
    unique = dict(zip(hashes, texts, strict=True))
    identity = {key: audit[key] for key in ("split", "manifest_sha256", "feature_sha256")}
    if verify_outputs(uids, hashes, identity):
        print(f"Verified cached labels for {len(uids)} single-view TRAIN reports.", flush=True)
        return
    prior, graph_protocol = prior_graphs()
    with scratch_workspace() as workspace:
        print(f"CheXbert: label {len(unique)} distinct single-view TRAIN reports", flush=True)
        labels, clinical_protocol, clinical_reused = chexbert(texts, workspace)
        annotations, graph_reused = radgraph(unique, workspace, prior, graph_protocol)
    pending = LABELS.with_suffix(".tmp")
    with pending.open("wb") as stream:
        np.savez(stream, uids=np.asarray(uids), report_hashes=np.asarray(hashes),
                 chexbert=labels[:, :13].astype(np.uint8))
    pending.replace(LABELS)
    write_json(GRAPHS, dict(split=SPLIT, uids=uids, report_hashes=hashes, annotations=annotations))
    write_json(MARKER, dict(identity, labels_sha256=file_digest(LABELS),
                           annotation_sha256=file_digest(GRAPHS), extractor_sha256=file_digest(__file__),
                           studies=len(rows), distinct_reports=len(unique),
                           chexbert_reused=clinical_reused, radgraph_reused=graph_reused,
                           chexbert_protocol=clinical_protocol, radgraph_protocol=graph_protocol))
    verify_outputs(uids, hashes, identity)
    print(f"Saved CheXbert and RadGraph annotations for {len(rows)} single-view TRAIN reports.", flush=True)


if __name__ == "__main__":
    main()
