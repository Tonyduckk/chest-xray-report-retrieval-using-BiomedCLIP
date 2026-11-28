"""Annotate TRAIN reports using the exact local RadGraph-XL runtime and weights."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs/dual_view_retrieval"
RUN = OUTPUTS / "runs/radgraph_guided_20261125"
ARCHIVE = ROOT / "history/2026-11-09_before_D_semantic"
MANIFEST = OUTPUTS / "manifest.csv"


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path):
    return Path(path).read_text(encoding="utf-8")


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)


def train_rows():
    table = pd.read_csv(MANIFEST, dtype=str, keep_default_na=False)
    rows = table.loc[table.split.eq("train")].reset_index(drop=True)
    if rows.empty or rows.uid.duplicated().any() or rows.report.str.strip().eq("").any():
        raise ValueError("Invalid TRAIN manifest")
    return rows


def long_source(path):
    # Some archived tokenizer paths exceed the standard Windows path limit.
    absolute = path.resolve()
    return Path("\\\\?\\" + str(absolute)) if os.name == "nt" else absolute


@contextmanager
def scratch_workspace():
    parent = ROOT.parent.resolve()
    directory = parent / ("rg_work_" + uuid4().hex[:8])
    directory.mkdir()
    try:
        yield directory
    finally:
        if directory.is_symlink() or directory.resolve().parent != parent:
            raise ValueError("Invalid RadGraph workspace path")
        shutil.rmtree(directory)


def stage(stage_root):
    saved = ARCHIVE / "artifacts"
    runtime = saved / "external/RadGraph_v4"
    model = saved / "models/radgraph_v4"
    provenance = json.loads(read_json(model / "assets.complete.json"))
    source_manifest = runtime / "runtime.provenance.json"
    if file_digest(source_manifest) != provenance["runtime_manifest_sha256"]:
        raise ValueError("Unexpected archived RadGraph runtime")
    stage_runtime = stage_root / "external/RadGraph_v4/runtime"
    shutil.copytree(long_source(runtime / "runtime"), stage_runtime,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name, digest in json.loads(read_json(source_manifest))["python_sources"].items():
        if file_digest(stage_runtime / name) != digest:
            raise ValueError(f"Archived RadGraph source differs: {name}")

    stage_assets = stage_root / "assets"
    tokenizer = provenance["tokenizer"]
    repo = "models--" + tokenizer["repository"].replace("/", "--")
    root = Path("hf_home/hub") / repo
    snapshot = root / "snapshots" / tokenizer["resolved_revision"]
    requirements = {Path("radgraph-xl") / name: record for name,record in provenance["model_files"].items()}
    requirements.update({snapshot / name: record for name,record in tokenizer["files"].items()})
    for relative, record in requirements.items():
        destination = stage_assets / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(long_source(model / relative), destination)
        if destination.stat().st_size != record["size"] or file_digest(destination) != record["sha256"]:
            raise ValueError(f"Archived RadGraph asset differs: {relative}")
    refs = stage_assets / root / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text(tokenizer["resolved_revision"], encoding="utf-8")
    worker = stage_root / "scripts/radgraph_v4_worker.py"
    worker.parent.mkdir(parents=True)
    shutil.copyfile(ARCHIVE / "source/scripts/radgraph_v4_worker.py", worker)
    return worker, stage_assets, provenance


def main(cuda=0):
    rows = train_rows()
    train_hashes = [text_key(report) for report in rows.report]
    reports = dict(zip(train_hashes, rows.report))
    target = RUN / "train_graphs.json"
    marker = RUN / "train_graphs.complete.json"
    if marker.exists():
        meta = json.loads(read_json(marker))
        if (meta["annotation_sha256"] != file_digest(target)
                or meta["manifest_sha256"] != file_digest(MANIFEST)):
            raise ValueError("TRAIN graphs differ from their completion marker")
        print(f"Verified cached TRAIN graphs for {len(reports)} distinct reports.", flush=True)
        return
    with scratch_workspace() as stage_root:
        worker, assets, provenance = stage(stage_root)
        print(f"Annotating {len(reports)} distinct TRAIN reports ({len(rows)} studies).", flush=True)
        request, result = stage_root / "request.json", stage_root / "result.json"
        write_json(request, {"reports": list(reports.values())})
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        subprocess.run([sys.executable, str(worker), "--input", str(request), "--output", str(result),
                        "--asset-dir", str(assets), "--cuda", str(cuda)], cwd=stage_root, env=env, check=True)
        payload = json.loads(read_json(result))
        if (payload["report_hashes"] != list(reports)
                or len(payload["annotations"]) != len(reports)
                or any(not isinstance(annotation.get("entities"), dict) for annotation in payload["annotations"])):
            raise ValueError("RadGraph returned misaligned TRAIN annotations")
        write_json(target, dict(split="train", uids=rows.uid.tolist(), report_hashes=train_hashes,
                                annotations=dict(zip(reports, payload["annotations"]))))
        write_json(marker, dict(split="train", annotation_sha256=file_digest(target),
                               manifest_sha256=file_digest(MANIFEST), distinct_reports=len(reports),
                               assets=provenance, worker_sha256=file_digest(worker),
                               radgraph_version="0.1.18", transformers_version="4.39.3"))
    print(f"TRAIN annotation cache complete: {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", type=int, default=0)
    main(parser.parse_args().cuda)
