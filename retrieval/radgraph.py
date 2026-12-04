"""Extract local RadGraph-XL annotations and score eligible report pairs."""

from contextlib import redirect_stdout
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from uuid import uuid4

import numpy as np
import pandas as pd

from .config import PROJECT_DIR
from .utils import file_hash


REWARD_SHA256 = "9a80881d4185044fdbc585a37c9d232b34be3a50322eb66f47241aadb478340f"
WEIGHTS_REPO = "StanfordAIMI/RRG_scorers"
WEIGHTS_REVISION = "6646433b3ad83a10f6e141db76d0ece44312b236"
WEIGHTS_BUNDLE_SHA256 = "fadb5a3454e8996714b609e3105a07e447fa61aa88fffe966b650959475117b6"
WEIGHTS_SHA256 = "fdc4780bbeb7c2f9a2457ed20da842f80b2eaf057063e54951991645fa1d5464"


def _text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def score_radgraph(cfg, frames):
    """Compute official entity and relation F1 from local report graphs."""
    texts = dict.fromkeys(text for frame in frames.values()
                          for column in (frame.reference_report, frame.retrieved_report)
                          for text in column)
    cache = cfg.output_dir / "radgraph" / f"{WEIGHTS_BUNDLE_SHA256[:12]}_annotations.json"
    graphs = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() else {}
    pending = [text for text in texts if _text_hash(text) not in graphs]
    if pending:
        runtime = cfg.model_dir / "radgraph_runtime"
        if not (runtime / "radgraph").is_dir():
            raise FileNotFoundError(
                "Install requirements-radgraph.txt into models/radgraph_runtime as shown in README.md."
            )
        completed = subprocess.run(
            [sys.executable, "-m", "retrieval.radgraph", str(runtime),
             str(cfg.model_dir / "radgraph_assets")],
            cwd=PROJECT_DIR, input=json.dumps(pending), text=True, encoding="utf-8",
            capture_output=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        if completed.returncode:
            raise RuntimeError(f"The RadGraph-XL worker failed:\n{completed.stderr[-1800:]}")
        fresh = json.loads(completed.stdout)
        if len(fresh) != len(pending):
            raise ValueError("Expected one RadGraph annotation per input report.")
        graphs.update((_text_hash(text), graph) for text, graph in zip(pending, fresh))
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(f".{uuid4().hex}.pending")
        try:
            temporary.write_text(json.dumps(graphs), encoding="utf-8")
            temporary.replace(cache)
        finally:
            temporary.unlink(missing_ok=True)

    reward_source = PROJECT_DIR / "external" / "RadGraph_metrics" / "rewards.py"
    if file_hash(reward_source) != REWARD_SHA256:
        raise ValueError("The official RadGraph scoring source changed.")
    spec = importlib.util.spec_from_file_location("_official_radgraph_rewards", reward_source)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    records = []
    for method, frame in frames.items():
        values = [scorer.compute_reward(graphs[_text_hash(hyp)], graphs[_text_hash(ref)], "all")
                  for ref, hyp in zip(frame.reference_report, frame.retrieved_report)]
        e, er, complete = np.mean(values, axis=0)
        records.append({"method": method, "RadGraph_E_F1": e,
                        "RadGraph_ER_F1": er, "RadGraph_complete_F1": complete})
    return pd.DataFrame(records)


def _annotate(runtime, assets, reports):
    # The worker sees the RadGraph dependencies before the main environment.
    sys.path.insert(0, str(runtime))
    hub_cache = assets / "hf_home" / "hub"
    os.environ["HF_HOME"] = str(hub_cache.parent)
    os.environ["HF_HUB_CACHE"] = str(hub_cache)
    os.environ["TRANSFORMERS_CACHE"] = str(hub_cache)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from filelock import FileLock
    from huggingface_hub import hf_hub_download
    from radgraph import RadGraph
    import torch

    if (importlib.metadata.version("radgraph"), importlib.metadata.version("transformers")) != (
        "0.1.18", "4.39.3"
    ):
        raise RuntimeError("Install the isolated RadGraph-XL versions in requirements-radgraph.txt.")
    model_path = assets / "radgraph-xl"
    assets.mkdir(parents=True, exist_ok=True)
    with FileLock(str(assets / "radgraph-xl.lock")):
        required = ["config.json", "weights.th", "vocabulary/non_padded_namespaces.txt",
                    "vocabulary/radgraph-xl__ner_labels.txt", "vocabulary/radgraph-xl__relation_labels.txt"]
        if (not all((model_path / name).is_file() for name in required)
                or file_hash(model_path / "weights.th") != WEIGHTS_SHA256):
            downloaded = hf_hub_download(WEIGHTS_REPO, filename="radgraph-xl.tar.gz",
                                         revision=WEIGHTS_REVISION, cache_dir=str(hub_cache))
            if file_hash(downloaded) != WEIGHTS_BUNDLE_SHA256:
                raise ValueError("The downloaded RadGraph-XL bundle does not match the pinned weights.")
            model_path.mkdir(parents=True, exist_ok=True)
            with tarfile.open(downloaded, "r:gz") as bundle:
                bundle.extractall(model_path, filter="data")
    torch.set_num_threads(4)
    model = RadGraph(model_type="radgraph-xl", cuda=-1, model_cache_dir=str(assets),
                     tokenizer_cache_dir=str(hub_cache))
    model.requires_grad_(False).eval()
    annotations = []
    with torch.inference_mode():
        for start in range(0, len(reports), 8):
            chunk = reports[start:start + 8]
            result = model(chunk)
            annotations.extend(result[str(index)] for index in range(len(chunk)))
    return annotations


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        output = _annotate(Path(sys.argv[1]), Path(sys.argv[2]), json.load(sys.stdin))
    json.dump(output, sys.stdout)
