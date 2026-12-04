"""Independent BERTScore on actual Top-1 reports; never used as a reranker."""

import gc
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download

from .semantic import _digest
from .utils import device, save_json


def evaluate_bertscore(cfg, bundle, *, output_dir=None):
    """Score reference/Top-1 text pairs with a separate frozen RoBERTa model.

    Args:
    - cfg: BERTScore model, layer, batch size and cache settings.
    - bundle: Named retrieval results containing per-query report tables.

    Returns:
    - Per-method mean BERTScore precision, recall and F1. Scores are raw,
      without IDF or baseline rescaling, and are not clinical accuracies.
      Saves per-query scores and caches repeated text pairs across methods.
    """
    try:
        from bert_score import BERTScorer
    except ImportError as error:
        raise ImportError("Install requirements.txt (bert-score==0.3.13), then restart the kernel") from error
    if cfg.bertscore_batch_size < 1 or cfg.bertscore_num_layers < 1:
        raise ValueError("Invalid BERTScore settings")
    settings = {"repo": cfg.bertscore_model_repo, "requested_revision": cfg.bertscore_model_revision,
                "num_layers": cfg.bertscore_num_layers, "idf": False,
                "rescale_with_baseline": False, "use_fast_tokenizer": False,
                "versions": {name: importlib.metadata.version(name)
                             for name in ("bert-score", "transformers", "torch")}}
    cache_dir = cfg.output_dir / "report_metrics" / _digest(settings)
    protocol_path = cache_dir / "protocol.json"
    saved = json.loads(protocol_path.read_text(encoding="utf-8")) if protocol_path.exists() else None
    snapshot = snapshot_download(cfg.bertscore_model_repo,
        revision=saved["resolved_revision"] if saved else cfg.bertscore_model_revision,
        cache_dir=str(cfg.model_dir / "hf_cache"),
        allow_patterns=["config.json", "model.safetensors", "tokenizer*", "vocab.json",
                        "vocab.txt", "merges.txt", "special_tokens_map.json"])
    protocol = {**settings, "resolved_revision": Path(snapshot).name,
                "input": "actual Top-1 report vs reference; tokenizer truncation applies",
                "role": "independent evaluator, never a training target or selection metric"}
    if saved is not None and saved != protocol:
        raise ValueError("BERTScore evaluation protocol changed")
    save_json(protocol, protocol_path)
    scores_path = cache_dir / "pairs.json"
    cached = json.loads(scores_path.read_text(encoding="utf-8")) if scores_path.exists() else {}
    pairs = {}
    for frame in bundle["report_queries"].values():
        for ref, pred in zip(frame.reference_report, frame.retrieved_report):
            pairs[_digest([ref, pred])] = (ref, pred)
    pending = [(key, pair) for key, pair in pairs.items() if key not in cached]
    if pending:
        scorer = BERTScorer(model_type=snapshot, num_layers=cfg.bertscore_num_layers,
                           batch_size=cfg.bertscore_batch_size, device=str(device()),
                           idf=False, rescale_with_baseline=False, use_fast_tokenizer=False)
        try:
            for start in range(0, len(pending), 128):
                chunk = pending[start:start + 128]
                precision, recall, f1 = scorer.score([pair[1] for _, pair in chunk],
                                                    [pair[0] for _, pair in chunk],
                                                    batch_size=cfg.bertscore_batch_size)
                for index, (key, _) in enumerate(chunk):
                    value = [float(precision[index]), float(recall[index]), float(f1[index])]
                    if not np.isfinite(value).all():
                        raise FloatingPointError("Nonfinite BERTScore")
                    cached[key] = value
                save_json(cached, scores_path)
        finally:
            del scorer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    directory = Path(output_dir) if output_dir is not None else cfg.output_dir / bundle["split"]
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for name, frame in bundle["report_queries"].items():
        values = np.asarray([cached[_digest([ref, pred])]
                             for ref, pred in zip(frame.reference_report, frame.retrieved_report)])
        if values.shape != (len(frame), 3) or not np.isfinite(values).all():
            raise ValueError("Corrupt BERTScore cache")
        scored = frame.copy()
        columns = ["BERTScore_P", "BERTScore_R", "BERTScore_F1"]
        scored[columns] = values
        scored.to_csv(directory / f"{name}_report_scores.csv", index=False)
        records.append({"method": name, **dict(zip(columns, values.mean(axis=0).tolist()))})
    table = pd.DataFrame(records)
    table.to_csv(directory / "bertscore_comparison.csv", index=False)
    save_json(protocol, directory / "bertscore_protocol.json")
    return table
