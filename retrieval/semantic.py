"""Independent frozen report teacher, pinned caches, and text-content metrics."""

import gc
import hashlib
import importlib.metadata
import json
import re

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

from .utils import device, file_hash, save_json


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _settings(cfg):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", cfg.semantic_cache_name):
        raise ValueError("Use a simple semantic_cache_name; no directory separators")
    if cfg.semantic_max_length < 2 or cfg.semantic_batch_size < 1:
        raise ValueError("Invalid teacher token limit or extraction batch size")
    return {"format": "report_teacher_v1", "manifest_sha256": file_hash(cfg.manifest_path),
            "repo": cfg.semantic_model_repo, "requested_revision": cfg.semantic_model_revision,
            "max_length": cfg.semantic_max_length, "pooling": "attention-mask mean, then L2"}


def _rows(cfg, split):
    if split not in ("train", "val", "test"):
        raise ValueError("Invalid report split")
    rows = pd.read_csv(cfg.manifest_path, dtype=str, keep_default_na=False)
    rows = rows.loc[rows.split.eq(split)].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"Empty {split} report split")
    return rows


def teacher_identity(cfg):
    """Read and validate the fixed teacher identity without loading a model.

    Args:
    - cfg: Configuration used to create the independent report cache.

    Returns:
    - Saved protocol; changed data/model settings raise instead of reusing it.
    """
    record = json.loads((cfg.semantic_dir / "protocol.json").read_text(encoding="utf-8"))
    if any(record.get(key) != value for key, value in _settings(cfg).items()):
        raise ValueError("Teacher settings/data changed; choose a new semantic_cache_name")
    return record


def load_report_features(cfg, split):
    """Load cached independent report vectors in exact manifest order.

    Args:
    - cfg: Teacher cache configuration.
    - split: train, val, or previously unlocked test.

    Returns:
    - Finite unit NumPy vectors, aligned by UID and report-content hash.
    """
    protocol = teacher_identity(cfg)
    rows = _rows(cfg, split)
    with np.load(cfg.semantic_dir / f"{split}.npz", allow_pickle=False) as data:
        if (data["uids"].tolist() != rows.uid.tolist()
                or str(data["report_hash"].item()) != _digest(rows.report.tolist())
                or str(data["protocol_hash"].item()) != _digest(protocol)):
            raise ValueError("Report teacher cache does not match current data/protocol")
        vectors = data["vectors"].copy()
    if (vectors.shape != (len(rows), 768) or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)):
        raise ValueError("Invalid teacher embeddings")
    return vectors


def extract_report_features(cfg, splits=("train", "val"), *, final_test=False):
    """Encode reports with frozen S-PubMedBert, independently of BiomedCLIP.

    Args:
    - cfg: Paths, teacher repository, revision, batch size and token limit.
    - splits: Requested caches; training never requests test.
    - final_test: Explicit authorization after freezing the experiment.

    Returns:
    - None. Saves vectors, UID/content identities and truncation statistics.
      Duplicate strings are encoded once per split. No model is fine-tuned.
    """
    if not splits or not set(splits).issubset({"train", "val", "test"}):
        raise ValueError("Invalid requested report splits")
    if "test" in splits and not final_test:
        raise ValueError("Freeze the final experiment before encoding test reports")
    settings = _settings(cfg)
    protocol_path = cfg.semantic_dir / "protocol.json"
    protocol = teacher_identity(cfg) if protocol_path.exists() else None
    pending = []
    for split in splits:
        if (cfg.semantic_dir / f"{split}.npz").exists():
            load_report_features(cfg, split)
            print("Using independent report cache:", split)
        else:
            pending.append(split)
    if not pending:
        return
    snapshot = snapshot_download(cfg.semantic_model_repo,
        revision=protocol["resolved_revision"] if protocol else cfg.semantic_model_revision,
        cache_dir=str(cfg.model_dir / "hf_cache"),
        allow_patterns=["config.json", "pytorch_model.bin", "model.safetensors",
                        "tokenizer*", "vocab.txt", "special_tokens_map.json"])
    from pathlib import Path
    current = {**settings, "resolved_revision": Path(snapshot).name,
               "versions": {name: importlib.metadata.version(name)
                            for name in ("torch", "transformers", "tokenizers")}}
    if protocol is not None and protocol != current:
        raise ValueError("Teacher extraction environment changed; retain recorded versions")
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    model = AutoModel.from_pretrained(snapshot).requires_grad_(False).eval().to(device())
    save_json(current, protocol_path)
    try:
        for split in pending:
            rows = _rows(cfg, split)
            unique = list(dict.fromkeys(rows.report.tolist()))
            batches = []
            for start in range(0, len(unique), cfg.semantic_batch_size):
                tokens = tokenizer(unique[start:start + cfg.semantic_batch_size], padding=True,
                                   truncation=True, max_length=cfg.semantic_max_length,
                                   return_tensors="pt").to(device())
                with torch.no_grad():
                    hidden = model(**tokens).last_hidden_state.float()
                    mask = tokens["attention_mask"].unsqueeze(-1)
                    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
                    batches.append(F.normalize(pooled, dim=-1).cpu().numpy())
            lookup = dict(zip(unique, np.concatenate(batches)))
            vectors = np.stack([lookup[text] for text in rows.report])
            lengths = {text: len(tokenizer.encode(text, truncation=False)) for text in unique}
            temporary = cfg.semantic_dir / f"{split}.pending.npz"
            np.savez_compressed(temporary, vectors=vectors, uids=rows.uid.to_numpy(dtype=str),
                                report_hash=_digest(rows.report.tolist()), protocol_hash=_digest(current))
            temporary.replace(cfg.semantic_dir / f"{split}.npz")
            save_json({"studies": len(rows), "unique_reports": len(unique),
                       "truncated_fraction": float(np.mean([lengths[t] > cfg.semantic_max_length
                                                             for t in rows.report]))},
                      cfg.semantic_dir / f"{split}_info.json")
            load_report_features(cfg, split)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def report_metrics(features, result, teacher_vectors):
    """Compare retrieved reports with references, without changing rankings.

    Args:
    - features: Student features and aligned report rows for a single split.
    - result: Existing image-to-report ranking result.
    - teacher_vectors: Independent report embeddings in the SAME UID order.

    Returns:
    - (summary, per_query). Oracle@5 uses reference knowledge ONLY for scoring;
      it is never an inference-time reranker. Cosines are not accuracies.
    """
    order = result["order"]
    texts = features.rows.report.to_numpy()
    n = len(texts)
    if len(teacher_vectors) != n or order.shape != (n, n):
        raise ValueError("Report metrics require the same query/gallery order")
    top = order[:, :min(5, n)]
    similarities = np.clip(np.einsum("nd,nkd->nk", teacher_vectors,
                                     teacher_vectors[top]), -1, 1)
    top1 = top[:, 0]
    # Exact text equality is deliberately literal; no disease-changing normalization.
    exact = {f"exact_text_R@{k}": float(np.mean(
        (texts[order[:, :min(k, n)]] == texts[:, None]).any(axis=1))) for k in (1, 5, 10)}
    per_query = pd.DataFrame({"query_uid": features.rows.uid,
        "top1_uid": features.rows.uid.to_numpy()[top1], "paired_rank": result["ranks"],
        "reference_report": texts, "retrieved_report": texts[top1],
        "exact_text_top1": texts == texts[top1], "report_cosine_top1": similarities[:, 0],
        "report_cosine_mean_top5": similarities.mean(axis=1),
        "report_cosine_oracle_top5": similarities.max(axis=1)})
    summary = {**exact, **{key: float(per_query[key].mean()) for key in
        ("report_cosine_top1", "report_cosine_mean_top5", "report_cosine_oracle_top5")},
        "biomedclip_report_cosine_top1": float(np.mean(np.einsum(
            "nd,nd->n", features.texts, features.texts[top1]))),
        "teacher_random_expected_cosine": float(np.dot(teacher_vectors.mean(0), teacher_vectors.mean(0)))}
    summary["teacher_cosine_lift_over_random"] = (summary["report_cosine_top1"]
                                                  - summary["teacher_random_expected_cosine"])
    return summary, per_query


def false_negative_audit(cfg, *, batches=50, thresholds=(0.8, 0.9)):
    """Describe potential false negatives in simulated TRAIN batches only.

    Args:
    - cfg: Training batch size and seed; all train reports are eligible.
    - batches: Number of deterministic batches to inspect without optimization.
    - thresholds: Descriptive teacher-cosine thresholds, not clinical truth.

    Returns:
    - Table of off-diagonal exact duplicates and high-similarity pair shares.
      Similarity alone does not prove clinical equivalence or contradiction.
    """
    vectors = load_report_features(cfg, "train")
    texts = _rows(cfg, "train").report.to_numpy()
    rng = np.random.default_rng(cfg.seed)
    records = []
    for index in range(batches):
        selected = rng.choice(len(texts), min(cfg.train_batch_size, len(texts)), replace=False)
        if len(selected) < 2:
            raise ValueError("At least two training reports are required")
        cosine = vectors[selected] @ vectors[selected].T
        off_diagonal = ~np.eye(len(selected), dtype=bool)
        records.append({"batch": index, "studies": len(selected),
            "off_diagonal_pairs": int(off_diagonal.sum()),
            "exact_duplicate_fraction": float((texts[selected, None] == texts[selected][None, :])[off_diagonal].mean()),
            **{f"potential_sim_ge_{t:g}": float((cosine[off_diagonal] >= t).mean()) for t in thresholds}})
    return pd.DataFrame(records)
