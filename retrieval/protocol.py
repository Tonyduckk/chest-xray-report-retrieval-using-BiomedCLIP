"""Shared experiment identities and nested train-only sampling."""

import hashlib
import json

import numpy as np
import pandas as pd


def training_indices(cfg, rows):
    """Select a nested prefix of the same shuffled train UID order.

    Args:
    - cfg: Subset seed and train_samples (None means all training studies).
    - rows: Manifest rows for train only, in saved order.

    Returns:
    - NumPy indices. B and D receive identical UIDs for the same budget.
    """
    if rows.empty or not rows.split.eq("train").all():
        raise ValueError("Training subsets must contain only train rows")
    n = len(rows) if cfg.train_samples is None else cfg.train_samples
    if not isinstance(n, int) or not 2 <= n <= len(rows):
        raise ValueError("Use at least two paired studies, and no more than the train set")
    return np.random.default_rng(cfg.subset_seed).permutation(len(rows))[:n]


def training_spec(cfg, feature_signature):
    """Describe the exact subset, view and optimization settings of a checkpoint."""
    rows = pd.read_csv(cfg.manifest_path, dtype=str, keep_default_na=False)
    rows = rows.loc[rows.split.eq("train")].reset_index(drop=True)
    indices = training_indices(cfg, rows)
    uids = rows.iloc[indices].uid.tolist()
    keys = ("view", "train_samples", "subset_seed", "seed", "learning_rate", "weight_decay",
            "train_batch_size", "temperature", "max_steps", "eval_every", "patience", "gallery_seed")
    record = {"format": "adapter_steps_v1", "feature_signature": feature_signature,
            "settings": {key: getattr(cfg, key) for key in keys}, "actual_train_samples": len(uids),
            "ordered_uid_sha256": hashlib.sha256(json.dumps(uids).encode()).hexdigest()}
    if cfg.semantic_weight != 0 or cfg.selection_metric != "R@5":
        from .semantic import teacher_identity
        from .utils import file_hash
        teacher_identity(cfg)
        record.update(format="adapter_semantic_v1", semantic={
            "weight": cfg.semantic_weight, "temperature": cfg.semantic_temperature,
            "selection_metric": cfg.selection_metric,
            "teacher_protocol_sha256": file_hash(cfg.semantic_dir / "protocol.json"),
            "teacher_train_sha256": file_hash(cfg.semantic_dir / "train.npz"),
            "teacher_val_sha256": file_hash(cfg.semantic_dir / "val.npz"),
        })
    # Weighted feature signatures already encode alpha; make it readable too.
    if cfg.view == "dual" and cfg.fusion_alpha != 0.5:
        record["settings"]["fusion_alpha"] = cfg.fusion_alpha
    return record
