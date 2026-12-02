"""Cache frontal, lateral and text embeddings once; select the view at load time."""

from dataclasses import dataclass
import gc
import hashlib
import importlib.metadata
import json
import re
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .models.biomedclip import load_encoder
from .utils import device, file_hash, save_json


@dataclass
class Features:
    """Aligned rows and (N, 512) arrays, with view-specific checkpoint identity."""
    rows: pd.DataFrame
    images: np.ndarray
    texts: np.ndarray
    signature: str
    metadata: dict


# Use the published preprocessing and tokenizer and cache unit-length image and text vectors.
@torch.no_grad()
def encode_images(paths, model, preprocess, batch_size):
    """
    Encode images in batches without recording gradients.

    Args:
    - paths: Nonempty list of image paths in the desired output order.
    - model: Frozen BiomedCLIP model in evaluation mode on the selected device.
    - preprocess: The image transform returned by load_encoder.
    - batch_size: Positive number of images to encode at a time.

    Returns:
    - A float32 NumPy array of shape (N, 512) with L2-normalized rows,
      where N is the number of paths. Input order is preserved.
    """
    batches = []
    for start in tqdm(range(0, len(paths), batch_size), desc="Image features"):
        tensors = []
        for path in paths[start:start + batch_size]:
            with Image.open(path) as image:
                tensors.append(preprocess(image.convert("RGB")))
        output = model.encode_image(torch.stack(tensors).to(next(model.parameters()).device))
        batches.append(F.normalize(output.float(), dim=-1).cpu().numpy())
    return np.concatenate(batches)


@torch.no_grad()
def encode_texts(texts, model, tokenizer, cfg):
    """
    Encode report texts in batches without recording gradients.

    Args:
    - texts: Nonempty list of report strings in the desired output order.
    - model: Frozen BiomedCLIP model in evaluation mode on the selected device.
    - tokenizer: The paired text tokenizer returned by load_encoder.
    - cfg: Config specifying extract_batch_size and context_length.

    Returns:
    - A float32 NumPy array of shape (N, 512) with L2-normalized rows,
      aligned with the input texts.

    Notes:
    - The tokenizer truncates reports to cfg.context_length tokens.
    """
    batches = []
    for start in tqdm(range(0, len(texts), cfg.extract_batch_size), desc="Text features"):
        tokens = tokenizer(texts[start:start + cfg.extract_batch_size], context_length=cfg.context_length)
        output = model.encode_text(tokens.to(next(model.parameters()).device))
        batches.append(F.normalize(output.float(), dim=-1).cpu().numpy())
    return np.concatenate(batches)



def normalize_rows(array):
    """Return finite unit vectors; reject zero vectors instead of hiding errors."""
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if not np.isfinite(array).all() or np.any(norms < 1e-12):
        raise ValueError("Invalid or zero feature vector")
    return array / norms


def _identity(cfg):
    return {"format": "paired_views_v1", "data_id": file_hash(cfg.manifest_path),
            "repo": cfg.model_repo, "requested_revision": cfg.model_revision,
            "context_length": cfg.context_length}


def _read_protocol(cfg):
    metadata = json.loads((cfg.feature_dir / "protocol.json").read_text(encoding="utf-8"))
    if any(metadata.get(key) != value for key, value in _identity(cfg).items()):
        raise ValueError("Data/model settings changed; use a new output_dir")
    return metadata


def extract_features(cfg, splits=("train", "val"), *, final_test=False):
    """Cache both views and reports using one pinned model revision.

    Args:
    - cfg: Configuration with an existing common manifest.
    - splits: Train/val first; test only after experiment selection.
    - final_test: Explicit permission to extract final test features.

    Returns:
    - None. Saves NPZ arrays, protocol, truncation rates and extraction times.

    Notes:
    - Test reuses the exact encoder revision established by train/val.
    - Matching caches are reused without loading the large model.
    """
    if not splits or not set(splits).issubset({"train", "val", "test"}):
        raise ValueError("Invalid splits")
    if "test" in splits and not final_test:
        raise ValueError("Freeze experiment settings before extracting test")
    if cfg.extract_batch_size < 1:
        raise ValueError("extract_batch_size must be positive")
    rows = pd.read_csv(cfg.manifest_path, dtype=str, keep_default_na=False)
    cfg.feature_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = cfg.feature_dir / "protocol.json"
    metadata = _read_protocol(cfg) if protocol_path.exists() else None
    pending = []
    for split in splits:
        if (cfg.feature_dir / f"{split}.npz").exists():
            load_features(cfg, split)  # rejects stale or corrupt cached arrays
            print(f"Using cached {split} features")
        else:
            pending.append(split)
    if not pending:
        return
    model, preprocess, tokenizer, revision, _ = load_encoder(
        cfg, revision=metadata["resolved_revision"] if metadata else None)
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "torchvision", "open_clip_torch", "transformers", "timm")}
    # Transform repr includes a Python function address that changes on kernel
    # restart. Compare its stable text, but retain old serialized protocols so
    # existing train/val features and checkpoints keep their original identity.
    stable_repr = lambda value: re.sub(r" at 0x[0-9a-fA-F]+", "", value)
    current = {**_identity(cfg), "resolved_revision": revision,
               "preprocess": stable_repr(repr(preprocess)), "versions": versions}
    if metadata is not None:
        comparable = {**metadata, "preprocess": stable_repr(metadata["preprocess"])}
        if current != comparable:
            raise ValueError("Feature extraction environment changed; use the recorded versions or a new output_dir")
    else:
        metadata = current
    save_json(metadata, protocol_path)
    signature = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    try:
        for split in pending:
            subset = rows.loc[rows.split.eq(split)].reset_index(drop=True)
            if subset.empty:
                raise ValueError(f"Empty {split} split")
            start = time.perf_counter()
            frontal = encode_images(subset.frontal_path.tolist(), model, preprocess, cfg.extract_batch_size)
            frontal_seconds = time.perf_counter() - start
            start = time.perf_counter()
            lateral = encode_images(subset.lateral_path.tolist(), model, preprocess, cfg.extract_batch_size)
            lateral_seconds = time.perf_counter() - start
            start = time.perf_counter()
            texts = encode_texts(subset.report.tolist(), model, tokenizer, cfg)
            text_seconds = time.perf_counter() - start
            for array in (frontal, lateral, texts):
                if array.shape != (len(subset), 512) or not np.isfinite(array).all():
                    raise ValueError("Unexpected feature shape or nonfinite values")
            lengths = [len(tokenizer.tokenizer.encode(text, truncation=False)) for text in subset.report]
            # Write a complete temporary file before replacing the final cache.
            target = cfg.feature_dir / f"{split}.npz"
            temporary = cfg.feature_dir / f"{split}.pending.npz"
            np.savez_compressed(temporary, uids=subset.uid.to_numpy(dtype=str), frontal=frontal,
                                lateral=lateral, texts=texts, signature=signature,
                                metadata=json.dumps(metadata))
            temporary.replace(target)
            save_json({"studies": len(subset), "signature": signature,
                       "truncated_fraction": float(np.mean(np.asarray(lengths) > cfg.context_length)),
                       "frontal_seconds": frontal_seconds, "lateral_seconds": lateral_seconds,
                       "text_seconds": text_seconds}, cfg.feature_dir / f"{split}_info.json")
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_features(cfg, split):
    """Load shared cached arrays as frontal or fused query vectors.

    Args:
    - cfg: Configuration with view='frontal', 'lateral' or 'dual'; fusion_alpha
      is the frontal contribution for dual views.
    - split: Train, val or test cache to read.

    Returns:
    - Features whose images are frontal, lateral, or the normalized weighted mix.
      Both inputs were individually normalized before fusion. Texts and row
      order are identical for all methods; signatures distinguish the views.
    """
    if split not in ("train", "val", "test") or cfg.view not in ("frontal", "lateral", "dual"):
        raise ValueError("Invalid split or view")
    if not np.isfinite(cfg.fusion_alpha) or not 0 <= cfg.fusion_alpha <= 1:
        raise ValueError("fusion_alpha must be a finite frontal weight in [0, 1]")
    protocol = _read_protocol(cfg)
    expected = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    rows = pd.read_csv(cfg.manifest_path, dtype=str, keep_default_na=False)
    rows = rows.loc[rows.split.eq(split)].reset_index(drop=True)
    with np.load(cfg.feature_dir / f"{split}.npz", allow_pickle=False) as cached:
        if str(cached["signature"].item()) != expected or json.loads(str(cached["metadata"].item())) != protocol:
            raise ValueError("Cached features differ from the pinned protocol")
        if cached["uids"].tolist() != rows.uid.tolist():
            raise ValueError("Cached UID order differs from the manifest")
        frontal, lateral, texts = (cached[key].copy() for key in ("frontal", "lateral", "texts"))
    for array in (frontal, lateral, texts):
        if array.shape != (len(rows), 512) or not np.isfinite(array).all():
            raise ValueError("Invalid cached feature array")
        if not np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-4):
            raise ValueError("Cached vectors are not unit length")
    images = (frontal if cfg.view == "frontal" else lateral if cfg.view == "lateral" else
              normalize_rows(cfg.fusion_alpha * frontal + (1 - cfg.fusion_alpha) * lateral))
    # Preserve historical identities exactly for frontal and equal-mean runs.
    fusion_id = ("mean_fusion_v1" if cfg.view != "dual" or cfg.fusion_alpha == 0.5 else
                 f"weighted_fusion_v1:{cfg.fusion_alpha:.17g}")
    signature = hashlib.sha256(f"{expected}:{cfg.view}:{fusion_id}".encode()).hexdigest()
    return Features(rows, images, texts, signature, {**protocol, "view": cfg.view,
                                                    "shared_signature": expected})
