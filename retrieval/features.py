"""冻结编码器，预先提取特征；之后微调小层无需反复加载大模型。"""

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json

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
    """Keep manifest rows and aligned image/text arrays with their provenance."""
    rows: pd.DataFrame
    images: np.ndarray
    texts: np.ndarray
    signature: str
    metadata: dict


# 使用官方预处理与 tokenizer，缓存单位长度的图像/文本向量。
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
        output = model.encode_image(torch.stack(tensors).to(device()))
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
        output = model.encode_text(tokens.to(device()))
        batches.append(F.normalize(output.float(), dim=-1).cpu().numpy())
    return np.concatenate(batches)


def extract_features(cfg, splits=("train", "val"), *, final_test=False):
    """
    Extract and cache frozen image/report embeddings for selected splits.

    Args:
    - cfg: Config pointing to an existing manifest and the model settings.
    - splits: Nonempty sequence of split names: "train", "val", or "test".
    - final_test: Set True only after model selection to allow test extraction.

    Returns:
    - None. Writes one feature NPZ and an information JSON per extracted
      split to cfg.feature_dir; matching cached features are reused.

    Raises:
    - ValueError: If split names or batch size are invalid, or test extraction
      is requested without final_test=True.
    """
    if not set(splits).issubset({"train", "val", "test"}) or not splits:
        raise ValueError("Choose train, val or test")
    if "test" in splits and not final_test:
        raise ValueError("Finish validation model selection before setting final_test=True")
    if cfg.extract_batch_size < 1:
        raise ValueError("extract_batch_size must be positive")
    rows = pd.read_csv(cfg.manifest_path, dtype=str, keep_default_na=False)
    model, preprocess, tokenizer, revision, _ = load_encoder(cfg)
    metadata = {"data_id": file_hash(cfg.manifest_path), "repo": cfg.model_repo,
                "requested_revision": cfg.model_revision, "resolved_revision": revision,
                "context_length": cfg.context_length, "preprocess": repr(preprocess),
                "versions": {name: importlib.metadata.version(name) for name in
                             ("torch", "torchvision", "open_clip_torch", "transformers", "timm")}}
    signature = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    cfg.feature_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        subset = rows.loc[rows.split.eq(split)].reset_index(drop=True)
        path = cfg.feature_dir / f"{split}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as cached:
                if str(cached["signature"].item()) == signature:
                    print(f"Using cached {split} features")
                    continue
        images = encode_images(subset.image_path.tolist(), model, preprocess, cfg.extract_batch_size)
        texts = encode_texts(subset.report.tolist(), model, tokenizer, cfg)
        np.savez_compressed(path, uids=subset.uid.to_numpy(dtype=str), images=images, texts=texts,
                            signature=signature, metadata=json.dumps(metadata))
        lengths = [len(tokenizer.tokenizer.encode(text, truncation=False)) for text in subset.report]
        save_json({**metadata, "signature": signature, "studies": len(subset),
                   "truncated_fraction": float(np.mean(np.array(lengths) > cfg.context_length))},
                  cfg.feature_dir / f"{split}_info.json")


# 校验轻量缓存身份与 UID 顺序；不会加载编码器，也不会计算 test 指标。
def load_features(cfg, split):
    """
    Load cached embeddings and verify their alignment with the manifest.

    Args:
    - cfg: Config specifying the manifest, feature directory, and model.
    - split: Name of an already extracted split: "train", "val", or "test".

    Returns:
    - A Features object containing manifest rows, image and text arrays of
      shape (N, 512), a shared feature signature, and extraction metadata.

    Raises:
    - ValueError: If configuration, UID order, shape, or normalization checks
      fail. Re-extract features after changing data or model settings.
    """
    rows = pd.read_csv(cfg.manifest_path, dtype=str, keep_default_na=False)
    rows = rows.loc[rows.split.eq(split)].reset_index(drop=True)
    with np.load(cfg.feature_dir / f"{split}.npz", allow_pickle=False) as cached:
        metadata = json.loads(str(cached["metadata"].item()))
        if (metadata["data_id"] != file_hash(cfg.manifest_path) or metadata["repo"] != cfg.model_repo
                or metadata["requested_revision"] != cfg.model_revision
                or metadata["context_length"] != cfg.context_length):
            raise ValueError("Data/model configuration changed; rerun feature extraction")
        if cached["uids"].tolist() != rows.uid.tolist():
            raise ValueError("Feature row order differs from manifest")
        images, texts = cached["images"].copy(), cached["texts"].copy()
        signature = str(cached["signature"].item())
    for array in (images, texts):
        if array.shape != (len(rows), 512) or not np.isfinite(array).all():
            raise ValueError("Invalid features")
        if not np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-4):
            raise ValueError("Features must be L2 normalized")
    return Features(rows, images, texts, signature, metadata)
