"""Frozen CheXbert report labels; current evaluation is in report_evaluation.py."""

import gc
import hashlib
import importlib.metadata
import importlib.util
import json

import numpy as np
import pandas as pd
import torch
from transformers import BertTokenizer
from tqdm.auto import tqdm

from .chexbert_assets import ensure_chexbert, TOKENIZER_REPO, TOKENIZER_REVISION
from .utils import device, save_json


CONDITIONS = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
              "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax",
              "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices", "No Finding"]
# Internal head codes, NOT the converted CSV codes used by the upstream CLI:
# 0=blank, 1=positive, 2=negative, 3=uncertain. No Finding has two outputs only.


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _validate_labels(labels):
    values = np.asarray(labels)
    if (values.ndim != 2 or values.shape[1] != 14 or len(values) == 0
            or not np.issubdtype(values.dtype, np.integer)
            or not np.isin(values[:, :13], [0, 1, 2, 3]).all()
            or not np.isin(values[:, 13], [0, 1]).all()):
        raise ValueError("Expected nonempty (N,14) integer CheXbert internal head codes")
    return values


def label_reports(cfg, texts, *, batch_size=4):
    """Label report strings using frozen official weights and a content cache.

    Args:
    - cfg: Official source/checkpoint paths and model cache directory.
    - texts: Nonempty report strings; duplicates are encoded only once.
    - batch_size: Small inference batch for the user's GPU, default four.

    Returns:
    - (labels, protocol), with raw (N,14) labels aligned with input text order.
      Cache identity includes weights, source, tokenizer and library versions.
      No image encoder, adapter checkpoint, optimizer or training is invoked.
    """
    if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("CheXbert requires nonempty report strings")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("CheXbert batch_size must be positive")
    assets = ensure_chexbert(cfg, download=False)
    protocol = {"format": "chexbert_report_labels_v2", "assets": assets,
                "conditions": CONDITIONS, "max_length": 512,
                "codes": {"0": "blank", "1": "positive", "2": "negative", "3": "uncertain"},
                "no_finding_codes": {"0": "no", "1": "yes"},
                "versions": {name: importlib.metadata.version(name) for name in
                             ("torch", "transformers", "tokenizers")}}
    cache_dir = cfg.model_dir / "chexbert_label_cache" / _digest(protocol)
    cache_path = cache_dir / "labels.json"
    cached = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    unique = list(dict.fromkeys(texts))
    pending = [text for text in unique if _digest(text) not in cached]
    if pending:
        source = cfg.chexbert_repo / "src" / "models" / "bert_labeler.py"
        specification = importlib.util.spec_from_file_location("official_chexbert_labeler", source)
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        labeler = module.bert_labeler()
        checkpoint = torch.load(cfg.chexbert_checkpoint, map_location="cpu", weights_only=True)
        state = {key.removeprefix("module."): value
                 for key, value in checkpoint["model_state_dict"].items()}
        for key in ("bert.embeddings.position_ids", "bert.embeddings.token_type_ids"):
            if key not in labeler.state_dict():
                state.pop(key, None)
        labeler.load_state_dict(state, strict=True)
        del checkpoint, state
        labeler.requires_grad_(False).eval().to(device())
        tokenizer = BertTokenizer.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REVISION,
                                                  cache_dir=str(cfg.model_dir / "hf_cache"))
        try:
            for start in tqdm(range(0, len(pending), batch_size), desc="CheXbert unique reports"):
                batch = pending[start:start + batch_size]
                tokens = tokenizer(batch, padding=True, truncation=True, max_length=512,
                                   return_tensors="pt").to(device())
                with torch.no_grad():
                    logits = labeler(tokens["input_ids"], tokens["attention_mask"])
                    labels = torch.stack([item.argmax(-1) for item in logits], dim=1).cpu().numpy()
                _validate_labels(labels)
                for text, values in zip(batch, labels):
                    cached[_digest(text)] = values.tolist()
                save_json(cached, cache_path)
        finally:
            del labeler
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    labels = _validate_labels(np.asarray([cached[_digest(text)] for text in texts]))
    save_json(protocol, cache_dir / "protocol.json")
    return labels, protocol
