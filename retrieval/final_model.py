"""Retrieve reports with the dual-view projection fitted by the main notebook."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .features import encode_images, load_features, normalize_rows
from .models.biomedclip import ImageAdapter, load_encoder
from .utils import device


class FinalRetrievalModel:
    def __init__(self, cfg, target_device=None):
        self.cfg = replace(cfg, view="dual")
        self.target_device = target_device if target_device is not None else device()
        checkpoint = self.cfg.output_dir / "checkpoints" / "D.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError("Run Chest_Xray_Retrieval.ipynb to fit and save Final Model D.")
        self.gallery = load_features(self.cfg, "train")
        record = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if record["feature_signature"] != self.gallery.signature:
            raise ValueError("The projection and training gallery are from different runs.")
        self.projection = ImageAdapter(self.gallery.texts.shape[1]).to(self.target_device)
        self.projection.load_state_dict(record["state_dict"])
        self.projection.requires_grad_(False).eval()
        self._encoder = None

    @torch.inference_mode()
    def retrieve(self, frontal, lateral, *, top_k=5):
        """Return rank, study UID, cosine score, and report text from the TRAIN gallery."""
        if not isinstance(top_k, int) or not 1 <= top_k <= len(self.gallery.rows):
            raise ValueError("top_k must be a positive integer within the gallery size.")
        paths = [Path(frontal), Path(lateral)]
        if not all(path.is_file() for path in paths):
            raise FileNotFoundError("Supply a readable frontal and lateral image from one study.")
        if self._encoder is None:
            self._encoder = load_encoder(self.cfg, revision=self.gallery.metadata["resolved_revision"],
                                         target_device=self.target_device)
        encoder, preprocess, _, _, _ = self._encoder
        views = encode_images(paths, encoder, preprocess, batch_size=2)
        front, side = views[0:1], views[1:2]
        weight = self.cfg.fusion_alpha
        fused = normalize_rows(weight * front + (1 - weight) * side)
        query = self.projection(torch.from_numpy(fused).to(self.target_device)).cpu().numpy()
        scores = (query @ self.gallery.texts.T)[0]
        permutation = np.random.default_rng(self.cfg.gallery_seed).permutation(len(scores))
        order = permutation[np.argsort(-scores[permutation], kind="stable")][:top_k]
        rows = self.gallery.rows.iloc[order][["uid", "report"]].reset_index(drop=True)
        rows.insert(0, "rank", np.arange(1, len(rows) + 1))
        rows.insert(2, "cosine_similarity", scores[order])
        return rows


def load_final_model(cfg=None, *, device=None):
    return FinalRetrievalModel(cfg if cfg is not None else Config(), target_device=device)
