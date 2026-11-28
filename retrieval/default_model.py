"""Historical V3 D_semantic model and shared equal-view retrieval.

Metadata and saved results are read without loading encoders. Inference uses
two images and the BiomedCLIP report gallery; no query report is required.
"""

import json
from pathlib import Path

import numpy as np

from .config import Config, PROJECT_DIR
from .utils import file_hash


DEFAULT_MANIFEST = PROJECT_DIR / "outputs/dual_view_retrieval/current_best_model.json"
SELECTED_RUN = "semantic_fusion_v3/D_semantic_01_00"
SELECTED_CHECKPOINT_SHA256 = "6409161938a3b1fa6957162093b246cf331e148687a68e28c9ef125a1186d5c0"


def _bound_path(binding):
    relative = Path(binding["path"])
    if relative.is_absolute():
        raise ValueError("Current model bindings must be relative to the project")
    resolved = (PROJECT_DIR / relative).resolve()
    if not resolved.is_relative_to(PROJECT_DIR.resolve()):
        raise ValueError("A model binding points outside the project")
    return resolved


def default_model_info():
    """Verify the selected checkpoint, data identities and saved evidence."""
    metadata = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    if (metadata.get("family") != "biomedclip_semantic_v3"
            or metadata.get("method") != "D_semantic"
            or metadata.get("run_name") != SELECTED_RUN
            or metadata.get("checkpoint_sha256") != SELECTED_CHECKPOINT_SHA256
            or metadata.get("training_paused") is not True):
        raise ValueError("The default is not the selected, paused V3 D_semantic model")
    for name, binding in metadata["bindings"].items():
        if file_hash(_bound_path(binding)) != binding["sha256"]:
            raise ValueError(f"The selected model's {name} file has changed")
    if metadata["bindings"]["checkpoint"]["sha256"] != SELECTED_CHECKPOINT_SHA256:
        raise ValueError("The selected checkpoint binding does not match V3 D_semantic")
    return metadata


def saved_validation_results():
    """Read the original D_semantic metrics; do not run a new evaluation."""
    import pandas as pd

    metadata = default_model_info()
    record = json.loads(_bound_path(metadata["bindings"]["validation_metrics"]).read_text(encoding="utf-8"))
    if record["method"] != "D_semantic" or record["split"] != "val":
        raise ValueError("Saved results do not describe D_semantic validation")
    return pd.DataFrame([record])


class SemanticRetrievalModel:
    """Frozen BiomedCLIP, equal dual-view fusion, and the saved linear W.

    New-image retrieval defaults to the TRAIN gallery. Use split='val' to use
    the 507-report gallery of the historical validation experiment. This API
    does not open TEST or resume training.
    """

    def __init__(self, *, device=None):
        self.metadata = self._model_info()
        self.cfg = Config()
        self.target_device = device
        self._adapter = None
        self._encoder = None
        self._galleries = {}

    def _gallery(self, split):
        if split not in ("train", "val"):
            raise ValueError("Use the TRAIN or VAL gallery; TEST is not opened by this API")
        if split not in self._galleries:
            from .features import load_features
            self._galleries[split] = load_features(self.cfg, split)
        return self._galleries[split]

    @staticmethod
    def _model_info():
        return default_model_info()

    def _load_adapter(self, signature):
        from .models.biomedclip import load_adapter

        return load_adapter(self.cfg, signature, target_device=self.target_device)

    def _project(self, images, signature):
        import torch

        if self._adapter is None:
            self._adapter = self._load_adapter(signature)
        with torch.inference_mode():
            tensor = torch.from_numpy(images).to(next(self._adapter.parameters()).device)
            return self._adapter(tensor).cpu().numpy()

    def score_cached_queries(self, *, split="val"):
        """Forward cached image vectors through W without loading any encoder.

        Return (gallery rows, scores). Each query row corresponds to the same
        row of the gallery; this reproduces the historical within-split setup.
        No metrics or files are written.
        """
        gallery = self._gallery(split)
        images = self._project(gallery.images, gallery.signature)
        return gallery.rows.copy(), images @ gallery.texts.T

    def score_images(self, frontal_path, lateral_path, *, split="train"):
        """Return gallery rows and scores using only the two input images."""
        paths = [Path(frontal_path), Path(lateral_path)]
        if any(not source.is_file() for source in paths):
            raise FileNotFoundError("Provide existing frontal and lateral images from the same study")
        gallery = self._gallery(split)
        from .features import encode_images, normalize_rows
        from .models.biomedclip import load_encoder

        if self._encoder is None:
            model, preprocess, _, _, _ = load_encoder(
                self.cfg, revision=gallery.metadata["resolved_revision"],
                target_device=self.target_device)
            self._encoder = model, preprocess
        model, preprocess = self._encoder
        vectors = encode_images(paths, model, preprocess, batch_size=1)
        fused = normalize_rows(0.5 * vectors[:1] + 0.5 * vectors[1:2])
        image = self._project(fused, gallery.signature)
        return gallery.rows.copy(), (image @ gallery.texts.T)[0]

    def retrieve(self, frontal_path, lateral_path, *, top_k=5, split="train"):
        """Retrieve existing reports; do not generate text or use query truth."""
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        gallery, scores = self.score_images(frontal_path, lateral_path, split=split)
        permutation = np.random.default_rng(self.cfg.gallery_seed).permutation(len(scores))
        order = permutation[np.argsort(-scores[permutation], kind="stable")][:top_k]
        table = gallery.iloc[order][["uid", "report"]].reset_index(drop=True)
        table.insert(0, "rank", np.arange(1, len(table) + 1))
        table["cosine_similarity"] = scores[order]
        table.attrs.update(method=self.metadata["method"], checkpoint_sha256=self.metadata["checkpoint_sha256"],
                           gallery_split=split, gallery_size=len(gallery),
                           query_reference_used=False, training_paused=True)
        return table


def load_default_model(*, device=None):
    """Load the archived V3 model used by the fixed evaluation_v2 bundle."""
    return SemanticRetrievalModel(device=device)
