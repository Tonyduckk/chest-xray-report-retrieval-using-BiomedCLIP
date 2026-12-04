"""Load frozen BiomedCLIP and define the trainable linear projection."""

import json
from pathlib import Path

import open_clip
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from torch import nn

from ..utils import device


# Use the model card's local configuration and download assets when called.
def load_encoder(cfg, *, revision=None, target_device=None):
    """
    Load the paired BiomedCLIP encoders with all parameters frozen.

    Args:
    - cfg: Config specifying the model repository, revision, and cache path.
    - revision: Optional revision override, used to match cached features.

    Returns:
    - A tuple (model, preprocess, tokenizer, resolved_revision, specification).
      The model is in evaluation mode on the selected CPU or CUDA device.

    Notes:
    - Downloads model files when they are not already cached.
    """
    snapshot = Path(snapshot_download(cfg.model_repo, revision=revision or cfg.model_revision,
        allow_patterns=["open_clip_config.json", "open_clip_pytorch_model.bin"],
        cache_dir=str(cfg.model_dir / "hf_cache")))
    specification = json.loads((snapshot / "open_clip_config.json").read_text(encoding="utf-8"))
    from open_clip.factory import _MODEL_CONFIGS
    name = "iu_biomedclip"
    _MODEL_CONFIGS[name] = specification["model_cfg"]
    model, _, preprocess = open_clip.create_model_and_transforms(name,
        pretrained=str(snapshot / "open_clip_pytorch_model.bin"),
        **{f"image_{key}": value for key, value in specification.get("preprocess_cfg", {}).items()})
    model.requires_grad_(False).eval().to(target_device if target_device is not None else device())
    tokenizer = open_clip.get_tokenizer(name)
    return model, preprocess, tokenizer, snapshot.name, specification


# Initialize W as the identity to start from the frozen baseline.
class ImageAdapter(nn.Module):
    """Learn an image projection while keeping the pretrained encoders fixed."""
    def __init__(self, dimension=512):
        """
        Initialize a bias-free linear projection as the identity matrix.

        Args:
        - dimension: Input and output embedding size; 512 for this model.
        """
        super().__init__()
        self.projection = nn.Linear(dimension, dimension, bias=False)
        nn.init.eye_(self.projection.weight)

    def forward(self, images):
        """
        Project image embeddings and normalize them for cosine retrieval.

        Args:
        - images: Floating-point tensor of shape (batch_size, dimension).

        Returns:
        - A tensor of the same shape, L2-normalized along the last dimension.
        """
        return F.normalize(self.projection(images), dim=-1)
