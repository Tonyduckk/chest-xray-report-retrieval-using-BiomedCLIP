"""Load frozen BiomedCLIP and define the linear adapter and contrastive objective."""

import json
from pathlib import Path

import open_clip
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from torch import nn

from ..utils import device
from ..protocol import training_spec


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


# One-way image-to-report InfoNCE with L2-normalized features and cosine logits.
# The diagonal contains positives and the other reports in the batch supply negatives.
def contrastive_loss(image_vectors, text_vectors, temperature):
    """
    Compute the image-to-report InfoNCE loss using in-batch negatives.

    Args:
    - image_vectors: L2-normalized image tensor of shape (B, D), with B >= 2.
    - text_vectors: L2-normalized report tensor of shape (B, D), on the same
      device. Row i must be the report paired with image row i.
    - temperature: Positive scalar that scales the cosine-similarity logits.

    Returns:
    - A scalar loss tensor, averaged over the B image queries.

    Notes:
    - Diagonal pairs are positives; the other B-1 reports are negatives.
    - Gradients flow through the adapted image vectors during training.
    """
    if temperature <= 0 or len(image_vectors) < 2:
        raise ValueError("Positive temperature and at least two pairs are required")
    logits = image_vectors @ text_vectors.T / temperature
    return F.cross_entropy(logits, torch.arange(len(logits), device=logits.device))


def semantic_contrastive_loss(image_vectors, text_vectors, teacher_vectors,
                              temperature, semantic_temperature, semantic_weight):
    """Mix paired InfoNCE with detached, independent report-similarity targets.

    Args:
    - image_vectors: Adapted unit image vectors, shape (B, 512), B >= 2.
    - text_vectors: Frozen student report vectors in matching training UID order.
    - teacher_vectors: Frozen independent report vectors for the SAME batch.
      No validation/test reports or Top-1 argmax selections enter this loss.
    - temperature: Student image-to-report softmax temperature, positive.
    - semantic_temperature: Report-to-report target temperature, positive.
    - semantic_weight: Mixture lambda in [0, 1]. Zero is exactly paired CE.

    Returns:
    - (total_loss, paired_loss, semantic_loss). Gradients flow through student
      image scores only. Both losses are differentiable with respect to W.
    """
    if not 0 <= semantic_weight <= 1 or semantic_temperature <= 0:
        raise ValueError("Invalid semantic loss settings")
    paired = contrastive_loss(image_vectors, text_vectors, temperature)
    if semantic_weight == 0:
        return paired, paired, paired.new_zeros(())
    if teacher_vectors is None or len(teacher_vectors) != len(image_vectors):
        raise ValueError("Semantic targets require aligned training report embeddings")
    with torch.no_grad():
        teacher = F.normalize(teacher_vectors.detach().float(), dim=-1)
        targets = torch.softmax(teacher @ teacher.T / semantic_temperature, dim=-1)
    log_probabilities = F.log_softmax(image_vectors @ text_vectors.T / temperature, dim=-1)
    semantic = -(targets * log_probabilities).sum(dim=-1).mean()
    return (1 - semantic_weight) * paired + semantic_weight * semantic, paired, semantic


# Verify that the checkpoint was trained on the matching features and cohort.
def load_adapter(cfg, signature, *, target_device=None):
    """
    Restore the best adapter checkpoint for the current feature set.

    Args:
    - cfg: Config whose run_dir contains best.pt.
    - signature: Expected data/model feature signature from load_features.

    Returns:
    - An ImageAdapter in evaluation mode with frozen parameters, on the
      selected CPU or CUDA device.

    Raises:
    - ValueError: If the checkpoint and feature signatures do not match.
    """
    record = torch.load(cfg.run_dir / "best.pt", map_location="cpu", weights_only=True)
    if record["feature_signature"] != signature:
        raise ValueError("Checkpoint uses different data/model features; retrain with a new run_name")
    if record.get("training_spec") != training_spec(cfg, signature):
        raise ValueError("Checkpoint view, training subset or settings differ; use its original configuration")
    adapter = ImageAdapter(record["dimension"])
    adapter.load_state_dict(record["state_dict"])
    return adapter.requires_grad_(False).eval().to(target_device if target_device is not None else device())
