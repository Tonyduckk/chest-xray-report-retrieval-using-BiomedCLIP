"""Small synthetic correctness checks for the user to run before real training."""

import numpy as np
import torch
import torch.nn.functional as F

from .evaluate import rank_scores
from .models.biomedclip import ImageAdapter, contrastive_loss, semantic_contrastive_loss


def run_synthetic_checks():
    """Check gradients, lambda-zero equivalence and fusion without project data.

    Args:
    - None. Uses local random generators and synthetic CPU tensors only.

    Returns:
    - A success dictionary. Raises on loss/gradient/ranking inconsistencies.
      Does not load models, train checkpoints, or access any dataset split.
    """
    generator = torch.Generator().manual_seed(7)
    images = F.normalize(torch.randn(6, 8, generator=generator), dim=-1)
    reports = F.normalize(torch.randn(6, 8, generator=generator), dim=-1)
    teacher = F.normalize(torch.randn(6, 10, generator=generator), dim=-1).requires_grad_(True)
    # fork_rng prevents even this diagnostic from perturbing later training.
    with torch.random.fork_rng(devices=[]):
        adapter = ImageAdapter(8)
    assert torch.allclose(adapter(images), images, atol=1e-6)
    paired = contrastive_loss(adapter(images), reports, 0.07)
    zero, _, _ = semantic_contrastive_loss(adapter(images), reports, teacher, 0.07, 0.1, 0.0)
    assert torch.equal(paired, zero)
    gradient_paired = torch.autograd.grad(paired, adapter.projection.weight)[0]
    gradient_zero = torch.autograd.grad(zero, adapter.projection.weight)[0]
    assert torch.equal(gradient_paired, gradient_zero)
    mixed, _, semantic = semantic_contrastive_loss(adapter(images), reports, teacher, 0.07, 0.1, 0.4)
    mixed.backward()
    assert teacher.grad is None, "Teacher targets must be detached"
    assert torch.isfinite(adapter.projection.weight.grad).all()
    assert adapter.projection.weight.grad.abs().sum() > 0
    assert torch.isfinite(semantic)
    lateral = F.normalize(torch.randn(6, 8, generator=generator), dim=-1).double()
    frontal, reports = images.double(), reports.double()
    for alpha in (0.0, 0.5, 0.73, 1.0):
        vector = alpha * frontal + (1 - alpha) * lateral
        norms = vector.norm(dim=-1, keepdim=True)
        feature_scores = (vector / norms) @ reports.T
        score_scores = alpha * (frontal @ reports.T) + (1 - alpha) * (lateral @ reports.T)
        assert torch.allclose(feature_scores * norms, score_scores, atol=1e-12)
        assert np.array_equal(rank_scores(feature_scores.numpy())["order"],
                              rank_scores(score_scores.numpy())["order"])
    run_clinical_synthetic_checks()
    return {"lambda_zero_matches_paired_loss_and_gradient": True,
            "teacher_detached_and_W_receives_gradients": True,
            "fixed_weight_fusions_have_equivalent_rankings": True,
            "clinical_unknown_coverage_and_polarity_checks": True}


def run_clinical_synthetic_checks():
    """Check clinical metrics with hand-labeled toy reports, without model loads.

    Args:
    - None. Seven synthetic label rows exercise positives, negatives, blank
      predictions and references, and uncertain references.

    Returns:
    - True. Raises if unknown handling, F1 or explicit polarity rates differ
      from the manually derived counts. Does not label real report text.
    """
    from .clinical import CONDITIONS, agreement
    reference = np.zeros((7, 14), dtype=np.int64)
    retrieved = np.zeros_like(reference)
    index = CONDITIONS.index("Edema")
    reference[:, index] = [1, 1, 2, 2, 3, 0, 2]
    retrieved[:, index] = [1, 2, 1, 2, 1, 1, 0]
    classes, summary = agreement(reference, retrieved)
    edema = classes.set_index("condition").loc["Edema"]
    assert (edema.TP, edema.FP, edema.FN) == (1, 1, 1)
    assert summary["micro_F1"] == summary["macro_F1"] == 0.5
    assert summary["polarity_agreement"] == summary["polarity_contradiction_rate"] == 0.5
    assert np.isclose(summary["retrieved_unknown_fraction"], 0.2)
    assert np.isclose(summary["reference_coverage"], 5 / 35)
    assert np.isclose(summary["both_known_coverage"], 4 / 35)
    return True
