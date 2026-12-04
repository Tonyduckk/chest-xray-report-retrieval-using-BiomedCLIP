"""Soft-target training shared by the two notebook workflows."""

from dataclasses import asdict, dataclass
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .models.biomedclip import ImageAdapter
from .report_evaluation import clinical_agreement, eligible_reports, eligible_top1
from .utils import device, seed_everything


@dataclass(frozen=True)
class FitSettings:
    lr: float
    weight_decay: float
    clinical_weight: float
    seed: int = 42
    batch_size: int = 64
    max_steps: int = 1000
    eval_every: int = 50
    patience: int = 5
    temperature: float = 0.07


@dataclass
class TrainingTargets:
    reports: torch.Tensor
    eligible: torch.Tensor
    semantic: torch.Tensor
    clinical: torch.Tensor


@dataclass
class FitResult:
    projection: ImageAdapter
    best_step: int
    val_clinical: float
    curve: pd.DataFrame
    settings: FitSettings


@torch.no_grad()
def build_training_targets(train, teacher_vectors, labels, semantic_temperature, clinical_temperature=0.25):
    """Build fixed target distributions using only TRAIN reports and labels."""
    gallery_indices = np.flatnonzero(~train.rows.report_group.duplicated().to_numpy())
    gallery = train.rows.iloc[gallery_indices]
    allowed = torch.from_numpy(eligible_reports(train.rows, gallery)).to(device())
    teacher = F.normalize(torch.from_numpy(teacher_vectors).to(device()), dim=-1)
    reports = torch.from_numpy(train.texts[gallery_indices]).to(device())
    positive = torch.from_numpy(labels[:, :13] == 1).to(device()).float()
    negative = torch.from_numpy(labels[:, :13] == 2).to(device()).float()
    pos_count, neg_count = positive.sum(dim=1, keepdim=True), negative.sum(dim=1, keepdim=True)
    pos_match = positive @ (positive[gallery_indices] - negative[gallery_indices]).T / pos_count.clamp_min(1)
    neg_match = negative @ (negative[gallery_indices] - positive[gallery_indices]).T / neg_count.clamp_min(1)
    known = pos_count.gt(0).float() + neg_count.gt(0).float()
    compatibility = (pos_match + neg_match) / known.clamp_min(1)
    semantic_logits = (teacher @ teacher[gallery_indices].T) / semantic_temperature
    clinical_logits = semantic_logits + compatibility / clinical_temperature
    semantic = semantic_logits.masked_fill(~allowed, -torch.inf).softmax(dim=1)
    clinical = clinical_logits.masked_fill(~allowed, -torch.inf).softmax(dim=1)
    return TrainingTargets(reports, allowed, semantic, clinical)


def soft_target_loss(projected, reports, eligible, targets, temperature):
    """Cross-entropy over eligible reports. The gradient updates the projection."""
    logits = projected @ reports.T / temperature
    log_probs = F.log_softmax(logits.masked_fill(~eligible, -torch.inf), dim=1)
    return -(targets * log_probs.masked_fill(~eligible, 0)).sum(dim=1).mean()


def fit_projection(train, val, targets, val_labels, settings, *, gallery_seed=2026):
    """Train on TRAIN batches and return the earliest best VAL checkpoint."""
    seed_everything(settings.seed)
    target_device = device()
    projection = ImageAdapter(train.images.shape[1]).to(target_device)
    optimizer = torch.optim.AdamW(projection.parameters(), lr=settings.lr, weight_decay=settings.weight_decay)
    order_rng = torch.Generator(device=target_device).manual_seed(settings.seed)
    train_images = torch.from_numpy(train.images).to(target_device)
    val_images = torch.from_numpy(val.images).to(target_device)
    val_allowed = eligible_reports(val.rows, val.rows)
    weights = torch.lerp(targets.semantic, targets.clinical, settings.clinical_weight)
    best_score, best_step, stale, step = -np.inf, 0, 0, 0
    best_state, curve = None, []
    loss_sum = torch.zeros((), device=target_device)
    seen = 0

    def validate(train_loss):
        nonlocal best_score, best_step, best_state, stale
        projection.eval()
        with torch.inference_mode():
            scores = projection(val_images).cpu().numpy() @ val.texts.T
        top1 = eligible_top1(scores, val_allowed, gallery_seed)
        measures = clinical_agreement(val_labels, top1)
        score = measures["clinical_score"]
        if not np.isfinite(score):
            raise ValueError("Validation needs both a positive and an explicitly negative finding")
        curve.append({"step": step, "train_loss": train_loss, **measures})
        if score > best_score:
            best_score, best_step, stale = score, step, 0
            best_state = {key: value.detach().cpu().clone() for key, value in projection.state_dict().items()}
        else:
            stale += 1

    validate(np.nan)
    while step < settings.max_steps and stale < settings.patience:
        permutation = torch.randperm(len(train_images), device=target_device, generator=order_rng)
        for batch in permutation.split(settings.batch_size):
            projection.train()
            optimizer.zero_grad(set_to_none=True)
            loss = soft_target_loss(projection(train_images[batch]), targets.reports,
                                    targets.eligible[batch], weights[batch], settings.temperature)
            loss.backward()
            optimizer.step()
            loss_sum.add_(loss.detach() * len(batch))
            seen += len(batch)
            step += 1
            if step % settings.eval_every == 0 or step == settings.max_steps:
                average = loss_sum.item() / seen
                if not np.isfinite(average):
                    raise FloatingPointError("The projection training loss became nonfinite")
                validate(average)
                loss_sum.zero_()
                seen = 0
            if step == settings.max_steps or stale >= settings.patience:
                break

    projection.load_state_dict(best_state)
    return FitResult(projection.requires_grad_(False).eval(), best_step, best_score,
                     pd.DataFrame(curve), settings)


def save_projection(path, train_features, result):
    """Persist the selected projection and bind it to the training feature signature."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(f".{uuid4().hex}.pending")
    try:
        torch.save({
            "feature_signature": train_features.signature,
            "state_dict": {key: value.cpu() for key, value in result.projection.state_dict().items()},
            "settings": asdict(result.settings),
            "best_step": result.best_step,
            "validation_score": result.val_clinical,
        }, pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
