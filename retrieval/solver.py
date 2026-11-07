"""Train independent paired/semantic adapters; select checkpoints on validation only."""

from dataclasses import asdict
import json
import time

import numpy as np
import pandas as pd
import torch

from .evaluate import rank_scores, score_features
from .features import load_features
from .models.biomedclip import ImageAdapter, semantic_contrastive_loss, load_adapter
from .protocol import training_indices, training_spec
from .semantic import load_report_features
from .utils import device, save_json, seed_everything


def load_training_history(cfg):
    """Read a completed run after validating its checkpoint and configuration.

    Args:
    - cfg: The original run's exact configuration.

    Returns:
    - A history DataFrame; no optimization is performed.
    """
    features = load_features(cfg, "val")
    summary = json.loads((cfg.run_dir / "training_summary.json").read_text(encoding="utf-8"))
    if summary.get("training_spec") != training_spec(cfg, features.signature):
        raise ValueError("Saved history uses different settings; choose a new run_name")
    load_adapter(cfg, features.signature)
    return pd.read_csv(cfg.run_dir / "history.csv")


def train(cfg):
    """Train a fresh identity-initialized W with a fixed update budget.

    Args:
    - cfg: View, number of training studies, run path and optimizer settings.

    Returns:
    - A DataFrame with total/component losses, validation metrics, update steps,
      pairs seen and elapsed time. Semantic selection adds report cosine.

    Notes:
    - Never continues a smaller-budget W. All runs start from identity.
    - Selects by cfg.selection_metric on full validation, including step 0; ties keep earlier steps.
    - Reuses a completed matching run; rejects partial or mismatched runs.
    """
    train_data, validation = load_features(cfg, "train"), load_features(cfg, "val")
    if train_data.signature != validation.signature:
        raise ValueError("Train/val feature identity differs")
    if (cfg.train_batch_size < 2 or cfg.max_steps < 1 or cfg.eval_every < 1 or cfg.patience < 1
            or cfg.temperature <= 0 or cfg.learning_rate <= 0 or cfg.weight_decay < 0):
        raise ValueError("Invalid training settings")
    if (not np.isfinite([cfg.semantic_weight, cfg.semantic_temperature]).all()
            or not 0 <= cfg.semantic_weight <= 1 or cfg.semantic_temperature <= 0
            or cfg.selection_metric not in ("R@5", "report_cosine_top1")):
        raise ValueError("Invalid semantic weight, temperature or selection metric")
    spec = training_spec(cfg, train_data.signature)
    checkpoint = cfg.run_dir / "best.pt"
    summary_path = cfg.run_dir / "training_summary.json"
    if checkpoint.exists():
        if not summary_path.exists():
            raise FileExistsError("Partial run detected. Choose a new run_name; existing output is preserved.")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("training_spec") != spec:
            raise ValueError("Existing run has different settings; choose a new run_name")
        load_adapter(cfg, train_data.signature)
        print("Reusing completed run:", cfg.run_dir)
        return pd.read_csv(cfg.run_dir / "history.csv")
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    save_json(asdict(cfg), cfg.run_dir / "config.json")
    indices = training_indices(cfg, train_data.rows)
    subset = train_data.rows.iloc[indices]
    subset[["uid", "patient_id", "group_id"]].to_csv(cfg.run_dir / "training_uids.csv", index=False)
    seed_everything(cfg.seed)
    images = torch.from_numpy(train_data.images[indices]).to(device())
    texts = torch.from_numpy(train_data.texts[indices]).to(device())
    teacher = (torch.from_numpy(load_report_features(cfg, "train")[indices]).to(device())
               if cfg.semantic_weight > 0 else None)
    val_teacher = (load_report_features(cfg, "val")
                   if cfg.selection_metric == "report_cosine_top1" else None)
    adapter = ImageAdapter(images.shape[1]).to(device())
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    batch_size = min(cfg.train_batch_size, len(indices))
    started = time.perf_counter()

    def validation_metrics(scores):
        result = rank_scores(scores, cfg.gallery_seed)
        metrics = {"val_R@5": result["metrics"]["R@5"]}
        if val_teacher is not None:
            top1 = result["order"][:, 0]
            metrics["val_report_cosine_top1"] = float(np.mean(np.clip(np.einsum(
                "nd,nd->n", val_teacher, val_teacher[top1]), -1, 1)))
        return metrics

    metric_key = "val_" + cfg.selection_metric

    def save_checkpoint(step, metrics):
        record = {"state_dict": {key: value.detach().cpu() for key, value in adapter.state_dict().items()},
                  "dimension": images.shape[1], "feature_signature": train_data.signature,
                  "training_spec": spec, "step": step, **metrics,
                  "selection_metric": cfg.selection_metric, "selection_score": metrics[metric_key]}
        temporary = cfg.run_dir / "best.pending.pt"
        torch.save(record, temporary)
        temporary.replace(checkpoint)

    frozen_scores = score_features(validation)
    identity_scores = score_features(validation, adapter)
    if not np.allclose(identity_scores, frozen_scores, atol=1e-6):
        raise ValueError("Identity adapter failed to reproduce frozen similarities")
    best_metrics = validation_metrics(identity_scores)
    best = best_metrics[metric_key]
    save_checkpoint(0, best_metrics)
    history = [{"step": 0, "train_loss": None, "paired_loss": None, "semantic_loss": None,
                **best_metrics, "pairs_seen": 0, "elapsed_seconds": 0.0}]
    stale, step, best_step, pairs_seen, cycles = 0, 0, 0, 0, 0
    total_loss, interval_pairs, largest_batch = 0.0, 0, 0
    total_paired, total_semantic = 0.0, 0.0
    while step < cfg.max_steps and stale < cfg.patience:
        cycles += 1
        batches = list(torch.randperm(len(images), device=device()).split(batch_size))
        if len(batches[-1]) == 1:
            last = batches.pop()
            batches[-1] = torch.cat([batches[-1], last])
        for batch in batches:
            largest_batch = max(largest_batch, len(batch))
            adapter.train()
            optimizer.zero_grad(set_to_none=True)
            loss, paired_loss, semantic_loss = semantic_contrastive_loss(
                adapter(images[batch]), texts[batch], teacher[batch] if teacher is not None else None,
                cfg.temperature, cfg.semantic_temperature, cfg.semantic_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            step += 1
            pairs_seen += len(batch)
            total_loss += loss.item() * len(batch)
            total_paired += paired_loss.item() * len(batch)
            total_semantic += semantic_loss.item() * len(batch)
            interval_pairs += len(batch)
            if step % cfg.eval_every == 0 or step == cfg.max_steps:
                metrics = validation_metrics(score_features(validation, adapter))
                score = metrics[metric_key]
                history.append({"step": step, "train_loss": total_loss / interval_pairs,
                                "paired_loss": total_paired / interval_pairs,
                                "semantic_loss": total_semantic / interval_pairs, **metrics,
                                "pairs_seen": pairs_seen, "elapsed_seconds": time.perf_counter() - started})
                pd.DataFrame(history).to_csv(cfg.run_dir / "history.csv", index=False)
                print(f"{cfg.run_name}: step={step}, loss={total_loss / interval_pairs:.4f}, {cfg.selection_metric}={score:.4f}")
                total_loss, interval_pairs, total_paired, total_semantic = 0.0, 0, 0.0, 0.0
                if score > best:
                    best, best_step, stale = score, step, 0
                    best_metrics = metrics
                    save_checkpoint(step, metrics)
                else:
                    stale += 1
            if step >= cfg.max_steps or stale >= cfg.patience:
                break
    summary = {"training_spec": spec, "best_step": best_step, "best_val_R@5": best_metrics["val_R@5"],
               "selection_metric": cfg.selection_metric, "best_selection_score": best,
               "selected_validation_metrics": best_metrics,
               "updates": step, "shuffle_cycles_started": cycles, "pairs_seen": pairs_seen,
               "effective_batch_size": batch_size, "largest_actual_batch": largest_batch,
               "unique_training_reports": int(subset.report.nunique()),
               "trainable_parameters": sum(p.numel() for p in adapter.parameters()),
               "elapsed_seconds": time.perf_counter() - started}
    # Reload verification checks checkpoint metadata; it never reads test.
    restored = load_adapter(cfg, train_data.signature)
    restored_score = validation_metrics(score_features(validation, restored))[metric_key]
    if restored_score != best:
        raise ValueError("Restored checkpoint did not reproduce validation score")
    save_json(summary, summary_path)
    return pd.DataFrame(history)
