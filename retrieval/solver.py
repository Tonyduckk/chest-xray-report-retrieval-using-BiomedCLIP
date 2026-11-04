"""参考 assignment 的 solver.py：管理训练、validation 和最佳 checkpoint。"""

from dataclasses import asdict

import pandas as pd
import torch

from .evaluate import rank_scores, score_features
from .features import load_features
from .models.biomedclip import ImageAdapter, contrastive_loss
from .utils import device, save_json, seed_everything


def train(cfg):
    """
    Train only the image adapter and select it by validation Recall@5.

    Args:
    - cfg: Config specifying cached train/val features, optimizer settings,
      contrastive temperature, batch size, early stopping, and run_name.

    Returns:
    - A pandas DataFrame with epoch, train_loss, and val_R@5 columns,
      including the untrained epoch-0 validation score.

    Notes:
    - Uses shuffled training pairs and in-batch report negatives.
    - Saves best.pt, history.csv, and config.json under cfg.run_dir.
    - Tied validation scores keep the earlier checkpoint; test is not used.

    Raises:
    - FileExistsError: If best.pt already exists for this run_name.
    """
    train_data, validation = load_features(cfg, "train"), load_features(cfg, "val")
    if train_data.signature != validation.signature:
        raise ValueError("Train/val feature versions differ; re-extract them together")
    if len(train_data.rows) < 2 or cfg.train_batch_size < 2:
        raise ValueError("Contrastive training needs at least two pairs per batch")
    if cfg.max_epochs < 1 or cfg.patience < 1 or cfg.temperature <= 0:
        raise ValueError("Epochs, patience and temperature must be positive")
    checkpoint = cfg.run_dir / "best.pt"
    if checkpoint.exists():
        raise FileExistsError("This run already has a checkpoint; choose a new run_name for a new experiment")
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    save_json(asdict(cfg), cfg.run_dir / "config.json")
    seed_everything(cfg.seed)
    images = torch.from_numpy(train_data.images).to(device())
    texts = torch.from_numpy(train_data.texts).to(device())
    adapter = ImageAdapter(images.shape[1]).to(device())
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    # 保存 epoch 0：如果训练始终没有提高，最佳模型就是初始恒等层，而不是虚报提升。
    def save_checkpoint(epoch, score):
        torch.save({"state_dict": {key: value.detach().cpu() for key, value in adapter.state_dict().items()},
                    "dimension": images.shape[1], "feature_signature": train_data.signature,
                    "epoch": epoch, "val_R@5": score}, checkpoint)

    best = rank_scores(score_features(validation, adapter), cfg.gallery_seed)["metrics"]["R@5"]
    save_checkpoint(0, best)
    history = [{"epoch": 0, "train_loss": None, "val_R@5": best}]
    stale_epochs = 0
    for epoch in range(1, cfg.max_epochs + 1):
        adapter.train()
        # 每轮无放回打乱 train studies；每个 batch 的其他 B-1 份报告即负例。
        # 最后只剩一个样本时合并到前一批，避免 singleton 的对比损失恒为零。
        batches = list(torch.randperm(len(images), device=device()).split(cfg.train_batch_size))
        if len(batches[-1]) == 1:
            last = batches.pop()
            batches[-1] = torch.cat([batches[-1], last])
        total_loss = 0.0
        for indices in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = contrastive_loss(adapter(images[indices]), texts[indices], cfg.temperature)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
        score = rank_scores(score_features(validation, adapter), cfg.gallery_seed)["metrics"]["R@5"]
        history.append({"epoch": epoch, "train_loss": total_loss / len(images), "val_R@5": score})
        pd.DataFrame(history).to_csv(cfg.run_dir / "history.csv", index=False)
        print(f"Epoch {epoch:02d}: loss={history[-1]['train_loss']:.4f}, val R@5={score:.4f}")
        # 相同 R@5 保留较早 epoch，不使用 test 或训练 loss 选最佳模型。
        if score > best:
            best, stale_epochs = score, 0
            save_checkpoint(epoch, score)
        else:
            stale_epochs += 1
        if stale_epochs >= cfg.patience:
            break
    print("Best checkpoint:", checkpoint)
    return pd.DataFrame(history)


# 可独立执行：先准备数据/特征，再在 project 目录运行 python -m retrieval.solver。
if __name__ == "__main__":
    from .config import Config
    train(Config())
