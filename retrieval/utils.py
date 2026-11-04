"""少量公共工具：保存记录、检查文件身份和固定随机种子。"""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch


# 文件摘要用于防止改动数据划分后误用旧特征或 checkpoint。
def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


# 固定训练随机性；验证和测试始终使用 eval 模式。
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
