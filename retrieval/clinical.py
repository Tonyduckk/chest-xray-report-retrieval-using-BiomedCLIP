"""Proposal 的 CheXbert 临床指标：原报告与检索 top-1 报告的病理标签一致性。"""

import importlib.util

import numpy as np
import pandas as pd
import torch
from transformers import BertTokenizer
from tqdm.auto import tqdm

from .utils import device, file_hash, save_json


# 顺序严格对应官方 CheXbert 的 14 个输出头；这里只报告常用的五种病理。
CONDITIONS = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
              "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax",
              "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices", "No Finding"]
FIVE = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]


# 官方标签 0=blank、1=positive、2=negative、3=uncertain。
# 仅在 reference=1/2 的位置计分；retrieved=1 才算阳性，并报告未知率和覆盖率。
def agreement(reference, retrieved):
    """
    Measure agreement for five pathologies using CheXbert report labels.

    Args:
    - reference: Integer array of shape (N, 14) for the original reports,
      with columns in CONDITIONS order.
    - retrieved: Integer array of shape (N, 14) for the retrieved reports,
      aligned with the same N queries.

    Returns:
    - A tuple (per_class, summary): a DataFrame of per-class F1/counts/coverage
      and a dictionary of micro-F1, macro-F1, coverage, and included class count.

    Notes:
    - Codes are 0=blank, 1=positive, 2=negative, and 3=uncertain.
    - Scores only reference codes 1/2; retrieved code 1 alone counts as positive.
    - Undefined F1 values are NaN in the table and None in the summary.
    """
    records = []
    for name in FIVE:
        index = CONDITIONS.index(name)
        ref, pred = reference[:, index], retrieved[:, index]
        valid = np.isin(ref, [1, 2])
        truth, prediction = ref[valid] == 1, pred[valid] == 1
        tp = int((truth & prediction).sum())
        fp = int((~truth & prediction).sum())
        fn = int((truth & ~prediction).sum())
        denominator = 2 * tp + fp + fn
        records.append({"condition": name, "TP": tp, "FP": fp, "FN": fn,
            "F1": 2 * tp / denominator if denominator else np.nan,
            "reference_coverage": float(valid.mean()),
            "retrieved_unknown_fraction": float(np.isin(pred[valid], [0, 3]).mean()) if valid.any() else np.nan})
    per_class = pd.DataFrame(records)
    tp, fp, fn = per_class[["TP", "FP", "FN"]].sum()
    denominator = 2 * tp + fp + fn
    summary = {"micro_F1": float(2 * tp / denominator) if denominator else None,
               "macro_F1": float(per_class.F1.mean()) if per_class.F1.notna().any() else None,
               "macro_included_classes": int(per_class.F1.notna().sum()),
               "reference_coverage": float(per_class.reference_coverage.mean())}
    return per_class, summary


def evaluate_clinical(cfg, evaluation):
    """
    Compare reference and top-1 retrieved reports with the official CheXbert.

    Args:
    - cfg: Config containing paths to the official CheXbert source/checkpoint
      and the current experiment output directory.
    - evaluation: Dictionary returned by evaluate, including aligned report
      rows and each method's candidate ranking.

    Returns:
    - A pandas DataFrame of clinical agreement summaries, one row per method.

    Notes:
    - Labels report text, not image pixels; CheXbert is not trained here.
    - Saves labels, per-class metrics, the comparison table, and the scoring
      protocol under cfg.run_dir / evaluation["split"].
    """
    source = cfg.chexbert_repo / "src" / "models" / "bert_labeler.py"
    if not source.is_file() or not cfg.chexbert_checkpoint.is_file():
        raise FileNotFoundError("Download official CheXbert source/checkpoint; see README.md")
    # 从官方源码文件加载，避免与项目自身模块名称冲突。
    specification = importlib.util.spec_from_file_location("official_chexbert_labeler", source)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    labeler = module.bert_labeler()
    # 只加载你从官方来源取得且信任的 checkpoint。
    checkpoint = torch.load(cfg.chexbert_checkpoint, map_location="cpu", weights_only=False)
    state = {key.removeprefix("module."): value for key, value in checkpoint["model_state_dict"].items()}
    for key in ("bert.embeddings.position_ids", "bert.embeddings.token_type_ids"):
        if key not in labeler.state_dict():
            state.pop(key, None)  # 旧版 BERT 的非学习 buffer。
    labeler.load_state_dict(state, strict=True)
    del checkpoint, state
    labeler.requires_grad_(False).eval().to(device())
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    texts = evaluation["features"].rows.report.tolist()
    unique_texts = list(dict.fromkeys(texts))
    labels = []
    for start in tqdm(range(0, len(unique_texts), 8), desc="CheXbert"):
        tokens = tokenizer(unique_texts[start:start + 8], padding=True, truncation=True,
                           max_length=512, return_tensors="pt").to(device())
        with torch.no_grad():
            logits = labeler(tokens["input_ids"], tokens["attention_mask"])
        labels.append(torch.stack([item.argmax(-1) for item in logits], dim=1).cpu().numpy())
    lookup = dict(zip(unique_texts, np.concatenate(labels)))
    reference = np.stack([lookup[text] for text in texts])
    directory = cfg.run_dir / evaluation["split"]
    np.save(directory / "chexbert_labels.npy", reference, allow_pickle=False)
    table = []
    for method, result in evaluation["methods"].items():
        per_class, summary = agreement(reference, reference[result["order"][:, 0]])
        per_class.to_csv(directory / f"{method}_chexbert_classes.csv", index=False)
        table.append({"method": method, **summary})
    table = pd.DataFrame(table)
    table.to_csv(directory / "clinical_comparison.csv", index=False)
    save_json({"checkpoint_sha256": file_hash(cfg.chexbert_checkpoint), "conditions": FIVE,
               "input": "Impression + Findings; max 512 tokens", "reference_valid_codes": [1, 2],
               "positive_code": 1, "unknown_prediction_treated_as": "not positive"},
              directory / "clinical_protocol.json")
    print(table.to_string(index=False))
    return table
