"""CheXbert evaluation of report text, including a saved-results-only entry point."""

import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import re

import numpy as np
import pandas as pd
import torch
from transformers import BertTokenizer
from tqdm.auto import tqdm

from .chexbert_assets import ensure_chexbert, TOKENIZER_REPO, TOKENIZER_REVISION
from .utils import device, save_json


CONDITIONS = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
              "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax",
              "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices", "No Finding"]
FIVE = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
# Internal head codes, NOT the converted CSV codes used by the upstream CLI:
# 0=blank, 1=positive, 2=negative, 3=uncertain. No Finding has two outputs only.


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _validate_labels(labels):
    values = np.asarray(labels)
    if (values.ndim != 2 or values.shape[1] != 14 or len(values) == 0
            or not np.issubdtype(values.dtype, np.integer)
            or not np.isin(values[:, :13], [0, 1, 2, 3]).all()
            or not np.isin(values[:, 13], [0, 1]).all()):
        raise ValueError("Expected nonempty (N,14) integer CheXbert internal head codes")
    return values


def agreement(reference, retrieved):
    """Compare five pathology labels, retaining the original known-reference F1.

    Args:
    - reference: (N,14) raw CheXbert head predictions for original reports.
    - retrieved: Matching predictions for actual retrieved Top-1 reports.

    Returns:
    - (per_class, summary). Positive F1 uses only reference codes 1/2;
      retrieved blank/uncertain count as not positive. Separate polarity
      agreement/contradiction rates use positions where BOTH codes are 1/2.
      Coverage is reported so omitted/uncertain labels are not hidden.
    """
    reference, retrieved = _validate_labels(reference), _validate_labels(retrieved)
    if reference.shape != retrieved.shape:
        raise ValueError("Reference/retrieved labels must be aligned")
    records = []
    for name in FIVE:
        index = CONDITIONS.index(name)
        ref, pred = reference[:, index], retrieved[:, index]
        valid = np.isin(ref, [1, 2])
        both = valid & np.isin(pred, [1, 2])
        truth, prediction = ref[valid] == 1, pred[valid] == 1
        tp = int((truth & prediction).sum())
        fp = int((~truth & prediction).sum())
        fn = int((truth & ~prediction).sum())
        denominator = 2 * tp + fp + fn
        known = int(both.sum())
        matches = int((ref[both] == pred[both]).sum())
        records.append({"condition": name, "TP": tp, "FP": fp, "FN": fn,
            "F1": 2 * tp / denominator if denominator else np.nan,
            "reference_known": int(valid.sum()), "both_known": known,
            "polarity_matches": matches, "polarity_contradictions": known - matches,
            "reference_coverage": float(valid.mean()), "both_known_coverage": float(both.mean()),
            "retrieved_unknown_fraction": float(np.isin(pred[valid], [0, 3]).mean()) if valid.any() else np.nan,
            "polarity_agreement": matches / known if known else np.nan,
            "polarity_contradiction_rate": (known - matches) / known if known else np.nan})
    per_class = pd.DataFrame(records)
    tp, fp, fn = (int(per_class[key].sum()) for key in ("TP", "FP", "FN"))
    denominator = 2 * tp + fp + fn
    known = int(per_class.both_known.sum())
    matches = int(per_class.polarity_matches.sum())
    reference_known = int(per_class.reference_known.sum())
    summary = {"micro_F1": 2 * tp / denominator if denominator else None,
               "macro_F1": float(per_class.F1.mean()) if per_class.F1.notna().any() else None,
               "macro_included_classes": int(per_class.F1.notna().sum()),
               "reference_coverage": float(per_class.reference_coverage.mean()),
               "both_known_coverage": float(per_class.both_known_coverage.mean()),
               "retrieved_unknown_fraction": (reference_known - known) / reference_known if reference_known else None,
               "polarity_agreement": matches / known if known else None,
               "polarity_contradiction_rate": (known - matches) / known if known else None}
    return per_class, summary


def label_reports(cfg, texts, *, batch_size=4):
    """Label report strings using frozen official weights and a content cache.

    Args:
    - cfg: Official source/checkpoint paths and model cache directory.
    - texts: Nonempty report strings; duplicates are encoded only once.
    - batch_size: Small inference batch for the user's GPU, default four.

    Returns:
    - (labels, protocol), with raw (N,14) labels aligned with input text order.
      Cache identity includes weights, source, tokenizer and library versions.
      No image encoder, adapter checkpoint, optimizer or training is invoked.
    """
    if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("CheXbert requires nonempty report strings")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("CheXbert batch_size must be positive")
    assets = ensure_chexbert(cfg, download=False)
    protocol = {"format": "chexbert_report_labels_v2", "assets": assets,
                "conditions": CONDITIONS, "max_length": 512,
                "codes": {"0": "blank", "1": "positive", "2": "negative", "3": "uncertain"},
                "no_finding_codes": {"0": "no", "1": "yes"},
                "versions": {name: importlib.metadata.version(name) for name in
                             ("torch", "transformers", "tokenizers")}}
    cache_dir = cfg.model_dir / "chexbert_label_cache" / _digest(protocol)
    cache_path = cache_dir / "labels.json"
    cached = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    unique = list(dict.fromkeys(texts))
    pending = [text for text in unique if _digest(text) not in cached]
    if pending:
        source = cfg.chexbert_repo / "src" / "models" / "bert_labeler.py"
        specification = importlib.util.spec_from_file_location("official_chexbert_labeler", source)
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        labeler = module.bert_labeler()
        checkpoint = torch.load(cfg.chexbert_checkpoint, map_location="cpu", weights_only=True)
        state = {key.removeprefix("module."): value
                 for key, value in checkpoint["model_state_dict"].items()}
        for key in ("bert.embeddings.position_ids", "bert.embeddings.token_type_ids"):
            if key not in labeler.state_dict():
                state.pop(key, None)
        labeler.load_state_dict(state, strict=True)
        del checkpoint, state
        labeler.requires_grad_(False).eval().to(device())
        tokenizer = BertTokenizer.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REVISION,
                                                  cache_dir=str(cfg.model_dir / "hf_cache"))
        try:
            for start in tqdm(range(0, len(pending), batch_size), desc="CheXbert unique reports"):
                batch = pending[start:start + batch_size]
                tokens = tokenizer(batch, padding=True, truncation=True, max_length=512,
                                   return_tensors="pt").to(device())
                with torch.no_grad():
                    logits = labeler(tokens["input_ids"], tokens["attention_mask"])
                    labels = torch.stack([item.argmax(-1) for item in logits], dim=1).cpu().numpy()
                _validate_labels(labels)
                for text, values in zip(batch, labels):
                    cached[_digest(text)] = values.tolist()
                save_json(cached, cache_path)
        finally:
            del labeler
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    labels = _validate_labels(np.asarray([cached[_digest(text)] for text in texts]))
    save_json(protocol, cache_dir / "protocol.json")
    return labels, protocol


def _evaluate_frames(cfg, frames, split):
    if not frames:
        raise ValueError("No report comparisons supplied")
    directory = cfg.run_dir / split
    directory.mkdir(parents=True, exist_ok=True)
    all_texts = list(dict.fromkeys(text for frame in frames.values()
        for column in ("reference_report", "retrieved_report") for text in frame[column]))
    labels, protocol = label_reports(cfg, all_texts)
    lookup = dict(zip(all_texts, labels))
    label_table = pd.DataFrame(labels, columns=CONDITIONS)
    label_table.insert(0, "report", all_texts)
    label_table.to_csv(directory / "chexbert_report_labels.csv", index=False)
    table = []
    reference_texts = None
    for method, frame in frames.items():
        if reference_texts is not None and frame.reference_report.tolist() != reference_texts:
            raise ValueError("Methods must use the same reference reports in the same order")
        reference_texts = frame.reference_report.tolist()
        reference = np.stack([lookup[text] for text in frame.reference_report])
        retrieved = np.stack([lookup[text] for text in frame.retrieved_report])
        per_class, summary = agreement(reference, retrieved)
        per_class.to_csv(directory / f"{method}_chexbert_classes.csv", index=False)
        pairs = frame.copy()
        for index, name in enumerate(CONDITIONS):
            pairs[f"reference_{name}"] = reference[:, index]
            pairs[f"retrieved_{name}"] = retrieved[:, index]
        pairs.to_csv(directory / f"{method}_chexbert_pairs.csv", index=False)
        table.append({"method": method, **summary})
    table = pd.DataFrame(table)
    table.to_csv(directory / "clinical_comparison.csv", index=False)
    save_json({**protocol, "input": "saved report text (Impression + Findings), truncated at 512 tokens",
        "evaluated_conditions": FIVE, "reference_valid_codes": [1, 2], "positive_code": 1,
        "unknown_prediction_treated_as": "not positive for F1; excluded from explicit polarity metrics",
        "polarity_metric_denominator": "positions where both reference and retrieved labels are 1 or 2",
        "ordered_reference_sha256": _digest(reference_texts),
        "role": "post-hoc text evaluation only; no training or checkpoint selection"},
        directory / "clinical_protocol.json")
    print(table.to_string(index=False))
    return table


def evaluate_clinical(cfg, evaluation):
    """Evaluate an in-memory retrieval bundle without altering its ranking.

    Args:
    - cfg: Current output paths and CheXbert assets.
    - evaluation: Features, named ranking results and split from clinical_bundle.

    Returns:
    - Per-method clinical label metrics; raw labels and per-query comparisons
      are saved alongside the existing retrieval results.
    """
    rows = evaluation["features"].rows
    frames = {}
    for name, result in evaluation["methods"].items():
        selected = result["order"][:, 0]
        frames[name] = pd.DataFrame({"query_uid": rows.uid,
            "top1_uid": rows.uid.to_numpy()[selected], "reference_report": rows.report,
            "retrieved_report": rows.report.to_numpy()[selected]})
    return _evaluate_frames(cfg, frames, evaluation["split"])


def evaluate_saved_clinical(cfg, split="val", *, show_plot=True):
    """Add CheXbert to SAVED report pairs, with no retrieval or training rerun.

    Args:
    - cfg: Existing study run_name and resource paths.
    - split: Saved val or previously unlocked test result directory.
    - show_plot: Display the comparison in a Notebook; False only saves PNG.

    Returns:
    - Updated final overview with clinical metrics. Existing retrieval and
      BERTScore columns are preserved; no .pt checkpoint is changed.
    """
    if split not in ("val", "test"):
        raise ValueError("Use val or test")
    if split == "test" and not (cfg.run_dir / "final_protocol.json").is_file():
        raise ValueError("Test must already have been explicitly unlocked")
    directory = cfg.run_dir / split
    overview_path = directory / "final_overview.csv"
    overview = pd.read_csv(overview_path)
    if overview.method.duplicated().any() or set(overview.split) != {split}:
        raise ValueError("Invalid saved overview methods/split")
    frames = {}
    common_uids, common_reports = None, None
    for name in overview.method:
        if not re.fullmatch(r"[A-Za-z0-9_]+", name):
            raise ValueError("Unexpected method name in saved results")
        frame = pd.read_csv(directory / f"{name}_report_scores.csv",
                            dtype={"query_uid": str, "top1_uid": str}, keep_default_na=False)
        required = {"query_uid", "top1_uid", "reference_report", "retrieved_report"}
        if not required.issubset(frame) or frame.empty or frame.query_uid.duplicated().any():
            raise ValueError(f"Invalid saved report pairs: {name}")
        uids, reports = frame.query_uid.tolist(), frame.reference_report.tolist()
        if common_uids is not None and (uids != common_uids or reports != common_reports):
            raise ValueError("Saved methods use different query/reference rows")
        common_uids, common_reports = uids, reports
        report_by_uid = dict(zip(uids, reports))
        if any(report_by_uid.get(uid) != report for uid, report in
               zip(frame.top1_uid, frame.retrieved_report)):
            raise ValueError("Saved Top-1 UID/text pairing is inconsistent")
        if "queries" in overview and int(overview.loc[overview.method.eq(name), "queries"].iloc[0]) != len(frame):
            raise ValueError("Saved query count differs from overview")
        frames[name] = frame[["query_uid", "top1_uid", "reference_report", "retrieved_report"]].copy()
    clinical = _evaluate_frames(cfg, frames, split)
    old_metrics = [column for column in clinical if column != "method"]
    updated = overview.drop(columns=old_metrics, errors="ignore").merge(
        clinical, on="method", how="left", validate="one_to_one")
    backup = directory / "final_overview_before_chexbert.csv"
    if not backup.exists():
        backup.write_bytes(overview_path.read_bytes())
    updated.to_csv(overview_path, index=False)
    status_path = directory / "completion_status.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        status.update(chexbert_completed=True, clinical_evaluation_pending=False)
        save_json(status, status_path)
    from . import vis_utils
    import inspect
    # A running Notebook can retain the helper from before show= was added,
    # even after clinical.py itself is reloaded. Refresh only that stale module.
    if "show" not in inspect.signature(vis_utils.plot_report_metrics).parameters:
        from importlib import reload
        reload(vis_utils)
    plot_report_metrics = vis_utils.plot_report_metrics
    plot_report_metrics(updated, f"CheXbert added — {split}",
                        cfg.run_dir / "figures" / f"final_content_chexbert_{split}.png", show=show_plot)
    return updated


if __name__ == "__main__":
    import argparse
    from .config import Config
    parser = argparse.ArgumentParser(description="CheXbert on saved report pairs; no training rerun")
    parser.add_argument("--run-name", default="semantic_fusion_v3")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--checkpoint", type=str)
    arguments = parser.parse_args()
    config = Config(run_name=arguments.run_name)
    if arguments.checkpoint:
        from pathlib import Path
        config.chexbert_checkpoint = Path(arguments.checkpoint)
    ensure_chexbert(config)
    import matplotlib
    matplotlib.use("Agg")
    evaluate_saved_clinical(config, arguments.split, show_plot=False)
