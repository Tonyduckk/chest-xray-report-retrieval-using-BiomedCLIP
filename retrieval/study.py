"""Full-training-set semantic-loss and fusion ablations; historical runs stay intact."""

from dataclasses import asdict, fields, replace
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .evaluate import rank_scores, score_features
from .features import load_features, normalize_rows
from .models.biomedclip import load_adapter
from .protocol import training_spec
from .semantic import load_report_features, report_metrics, teacher_identity
from .solver import load_training_history
from .utils import file_hash, save_json


def _canonical(value):
    return json.loads(json.dumps(value, default=str, sort_keys=True))


def _save_fixed(record, path):
    record = _canonical(record)
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != record:
            raise ValueError(f"Saved plan/selection changed: {path}. Choose a new run_name.")
    else:
        save_json(record, path)
    return record


def prepare_study(cfg, alphas, weights, temperatures):
    """Pin randomly sampled candidates before looking at validation outcomes.

    Args:
    - cfg: New study directory and common full-data optimizer configuration.
    - alphas: Frontal fusion weights including 0, 0.5 and 1 controls.
    - weights: Positive semantic mixture candidates; lambda=0 is added as control.
    - temperatures: Positive teacher softmax temperatures.

    Returns:
    - Immutable study plan. Re-running identical settings is allowed.
    """
    if cfg.train_samples is not None or cfg.sample_budgets:
        raise ValueError("This workflow trains on ALL train studies only")
    if cfg.selection_metric not in ("R@5", "report_cosine_top1"):
        raise ValueError("Unsupported checkpoint/parameter selection metric")
    arrays = [list(map(float, values)) for values in (alphas, weights, temperatures)]
    if any(not values or len(set(values)) != len(values) or not np.isfinite(values).all()
           for values in arrays):
        raise ValueError("Candidates must be finite, nonempty and unique")
    alphas, weights, temperatures = arrays
    if (not {0.0, 0.5, 1.0}.issubset(alphas) or any(not 0 <= x <= 1 for x in alphas)
            or any(not 0 < x <= 1 for x in weights) or any(x <= 0 for x in temperatures)):
        raise ValueError("Invalid fusion weights, semantic weights or temperatures")
    train = load_features(replace(cfg, view="frontal"), "train")
    teacher_identity(cfg)
    record = {"format": "semantic_fusion_study_v3", "config": asdict(cfg),
              "manifest_sha256": file_hash(cfg.manifest_path),
              "student_shared_signature": train.metadata["shared_signature"],
              "teacher_protocol_sha256": file_hash(cfg.semantic_dir / "protocol.json"),
              "teacher_train_sha256": file_hash(cfg.semantic_dir / "train.npz"),
              "teacher_val_sha256": file_hash(cfg.semantic_dir / "val.npz"),
              "fusion_alphas": alphas, "semantic_weights": weights,
              "semantic_temperatures": temperatures,
              "selection_metric": cfg.selection_metric,
              "semantic_selection": "one common lambda/tau maximizing mean validation score across B,D,W",
              "tie_break": "earliest declared candidate; earliest checkpoint step",
              "train_studies": len(train.rows), "training_data": "all train studies; no val/test negatives"}
    target = cfg.run_dir / "study_plan.json"
    if not target.exists() and (cfg.run_dir / "final_protocol.json").exists():
        raise ValueError("Do not create a new plan after final test is unlocked")
    return _save_fixed(record, target)


def _check_plan(cfg, plan):
    current = prepare_study(cfg, plan["fusion_alphas"], plan["semantic_weights"],
                            plan["semantic_temperatures"])
    if current != plan:
        raise ValueError("Study configuration changed")


def method(run, adapted=False):
    """Package a run configuration and whether its W checkpoint is required."""
    return {"cfg": run, "adapted": adapted}


def frozen_methods(cfg):
    """Return frozen frontal A, lateral L, and equal-mean C controls."""
    return {name: method(replace(cfg, view=view, fusion_alpha=0.5,
                                run_name=f"{cfg.run_name}/{name}"))
            for name, view in (("A", "frontal"), ("L", "lateral"), ("C", "dual"))}


def historical_methods(cfg, run_name="abcd_v1", search_name="random_grid_v2"):
    """Read completed full-data historical configs without editing old outputs.

    Args:
    - cfg: Current paths; historical checkpoints must share the same data/cache.
    - run_name: Existing base experiment directory.
    - search_name: Existing completed search whose winners should be compared.

    Returns:
    - Available original and tuned B/D mappings; missing runs are listed.
    """
    base = cfg.output_dir / "runs" / run_name
    paths = {"B_previous": base / "B_all", "D_previous": base / "D_all"}
    selection_path = base / search_name / "best_parameters.json"
    if selection_path.is_file():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        for family in ("B", "D"):
            item = selection["winners"][f"{family}_tuned"]
            path = cfg.output_dir / "runs" / item["run_name"]
            if file_hash(path / "best.pt") != item["checkpoint_sha256"]:
                raise ValueError("Historical selected checkpoint changed")
            paths[f"{family}_previous_tuned"] = path
    path_fields = ("data_dir", "output_dir", "model_dir", "patient_map_csv", "chexbert_repo", "chexbert_checkpoint")
    allowed = {item.name for item in fields(Config)}
    methods = {}
    for label, path in paths.items():
        if not (path / "training_summary.json").is_file():
            print("Historical run unavailable:", label)
            continue
        values = json.loads((path / "config.json").read_text(encoding="utf-8"))
        values = {key: value for key, value in values.items() if key in allowed}
        for key in path_fields:
            if values.get(key) is not None:
                values[key] = Path(values[key])
        # Permit moving the repository without changing training/data identities.
        values.update(data_dir=cfg.data_dir, output_dir=cfg.output_dir, model_dir=cfg.model_dir)
        run = Config(**values)
        if run.train_samples is not None:
            raise ValueError("Historical comparison must use full training data")
        load_training_history(run)
        methods[label] = method(run, True)
    return methods


def evaluate_methods(cfg, methods, *, split="val", final_test=False):
    """Evaluate actual rankings plus report content, writing ONLY to the new study.

    Args:
    - cfg: Current study output directory and independent report cache.
    - methods: Named method dictionaries produced by this module.
    - split: val during development, test after explicit protocol freeze.
    - final_test: Required for test; saved plan and every checkpoint are checked.

    Returns:
    - Bundle compatible with existing case/clinical/diagnostic visualization.
      Random is included once. No reference text is used to rank candidates.
    """
    if split not in ("val", "test") or not methods:
        raise ValueError("Supply methods and a valid evaluation split")
    if split == "test":
        if not final_test:
            raise ValueError("Test requires explicit unlocking")
        freeze_study(cfg, methods, require_existing=True)
    teacher = load_report_features(cfg, split)
    reference_features = load_features(replace(cfg, view="frontal"), split)
    expected_identity = (reference_features.rows.uid.tolist(),
                         reference_features.metadata["shared_signature"])
    directory = cfg.run_dir / split
    directory.mkdir(parents=True, exist_ok=True)
    evaluations, records, query_tables = {}, [], {}
    common = None
    for name, entry in methods.items():
        run, adapted = entry["cfg"], entry["adapted"]
        features = load_features(run, split)
        identity = (features.rows.uid.tolist(), features.metadata["shared_signature"])
        if identity != expected_identity:
            raise ValueError("Student rows/protocol differ from this study and its teacher cache")
        if common is not None and identity != common:
            raise ValueError("Methods must share query/gallery rows and student encoder")
        common = identity
        adapter = load_adapter(run, features.signature) if adapted else None
        result = rank_scores(score_features(features, adapter), cfg.gallery_seed)
        n = len(features.rows)
        random = rank_scores(np.random.default_rng(cfg.gallery_seed).random((n, n)), cfg.gallery_seed)
        selected = "adapter" if adapted else "frozen"
        evaluations[name] = {"features": features, "methods": {selected: result, "random": random},
                             "selected_method": selected, "label": name, "cfg": run, "split": split}
        for label, scored in (([("Random", random)] if not records else []) + [(name, result)]):
            metrics, queries = report_metrics(features, scored, teacher)
            query_tables[label] = queries
            queries.to_csv(directory / f"{label}_report_scores.csv", index=False)
            records.append({"method": label, "view": "shared" if label == "Random" else run.view,
                "split": split, "queries": n, "gallery_size": n,
                "train_samples": training_spec(run, features.signature)["actual_train_samples"]
                                 if adapted and label != "Random" else 0,
                "fusion_alpha": run.fusion_alpha if run.view == "dual" and label != "Random" else np.nan,
                "semantic_weight": run.semantic_weight if adapted and label != "Random" else 0,
                "semantic_temperature": run.semantic_temperature if adapted and label != "Random" else np.nan,
                "checkpoint_selection": run.selection_metric if adapted and label != "Random" else "none",
                **scored["metrics"], **metrics})
    table = pd.DataFrame(records)
    return {"table": table, "evaluations": evaluations, "report_queries": query_tables, "split": split}


def fusion_diagnostics(cfg, alphas):
    """Inspect TRAIN view agreement and verify fixed-weight score equivalence.

    Args:
    - cfg: Shared student feature cache; no test reads or model inference.
    - alphas: Frontal weights to verify on a bounded train-only example.

    Returns:
    - Per-study cosines/norms and numerical equivalence diagnostics. The two
      fusion scores differ only by a positive query-wise constant; near ties
      may reorder in floating-point arithmetic, not because of a new model.
    """
    frontal = load_features(replace(cfg, view="frontal"), "train")
    lateral = load_features(replace(cfg, view="lateral"), "train")
    f, l, t = frontal.images, lateral.images, frontal.texts
    cosine = np.clip(np.einsum("nd,nd->n", f, l), -1, 1)
    rows = pd.DataFrame({"uid": frontal.rows.uid, "frontal_lateral_cosine": cosine,
                        "mean_vector_norm_before_normalization": np.linalg.norm((f + l) / 2, axis=1),
                        "frontal_paired_report_cosine": np.einsum("nd,nd->n", f, t),
                        "lateral_paired_report_cosine": np.einsum("nd,nd->n", l, t)})
    f, l, t = f[:128].astype(float), l[:128].astype(float), t[:128].astype(float)
    checks = []
    for alpha in alphas:
        mixed = alpha * f + (1 - alpha) * l
        norms = np.linalg.norm(mixed, axis=1, keepdims=True)
        embedding_scores = normalize_rows(mixed) @ t.T
        score_fusion = alpha * (f @ t.T) + (1 - alpha) * (l @ t.T)
        error = float(np.max(np.abs(embedding_scores * norms - score_fusion)))
        if error > 1e-10:
            raise AssertionError("Fixed-weight fusion equivalence failed")
        checks.append({"alpha": alpha, "max_scaled_score_error": error,
                       "interpretation": "same ranking in exact arithmetic; not an independent ablation"})
    return rows, pd.DataFrame(checks)


def select_fusion(cfg, plan):
    """Select one frozen fusion weight on validation, then reuse it for both losses.

    Args:
    - cfg: Common configuration and selection metric.
    - plan: Predeclared alpha candidates, including endpoint/mean controls.

    Returns:
    - (selected_alpha, validation_bundle). Records every candidate and choice.
    """
    _check_plan(cfg, plan)
    candidates = {f"Fusion_{i:02d}": method(replace(cfg, view="dual", fusion_alpha=alpha,
                   run_name=f"{cfg.run_name}/frozen_fusion/{i:02d}"))
                  for i, alpha in enumerate(plan["fusion_alphas"])}
    bundle = evaluate_methods(cfg, candidates)
    table = bundle["table"].loc[lambda frame: frame.method.ne("Random")].copy()
    table["candidate"] = np.arange(len(table))
    best = table.sort_values([cfg.selection_metric, "candidate"], ascending=[False, True], kind="stable").iloc[0]
    table.to_csv(cfg.run_dir / "fusion_validation.csv", index=False)
    record = {"study_plan_sha256": file_hash(cfg.run_dir / "study_plan.json"),
              "selection_metric": cfg.selection_metric, "candidate": int(best.candidate),
              "alpha": float(best.fusion_alpha), "validation_score": float(best[cfg.selection_metric])}
    _save_fixed(record, cfg.run_dir / "fusion_selection.json")
    return record["alpha"], bundle


def build_training_runs(cfg, plan, alpha):
    """Build full-data paired controls and a small factorial semantic experiment.

    Args:
    - cfg: Identical optimizer, checkpoint metric and update cap for every run.
    - plan: Predeclared semantic lambda/tau candidate arrays.
    - alpha: Previously selected frozen fusion weight, shared by W variants.

    Returns:
    - Ordered run mapping: B frontal, D mean, W weighted; all train samples.
      Each starts independently at identity, with the same seeded batches.
    """
    _check_plan(cfg, plan)
    saved = json.loads((cfg.run_dir / "fusion_selection.json").read_text(encoding="utf-8"))
    if saved["alpha"] != alpha or saved["study_plan_sha256"] != file_hash(cfg.run_dir / "study_plan.json"):
        raise ValueError("Fusion selection does not match this study")
    runs = {}
    for family, view, weight in (("B", "frontal", 0.5), ("D", "dual", 0.5), ("W", "dual", alpha)):
        base = replace(cfg, view=view, fusion_alpha=weight, train_samples=None, sample_budgets=())
        label = f"{family}_paired"
        runs[label] = replace(base, semantic_weight=0.0, run_name=f"{cfg.run_name}/{label}")
        for i, lam in enumerate(plan["semantic_weights"]):
            for j, tau in enumerate(plan["semantic_temperatures"]):
                label = f"{family}_semantic_{i:02d}_{j:02d}"
                runs[label] = replace(base, semantic_weight=lam, semantic_temperature=tau,
                                      run_name=f"{cfg.run_name}/{label}")
    return runs


def training_progress(cfg, runs):
    """Persist completed-run provenance and scores after each training call.

    Args:
    - cfg: Study output configuration.
    - runs: Full planned mapping; missing runs remain explicitly pending.

    Returns:
    - DataFrame of completed summaries. No training or checkpoint selection.
    """
    records = []
    for name, run in runs.items():
        path = run.run_dir / "training_summary.json"
        if not path.is_file():
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        records.append({"method": name, "family": name[0], "semantic_weight": run.semantic_weight,
            "semantic_temperature": run.semantic_temperature, "fusion_alpha": run.fusion_alpha,
            "train_samples": summary["training_spec"]["actual_train_samples"],
            "best_step": summary["best_step"], "updates": summary["updates"],
            "selection_metric": summary["selection_metric"],
            "validation_score": summary["best_selection_score"],
            "val_R@5_at_selected_step": summary["best_val_R@5"],
            "checkpoint": str(run.run_dir / "best.pt")})
    table = pd.DataFrame(records)
    table.to_csv(cfg.run_dir / "study_search_progress.csv", index=False)
    best = {}
    if not table.empty:
        for family in ("B", "D", "W"):
            candidates = table.loc[table.family.eq(family)]
            if candidates.empty:
                continue
            row = candidates.sort_values("validation_score", ascending=False, kind="stable").iloc[0]
            best[family] = {"method": row.method, "validation_score": float(row.validation_score),
                            "checkpoint": row.checkpoint,
                            "semantic_weight": float(row.semantic_weight),
                            "semantic_temperature": float(row.semantic_temperature)}
    save_json({"status": "provisional per-family winners; final selection uses common semantic parameters",
               "completed_runs": len(table), "planned_runs": len(runs), "best_so_far": best},
              cfg.run_dir / "best_so_far.json")
    return table


def select_semantic_runs(cfg, plan, runs):
    """Select ONE shared lambda/tau across views, preserving paired controls.

    Args:
    - cfg: Base study configuration.
    - plan: Frozen candidate arrays.
    - runs: Every planned full-data run, all required to be complete.

    Returns:
    - Method mapping for three paired controls and three semantic models.
      Every candidate is reported even if worse; the paired control remains
      available when no semantic candidate improves its validation score.
    """
    _check_plan(cfg, plan)
    alpha = json.loads((cfg.run_dir / "fusion_selection.json").read_text(encoding="utf-8"))["alpha"]
    if runs != build_training_runs(cfg, plan, alpha):
        raise ValueError("Training mapping differs from the complete study plan")
    for run in runs.values():
        load_training_history(run)
    table = training_progress(cfg, runs)
    records = []
    for i, lam in enumerate(plan["semantic_weights"]):
        for j, tau in enumerate(plan["semantic_temperatures"]):
            labels = [f"{family}_semantic_{i:02d}_{j:02d}" for family in ("B", "D", "W")]
            scores = table.set_index("method").loc[labels, "validation_score"]
            records.append({"i": i, "j": j, "lambda": lam, "tau": tau,
                            "mean_validation_score": float(scores.mean())})
    candidates = pd.DataFrame(records)
    best = candidates.sort_values("mean_validation_score", ascending=False, kind="stable").iloc[0]
    selected = {}
    for family in ("B", "D", "W"):
        selected[f"{family}_paired"] = method(runs[f"{family}_paired"], True)
        selected[f"{family}_semantic"] = method(runs[f"{family}_semantic_{int(best.i):02d}_{int(best.j):02d}"], True)
    paired_mean = float(table.loc[table.semantic_weight.eq(0), "validation_score"].mean())
    record = {"study_plan_sha256": file_hash(cfg.run_dir / "study_plan.json"),
              "fusion_selection_sha256": file_hash(cfg.run_dir / "fusion_selection.json"),
              "selection_metric": cfg.selection_metric,
              "shared_semantic_parameters": {"lambda": float(best["lambda"]), "tau": float(best.tau)},
              "semantic_mean_validation_score": float(best.mean_validation_score),
              "paired_mean_validation_score": paired_mean,
              "semantic_improved_selection_metric": bool(best.mean_validation_score > paired_mean),
              "completed_runs": len(runs), "selected": {
                  label: {"run_name": entry["cfg"].run_name,
                          "checkpoint": str(entry["cfg"].run_dir / "best.pt"),
                          "checkpoint_sha256": file_hash(entry["cfg"].run_dir / "best.pt")}
                  for label, entry in selected.items()}}
    candidates.to_csv(cfg.run_dir / "semantic_candidates.csv", index=False)
    _save_fixed(record, cfg.run_dir / "best_parameters.json")
    return selected


def freeze_study(cfg, methods, *, require_existing=False):
    """Freeze exact methods, data, teacher, selections and weights before test.

    Args:
    - cfg: New study directory; all validation decisions must be complete.
    - methods: Full comparison mapping, including historical methods if used.
    - require_existing: Evaluation requires a prior explicit freeze call.

    Returns:
    - Immutable protocol. Missing/incomplete/mismatched experiments raise.
    """
    plan = json.loads((cfg.run_dir / "study_plan.json").read_text(encoding="utf-8"))
    _check_plan(cfg, plan)
    alpha = json.loads((cfg.run_dir / "fusion_selection.json").read_text(encoding="utf-8"))["alpha"]
    expected = select_semantic_runs(cfg, plan, build_training_runs(cfg, plan, alpha))
    expected.update(frozen_methods(cfg))
    expected["C_weighted"] = method(replace(cfg, view="dual", fusion_alpha=alpha,
                                            run_name=f"{cfg.run_name}/C_weighted"))
    if any(name not in methods or methods[name] != entry for name, entry in expected.items()):
        raise ValueError("Freeze every frozen, paired and semantic method in the study")
    entries = {}
    common = None
    for name, entry in methods.items():
        run = entry["cfg"]
        features = load_features(run, "val")
        shared = features.metadata["shared_signature"]
        if common is not None and common != shared:
            raise ValueError("Final methods do not share a student/data protocol")
        common = shared
        info = {"config": asdict(run), "adapted": entry["adapted"],
                "feature_signature": features.signature}
        if entry["adapted"]:
            load_training_history(run)
            info["checkpoint_sha256"] = file_hash(run.run_dir / "best.pt")
        entries[name] = info
    record = {"manifest_sha256": file_hash(cfg.manifest_path),
              "study_plan_sha256": file_hash(cfg.run_dir / "study_plan.json"),
              "selection_sha256": file_hash(cfg.run_dir / "best_parameters.json"),
              "student_protocol_sha256": file_hash(cfg.feature_dir / "protocol.json"),
              "teacher_protocol_sha256": file_hash(cfg.semantic_dir / "protocol.json"),
              "methods": entries, "selection": "validation only; no test-based tuning"}
    path = cfg.run_dir / "final_protocol.json"
    if require_existing and not path.is_file():
        raise FileNotFoundError("Run the explicit final-protocol cell before test")
    return _save_fixed(record, path)
