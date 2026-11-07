"""Reproducible random hyperparameter search for the existing B/D adapters."""

from dataclasses import replace
import json
import re

import numpy as np
import pandas as pd

from .features import load_features
from .protocol import training_spec
from .solver import load_training_history, train
from .utils import file_hash, save_json


SEARCH_KEYS = ("learning_rate", "weight_decay", "temperature", "train_batch_size")


def sample_search_trials(cfg):
    """Build shared B/D trials from joint draws or explicit candidate arrays.

    Args:
    - cfg: Search mode plus ranges/seed for joint draws, or search_values
      containing parameter arrays generated in the Notebook for cartesian mode.

    Returns:
    - List of trial dictionaries, starting with the original configuration.
      Cartesian mode tries every combination of the supplied values. Joint
      mode preserves the original v1 seeded sampling for saved-run compatibility.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", cfg.search_name):
        raise ValueError("Use a simple search_name such as random_search_v1")
    trials = [{"trial": 0, "origin": "original", **{key: getattr(cfg, key) for key in SEARCH_KEYS}}]
    if cfg.search_mode == "cartesian":
        if cfg.search_values is None or set(cfg.search_values) != set(SEARCH_KEYS):
            raise ValueError("Generate learning-rate, decay, temperature and batch arrays in cell 21a")
        values = {}
        for key in SEARCH_KEYS:
            candidates = list(cfg.search_values[key])
            if not candidates or not np.isfinite(candidates).all():
                raise ValueError(f"Empty or nonfinite candidate array: {key}")
            if key == "train_batch_size":
                if any(not isinstance(n, (int, np.integer)) or n < 2 for n in candidates):
                    raise ValueError("Batch candidates must be integers of at least two")
                values[key] = [int(n) for n in candidates]
            else:
                if any(n < 0 if key == "weight_decay" else n <= 0 for n in candidates):
                    raise ValueError(f"Invalid candidate values: {key}")
                values[key] = [float(n) for n in candidates]
            if len(set(values[key])) != len(values[key]):
                raise ValueError(f"Remove duplicate candidates from {key}")
        for lr in values["learning_rate"]:
            for reg in values["weight_decay"]:
                for temperature in values["temperature"]:
                    for batch_size in values["train_batch_size"]:
                        trials.append({"trial": len(trials), "origin": "random_grid",
                                       "learning_rate": lr, "weight_decay": reg,
                                       "temperature": temperature, "train_batch_size": batch_size})
        return trials
    if cfg.search_mode != "joint":
        raise ValueError("search_mode must be joint or cartesian")
    if not isinstance(cfg.search_trials, int) or cfg.search_trials < 2:
        raise ValueError("search_trials must include a reference and at least one random trial")
    for limits in (cfg.search_learning_rate, cfg.search_weight_decay, cfg.search_temperature):
        if len(limits) != 2 or not np.isfinite(limits).all() or not 0 < limits[0] <= limits[1]:
            raise ValueError("Search ranges must contain two finite positive increasing bounds")
    if not cfg.search_batch_sizes or any(not isinstance(n, int) or n < 2 for n in cfg.search_batch_sizes):
        raise ValueError("Search batch choices must be integers of at least two")
    rng = np.random.default_rng(cfg.search_seed)
    for index in range(1, cfg.search_trials):
        trials.append({
            "trial": index,
            "origin": "random",
            "learning_rate": float(np.exp(rng.uniform(*np.log(cfg.search_learning_rate)))),
            "weight_decay": float(np.exp(rng.uniform(*np.log(cfg.search_weight_decay)))),
            "temperature": float(rng.uniform(*cfg.search_temperature)),
            "train_batch_size": int(rng.choice(cfg.search_batch_sizes)),
        })
    return trials


def prepare_search(cfg, *, create=True):
    """Pin random draws, fixed training settings and train feature identity.

    Args:
    - cfg: Base A/B/C/D configuration; search always uses all training studies.
    - create: Allow writing a new search plan. False requires an existing plan.

    Returns:
    - Dictionary containing the saved plan, a parameter table and named configs.
      Trial 0 points to the original B_all/D_all runs; random trials have their
      own directories and all start from identity. No training is performed.
    """
    trials = sample_search_trials(cfg)
    features = load_features(replace(cfg, view="frontal"), "train")
    runs = {}
    for trial in trials:
        params = {key: trial[key] for key in SEARCH_KEYS}
        for family, view in (("B", "frontal"), ("D", "dual")):
            label = f"{family}_trial_{trial['trial']:03d}"
            run_name = (f"{cfg.run_name}/{family}_all" if trial["trial"] == 0 else
                        f"{cfg.run_name}/{cfg.search_name}/{family}/trial_{trial['trial']:03d}")
            runs[label] = replace(cfg, view=view, train_samples=None, run_name=run_name, **params)
    record = {
        "format": "adapter_random_search_v1",
        "search_name": cfg.search_name,
        "search_seed": cfg.search_seed,
        "ranges": {"learning_rate": list(cfg.search_learning_rate),
                   "weight_decay": list(cfg.search_weight_decay),
                   "temperature": list(cfg.search_temperature),
                   "train_batch_size": list(cfg.search_batch_sizes)},
        "base_training_spec": training_spec(replace(cfg, view="frontal", train_samples=None), features.signature),
        "selection": "maximum validation R@5; ties choose the lowest trial index",
        "trials": trials,
        "run_names": {name: run.run_name for name, run in runs.items()},
    }
    if cfg.search_mode == "cartesian":
        record.update(format="adapter_random_grid_v2", search_mode="cartesian",
                      candidate_values={key: [int(x) if key == "train_batch_size" else float(x)
                                              for x in cfg.search_values[key]]
                                        for key in SEARCH_KEYS})
    plan_path = cfg.search_dir / "search_plan.json"
    if plan_path.is_file():
        if json.loads(plan_path.read_text(encoding="utf-8")) != record:
            raise ValueError("Search settings changed. Use a new search_name to preserve earlier trials.")
    elif not create:
        raise FileNotFoundError("Prepare and complete the random search first")
    elif (cfg.run_dir / "final_protocol.json").exists():
        raise ValueError("Final protocol is already frozen; do not start a new validation search")
    else:
        save_json(record, plan_path)
    return {"plan": record, "table": pd.DataFrame(trials), "runs": runs}


def _trial_record(label, run, trial):
    """Read one completed run; callers validate it before trusting the record."""
    summary = json.loads((run.run_dir / "training_summary.json").read_text(encoding="utf-8"))
    score = summary["best_val_R@5"]
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Invalid saved validation score: {label}")
    return {"method": label, "family": label[0], **trial,
            "train_samples": summary["training_spec"]["actual_train_samples"],
            "val_R@5": score, "best_step": summary["best_step"],
            "updates": summary["updates"], "elapsed_seconds": summary["elapsed_seconds"],
            "selected_identity": summary["best_step"] == 0,
            "run_name": run.run_name, "checkpoint": str(run.run_dir / "best.pt")}


def _best_record(cfg, prepared, results):
    """Select B/D separately only after every predeclared trial is complete."""
    if set(results.method) != set(prepared["runs"]) or len(results) != len(prepared["runs"]):
        raise ValueError("Complete all planned B/D trials before selecting parameters")
    winners = {}
    for family in ("B", "D"):
        candidates = results.loc[results.family.eq(family)].sort_values(
            ["val_R@5", "trial"], ascending=[False, True], kind="stable")
        best = candidates.iloc[0]
        run = prepared["runs"][best.method]
        winners[f"{family}_tuned"] = {
            "source_method": best.method,
            "trial": int(best.trial),
            "hyperparameters": {key: getattr(run, key) for key in SEARCH_KEYS},
            "val_R@5": float(best["val_R@5"]),
            "best_step": int(best.best_step),
            "train_samples": int(best.train_samples),
            "run_name": run.run_name,
            "checkpoint": str(run.run_dir / "best.pt"),
            "checkpoint_sha256": file_hash(run.run_dir / "best.pt"),
        }
    return {"plan_sha256": file_hash(cfg.search_dir / "search_plan.json"),
            "selection_metric": "validation R@5",
            "tie_break": "lowest trial index, with original settings at trial 0",
            "completed_runs": len(results), "winners": winners}


def begin_search(cfg):
    """Create an in-memory search state for the explicit Notebook training loop.

    Args:
    - cfg: Base configuration and already-generated candidate arrays or joint settings.

    Returns:
    - State containing the pinned plan, run configs and empty progress records.
      Training begins only when run_search_trial is called.
    """
    prepared = prepare_search(cfg)
    frozen = (cfg.run_dir / "final_protocol.json").is_file()
    if frozen and (not (cfg.search_dir / "best_parameters.json").is_file() or
                   any(not (run.run_dir / "training_summary.json").is_file()
                       for run in prepared["runs"].values())):
        raise ValueError("Final protocol is frozen; no additional tuning is allowed")
    return {**prepared, "records": [], "completed_trials": set(), "frozen": frozen,
            "best_so_far": {}}


def run_search_trial(cfg, state, trial_index):
    """Train/reuse B and D for one candidate selected by a Notebook loop.

    Args:
    - cfg: The base configuration used by begin_search.
    - state: Mutable progress state returned by begin_search.
    - trial_index: Index in the pinned plan; 0 is the original reference.

    Returns:
    - Two result dictionaries (B and D), including validation R@5, parameters
      and saved best-checkpoint paths. Each completed family updates progress
      CSV and best_so_far.json; final winner selection is a separate step.
    """
    if not 0 <= trial_index < len(state["plan"]["trials"]):
        raise ValueError("Trial index is outside the saved plan")
    if trial_index in state["completed_trials"]:
        raise ValueError("This trial was already recorded in the current loop")
    trial = state["plan"]["trials"][trial_index]
    completed = []
    for family in ("B", "D"):
        label = f"{family}_trial_{trial_index:03d}"
        run = state["runs"][label]
        params = {key: trial[key] for key in SEARCH_KEYS}
        print(f"[{len(state['records']) + 1}/{len(state['runs'])}] {label}: {params}", flush=True)
        if state["frozen"]:
            load_training_history(run)
        else:
            train(run)
        result = _trial_record(label, run, trial)
        state["records"].append(result)
        completed.append(result)
        best = state["best_so_far"].get(family)
        if best is None or (-result["val_R@5"], result["trial"]) < (-best["val_R@5"], best["trial"]):
            state["best_so_far"][family] = result
        pd.DataFrame(state["records"]).to_csv(cfg.search_dir / "search_results.csv", index=False)
        save_json({"status": "provisional", "completed_runs": len(state["records"]),
                   "planned_runs": len(state["runs"]), "winners": state["best_so_far"]},
                  cfg.search_dir / "best_so_far.json")
        print(f"Selected checkpoint: step={result['best_step']}, "
              f"validation R@5={result['val_R@5']:.4f}", flush=True)
    state["completed_trials"].add(trial_index)
    return completed


def finish_search(cfg, state):
    """Save final winners after the full Notebook loop completes.

    Args:
    - cfg: Base configuration used by begin_search.
    - state: Progress state containing every planned B/D trial exactly once.

    Returns:
    - Completed trial DataFrame. best_parameters.json records the selected
      parameter combinations and paths/hashes of their existing best.pt files.
      Ties choose the lowest trial index, with the original setting at 0.
    """
    prepared = prepare_search(cfg, create=False)
    if state["plan"] != prepared["plan"]:
        raise ValueError("Search configuration changed during the loop")
    results = pd.DataFrame(state["records"])
    if results.empty:
        raise ValueError("Run all planned trials before finishing the search")
    record = _best_record(cfg, prepared, results)
    target = cfg.search_dir / "best_parameters.json"
    if target.is_file():
        if json.loads(target.read_text(encoding="utf-8")) != record:
            raise ValueError("Saved winners differ; preserve this search and use a new search_name")
    else:
        save_json(record, target)
    save_json({"status": "complete", "completed_runs": len(results),
               "planned_runs": len(prepared["runs"]), "winners": state["best_so_far"]},
              cfg.search_dir / "best_so_far.json")
    return results


def run_random_search(cfg):
    """Run all planned trials automatically; the Notebook can use explicit loops.

    Args:
    - cfg: Base configuration for joint random draws or a cartesian search.

    Returns:
    - Completed search table, with identical persistence and selection rules
      to begin_search, run_search_trial and finish_search used separately.
    """
    state = begin_search(cfg)
    for trial in state["plan"]["trials"]:
        run_search_trial(cfg, state, trial["trial"])
    return finish_search(cfg, state)


def load_search_winners(cfg):
    """Restore selected configs after validating all trials and checkpoint hashes.

    Args:
    - cfg: The unchanged base configuration used for the completed search.

    Returns:
    - Mapping with B_tuned and D_tuned configs. Original B_all/D_all weights can
      win if none of the sampled settings has a higher validation R@5.
    """
    prepared = prepare_search(cfg, create=False)
    saved = json.loads((cfg.search_dir / "best_parameters.json").read_text(encoding="utf-8"))
    records = []
    for label, run in prepared["runs"].items():
        load_training_history(run)
        trial = prepared["plan"]["trials"][int(label.rsplit("_", 1)[1])]
        records.append(_trial_record(label, run, trial))
    expected = _best_record(cfg, prepared, pd.DataFrame(records))
    if saved != expected:
        raise ValueError("Search winners, plan or checkpoints changed; do not use stale selection")
    return {name: prepared["runs"][record["source_method"]]
            for name, record in saved["winners"].items()}
