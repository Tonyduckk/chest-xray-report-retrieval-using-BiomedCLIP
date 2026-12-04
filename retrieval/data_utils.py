"""Build one shared frontal/lateral cohort and a reproducible grouped split."""

import hashlib
from pathlib import Path
import re
import warnings

import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

from .utils import file_hash, save_json


def clean_text(value):
    """Normalize whitespace without removing negation, laterality or numbers."""
    return re.sub(r"\s+", " ", str(value)).strip()


def prepare_data(cfg):
    """Prepare the common cohort used by all four methods.

    Args:
    - cfg: Dataset paths, grouping evidence, split fractions and random seed.

    Returns:
    - One row per study with frontal_path, lateral_path, report and split.

    Notes:
    - Chooses the first readable file by filename for each view.
    - Patients and identical pixels in EITHER view cannot cross splits.
    - Refuses to replace a different saved manifest; use a new output_dir.
    """
    if cfg.patient_map_csv is None:
        if not cfg.allow_study_proxy or not cfg.study_proxy_reason.strip():
            raise ValueError("Provide a verified patient map, or document why study UIDs "
                             "are used as a proxy by setting allow_study_proxy and study_proxy_reason.")
    reports_path = cfg.data_dir / "indiana_reports.csv"
    projections_path = cfg.data_dir / "indiana_projections.csv"
    reports = pd.read_csv(reports_path, dtype=str, keep_default_na=False)
    projections = pd.read_csv(projections_path, dtype=str, keep_default_na=False)
    for frame, required in ((reports, {"uid", "findings", "impression"}),
                            (projections, {"uid", "filename", "projection"})):
        if not required.issubset(frame.columns):
            raise ValueError(f"Missing columns: {required - set(frame.columns)}")
        frame["uid"] = frame.uid.str.strip()
        if frame.uid.eq("").any():
            raise ValueError("Empty study UID")
    reports = reports.drop_duplicates()
    if reports.uid.duplicated().any():
        raise ValueError("Conflicting reports for the same UID")
    for column in ("findings", "impression"):
        reports[column] = reports[column].map(clean_text)
    reports["report"] = reports.apply(lambda row: " ".join(
        f"{name}: {row[key]}" for key, name in
        (("impression", "Impression"), ("findings", "Findings")) if row[key]), axis=1)
    audit = {"raw_reports": len(reports), "empty_reports": int(reports.report.eq("").sum())}
    projections["projection"] = projections.projection.str.strip().str.lower()
    audit["unknown_view_rows"] = int((~projections.projection.isin(["frontal", "lateral"])).sum())
    rows = reports.loc[reports.report.ne(""), ["uid", "findings", "impression", "report"]].copy()
    unreadable, missing = [], []
    chosen = {}
    for view in ("frontal", "lateral"):
        selected = []
        candidates = projections.loc[projections.projection.eq(view)].sort_values(["uid", "filename"])
        for uid, group in candidates.groupby("uid", sort=True):
            for filename in group.filename:
                image_path = (cfg.image_dir / filename).resolve()
                if not image_path.is_file():
                    missing.append(str(image_path))
                    continue
                try:
                    with Image.open(image_path) as image:
                        rgb = image.convert("RGB")
                        digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                except (OSError, ValueError):
                    unreadable.append(str(image_path))
                    continue
                selected.append({"uid": uid, f"{view}_path": str(image_path), f"{view}_hash": digest})
                break
        chosen[view] = pd.DataFrame(selected, columns=["uid", f"{view}_path", f"{view}_hash"])
        audit[f"studies_without_readable_{view}"] = int((~reports.uid.isin(chosen[view].uid)).sum())
        rows = rows.merge(chosen[view], on="uid", validate="one_to_one")
    rows = rows.sort_values("uid").reset_index(drop=True)
    if len(rows) < 20:
        raise ValueError("Fewer than 20 complete paired studies; check data and view paths")
    rows["image_path"] = rows.frontal_path  # compatibility for case tables
    normalized_reports = rows.report.str.lower().map(clean_text)
    rows["report_group"] = normalized_reports.map(lambda text: hashlib.sha256(text.encode()).hexdigest())
    if cfg.patient_map_csv is not None:
        mapping = pd.read_csv(cfg.patient_map_csv, dtype=str, keep_default_na=False)
        mapping = mapping[["uid", "patient_id"]].apply(lambda col: col.str.strip()).drop_duplicates()
        if mapping.uid.duplicated().any() or mapping.eq("").any().any():
            raise ValueError("Invalid patient mapping")
        rows = rows.merge(mapping, on="uid", how="left", validate="one_to_one")
        if rows.patient_id.isna().any():
            raise ValueError("Patient mapping does not cover the shared cohort")
        split_basis = "provided patient IDs"
    else:
        rows["patient_id"] = rows.uid
        split_basis = "study-proxy; patient identity not independently verified"
        warnings.warn(split_basis)
    parent = {uid: uid for uid in rows.uid}

    def root_of(uid):
        while parent[uid] != uid:
            parent[uid] = parent[parent[uid]]
            uid = parent[uid]
        return uid

    # A single hash lookup across BOTH views also catches cross-view duplicates.
    owner = {}
    for row in rows.itertuples():
        for key in (("patient", row.patient_id), ("image", row.frontal_hash), ("image", row.lateral_hash)):
            if key in owner:
                parent[root_of(row.uid)] = root_of(owner[key])
            else:
                owner[key] = row.uid
    rows["group_id"] = rows.uid.map(root_of)
    if not (0 < cfg.val_fraction < 1 and 0 < cfg.test_fraction < 1
            and cfg.val_fraction + cfg.test_fraction < 1):
        raise ValueError("Invalid split fractions")
    first = GroupShuffleSplit(n_splits=1, test_size=cfg.test_fraction, random_state=cfg.split_seed)
    trainval, _ = next(first.split(rows, groups=rows.group_id))
    second = GroupShuffleSplit(n_splits=1, test_size=cfg.val_fraction / (1 - cfg.test_fraction),
                               random_state=cfg.split_seed + 1)
    train, val = next(second.split(rows.iloc[trainval], groups=rows.iloc[trainval].group_id))
    rows["split"] = "test"
    rows.loc[trainval[train], "split"] = "train"
    rows.loc[trainval[val], "split"] = "val"
    for column in ("patient_id", "group_id"):
        if rows.groupby(column).split.nunique().max() != 1:
            raise ValueError(f"Leakage: {column}")
    image_groups = pd.concat([rows[["frontal_hash", "split"]].rename(columns={"frontal_hash": "hash"}),
                              rows[["lateral_hash", "split"]].rename(columns={"lateral_hash": "hash"})])
    if image_groups.groupby("hash").split.nunique().max() != 1:
        raise ValueError("Duplicate pixels cross splits")
    audit.update(retained_dual_studies=len(rows), excluded_studies=len(reports) - len(rows),
                 missing_image_paths=sorted(set(missing)), unreadable_image_paths=sorted(set(unreadable)),
                 split_basis=split_basis, study_proxy_reason=cfg.study_proxy_reason,
                 counts=rows.split.value_counts().to_dict(),
                 duplicate_report_rows=int(normalized_reports.duplicated().sum()),
                 duplicate_image_rows=int(image_groups.hash.duplicated().sum()),
                 reports_sha256=file_hash(reports_path), projections_sha256=file_hash(projections_path),
                 patient_mapping_sha256=file_hash(cfg.patient_map_csv) if cfg.patient_map_csv else None,
                 split_seed=cfg.split_seed, val_fraction=cfg.val_fraction, test_fraction=cfg.test_fraction)
    content = rows.to_csv(index=False, lineterminator="\n")
    if cfg.manifest_path.exists() and cfg.manifest_path.read_text(encoding="utf-8") != content:
        raise FileExistsError("The saved cohort differs. Choose a new output_dir to preserve prior experiments.")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.manifest_path.write_text(content, encoding="utf-8")
    save_json(audit, cfg.output_dir / "data_audit.json")
    for split in ("train", "val", "test"):
        rows.loc[rows.split.eq(split), ["uid", "patient_id", "group_id"]].to_csv(
            cfg.output_dir / f"{split}_uids.csv", index=False)
    print({key: audit[key] for key in ("retained_dual_studies", "counts", "split_basis")})
    return rows
