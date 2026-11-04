"""参考 assignment 的 data_utils.py：读取、清理并划分 IU 配对数据。"""

import hashlib
from pathlib import Path
import re
import warnings

import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

from .utils import save_json


# 仅整理空白，保留否定、左右侧、尺寸等医学语义。
def clean_text(value):
    """
    Normalize whitespace while preserving the report's wording.

    Args:
    - value: Text value to convert to a string and clean.

    Returns:
    - A stripped string with consecutive whitespace replaced by one space.
    """
    return re.sub(r"\s+", " ", str(value)).strip()


def prepare_data(cfg):
    """
    Build frontal image-report pairs and save a fixed grouped split.

    Args:
    - cfg: Config containing dataset paths, patient mapping or explicit
      study-proxy permission, split fractions, and the split seed.

    Returns:
    - A pandas DataFrame with one row per retained study and columns uid,
      image_path, report, image_hash, patient_id, group_id, and split.

    Notes:
    - Same-patient and identical-image studies stay in the same split.
    - Saves manifest.csv and data_audit.json under cfg.output_dir.
    - Study-proxy mode relies on a declared assumption about patient identity.
    """
    if cfg.patient_map_csv is None and not cfg.allow_study_proxy:
        raise ValueError("Set patient_map_csv. If IU provenance confirms one study per patient, "
                         "explicitly set allow_study_proxy=True and disclose this assumption.")
    reports = pd.read_csv(cfg.data_dir / "indiana_reports.csv", dtype=str, keep_default_na=False)
    projections = pd.read_csv(cfg.data_dir / "indiana_projections.csv", dtype=str, keep_default_na=False)
    for frame, required in ((reports, {"uid", "findings", "impression"}),
                            (projections, {"uid", "filename", "projection"})):
        if not required.issubset(frame.columns):
            raise ValueError(f"Missing columns: {required - set(frame.columns)}")
        frame["uid"] = frame.uid.str.strip()
        if frame.uid.eq("").any():
            raise ValueError("Empty study UID")
    reports = reports.drop_duplicates()
    if reports.uid.duplicated().any():
        raise ValueError("Conflicting report rows for the same UID")
    for column in ("findings", "impression"):
        reports[column] = reports[column].map(clean_text)
    reports["report"] = reports.apply(lambda row: " ".join(
        f"{name}: {row[key]}" for key, name in
        (("impression", "Impression"), ("findings", "Findings")) if row[key]), axis=1)

    # 每个 study 固定取文件名排序第一张存在的 frontal，避免一份报告重复计分。
    frontal = projections.loc[projections.projection.str.strip().str.lower().eq("frontal")].copy()
    frontal["image_path"] = frontal.filename.map(lambda name: str((cfg.image_dir / name).resolve()))
    exists = frontal.image_path.map(lambda name: Path(name).is_file())
    audit = {"raw_reports": len(reports), "missing_frontal_images": int((~exists).sum())}
    frontal = frontal.loc[exists].sort_values(["uid", "filename"]).drop_duplicates("uid")
    audit["studies_without_frontal"] = int((~reports.uid.isin(frontal.uid)).sum())
    rows = reports.merge(frontal[["uid", "image_path"]], on="uid", validate="one_to_one")
    audit["empty_reports"] = int(rows.report.eq("").sum())
    rows = rows.loc[rows.report.ne(""), ["uid", "image_path", "report"]].copy()

    # 检查可读性并识别完全相同的图像；重复影像也不得跨 split。
    hashes, unreadable = {}, []
    for row in rows.itertuples():
        try:
            with Image.open(row.image_path) as image:
                image = image.convert("RGB")
                hashes[row.uid] = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        except (OSError, ValueError):
            unreadable.append(row.uid)
    rows = rows.loc[rows.uid.isin(hashes)].sort_values("uid").reset_index(drop=True)
    rows["image_hash"] = rows.uid.map(hashes)
    if len(rows) < 20:
        raise ValueError("Too few usable studies; check data paths")

    # 真正 patient-level split 需要可靠患者映射；study proxy 必须显式开启并披露。
    if cfg.patient_map_csv is not None:
        mapping = pd.read_csv(cfg.patient_map_csv, dtype=str, keep_default_na=False)
        mapping = mapping[["uid", "patient_id"]].apply(lambda column: column.str.strip()).drop_duplicates()
        if mapping.uid.duplicated().any() or mapping.eq("").any().any():
            raise ValueError("Patient mapping has conflicting or empty IDs")
        rows = rows.merge(mapping, on="uid", how="left", validate="one_to_one")
        if rows.patient_id.isna().any():
            raise ValueError("Patient mapping does not cover all retained studies")
        split_basis = "provided patient IDs"
    elif cfg.allow_study_proxy:
        rows["patient_id"] = rows.uid
        split_basis = "study-proxy; patient identity not independently verified"
        warnings.warn(split_basis)

    # 将同一患者及相同像素的 studies 合并到同一组，再以组为单位划分。
    parent = {uid: uid for uid in rows.uid}

    def root(uid):
        while parent[uid] != uid:
            parent[uid] = parent[parent[uid]]
            uid = parent[uid]
        return uid

    for column in ("patient_id", "image_hash"):
        for _, group in rows.groupby(column):
            for uid in group.uid.iloc[1:]:
                parent[root(uid)] = root(group.uid.iloc[0])
    rows["group_id"] = rows.uid.map(root)
    if not (0 < cfg.val_fraction < 1 and 0 < cfg.test_fraction < 1
            and cfg.val_fraction + cfg.test_fraction < 1):
        raise ValueError("Invalid split fractions")
    splitter = GroupShuffleSplit(n_splits=1, test_size=cfg.test_fraction, random_state=cfg.split_seed)
    trainval, _ = next(splitter.split(rows, groups=rows.group_id))
    splitter = GroupShuffleSplit(n_splits=1, test_size=cfg.val_fraction / (1 - cfg.test_fraction),
                                 random_state=cfg.split_seed + 1)
    train, val = next(splitter.split(rows.iloc[trainval], groups=rows.iloc[trainval].group_id))
    rows["split"] = "test"
    rows.loc[trainval[train], "split"] = "train"
    rows.loc[trainval[val], "split"] = "val"
    for column in ("patient_id", "image_hash", "group_id"):
        assert rows.groupby(column).split.nunique().max() == 1, f"Leakage: {column}"
    audit.update(split_basis=split_basis, unreadable_uids=unreadable,
                 counts=rows.split.value_counts().to_dict(),
                 duplicate_report_rows=int(rows.report.str.lower().duplicated().sum()))
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(cfg.manifest_path, index=False)
    save_json(audit, cfg.output_dir / "data_audit.json")
    print(audit)
    return rows
