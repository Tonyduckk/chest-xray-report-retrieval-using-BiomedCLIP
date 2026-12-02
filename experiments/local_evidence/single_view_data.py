"""Audit and freeze the available views for extra IU training studies."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

from prepare import (CFG, FEATURE_DIR, REGION_BOUNDS, REVISION, RUN, encode_texts,
                     file_hash, load_encoder, pad_sentences, report_sentences, write_json)
from retrieval.data_utils import clean_text


OUT = RUN / "single_view"
REPORTS = CFG.data_dir / "indiana_reports.csv"
PROJECTIONS = CFG.data_dir / "indiana_projections.csv"
VIEWS = ("frontal", "lateral")


def pixel_hash(path):
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def identity():
    return dict(
        split="train_single_view",
        revision=REVISION,
        source_manifest_sha256=file_hash(CFG.manifest_path),
        source_reports_sha256=file_hash(REPORTS),
        source_projections_sha256=file_hash(PROJECTIONS),
        extractor_sha256=file_hash(Path(__file__)),
        regional_extractor_sha256=file_hash(Path(__file__).with_name("prepare.py")),
    )


def audit():
    paired = pd.read_csv(CFG.manifest_path, dtype=str, keep_default_na=False)
    held = paired.loc[paired.split.isin(["val", "test"])]
    train = paired.loc[paired.split.eq("train")]
    raw = pd.read_csv(REPORTS, dtype=str, keep_default_na=False).drop_duplicates()
    raw["uid"] = raw.uid.str.strip()
    if raw.uid.duplicated().any():
        raise ValueError("Conflicting reports in source data")
    for name in ("findings", "impression"):
        raw[name] = raw[name].map(clean_text)
    raw["report"] = [" ".join(f"{key}: {value}" for key, value in
                             (("Impression", imp), ("Findings", find)) if value)
                     for imp, find in zip(raw.impression, raw.findings, strict=True)]
    raw["report_group"] = raw.report.map(lambda s: hashlib.sha256(s.lower().encode()).hexdigest())
    outside = raw.loc[raw.report.ne("") & ~raw.uid.isin(paired.uid)].copy()
    projections = pd.read_csv(PROJECTIONS, dtype=str, keep_default_na=False)
    projections["uid"] = projections.uid.str.strip()
    projections["projection"] = projections.projection.str.strip().str.lower()
    extra = projections.loc[projections.uid.isin(outside.uid)].copy()
    outside_views = extra.groupby("uid").projection.agg(lambda values: frozenset(values))
    usable = {uid for uid, views in outside_views.items() if len(views) == 1 and views.issubset(VIEWS)}
    extra = extra.loc[extra.uid.isin(usable)].copy()
    held_images = projections.loc[projections.uid.isin(held.uid), "filename"]
    image_names = list(dict.fromkeys([*held_images.tolist(), *extra.filename.tolist()]))
    with ThreadPoolExecutor(max_workers=8) as pool:
        # Include unused secondary images from held-out studies, in both views.
        hashes = dict(zip(image_names, pool.map(pixel_hash, (CFG.image_dir / f for f in image_names)),
                          strict=True))
    held_hashes = {hashes[name] for name in held_images}
    extra["image_hash"] = extra.filename.map(hashes)
    pixel_overlap = set(extra.loc[extra.image_hash.isin(held_hashes), "uid"])
    text_overlap = set(outside.loc[outside.report_group.isin(held.report_group), "uid"]) & usable
    keep = usable - pixel_overlap - text_overlap
    candidates = extra.loc[extra.uid.isin(keep)]
    chosen = candidates.sort_values(["uid", "filename"]).drop_duplicates("uid")
    added = outside.loc[outside.uid.isin(keep), ["uid", "findings", "impression", "report", "report_group"]]
    rows = added.merge(chosen[["uid", "filename", "projection", "image_hash"]], on="uid", validate="one_to_one")
    rows["image_path"] = rows.filename.map(lambda name: str((CFG.image_dir / name).resolve()))
    rows["split"] = "train"
    rows = rows.sort_values("uid").reset_index(drop=True)
    stats = dict(
        single_view_studies=len(usable),
        single_view_source_images=len(extra),
        held_projection_rows=len(held_images),
        held_image_list_sha256=hashlib.sha256(
            "\n".join(f"{name} {hashes[name]}" for name in sorted(held_images.unique())).encode()
        ).hexdigest(),
        excluded_held_report=len(text_overlap),
        excluded_held_pixels=len(pixel_overlap),
        excluded_held_either=len(pixel_overlap | text_overlap),
        retained=len(rows),
        retained_source_images=len(candidates),
        retained_views=rows.projection.value_counts().sort_index().to_dict(),
        unique_reports=int(rows.report_group.nunique()),
        shares_train_report=int(rows.report_group.isin(train.report_group).sum()),
        shares_train_image=int(rows.image_hash.isin(set(train.frontal_hash) | set(train.lateral_hash)).sum()),
        patient_grouping="Study UID proxy; patient identity not independently verified",
    )
    if not len(rows) or len(rows) != len(keep):
        raise ValueError("Single-view audit yielded an invalid cohort")
    return rows, stats


def encode_image_batch(images, model):
    visual = model.visual
    trunk = visual.trunk
    if (trunk.global_pool != "token" or not isinstance(trunk.head, torch.nn.Identity)
            or not isinstance(trunk.fc_norm, torch.nn.Identity)):
        raise ValueError("Expected the pinned visual CLS and patch projection")
    final = trunk.forward_features(images)
    if final.ndim != 3 or final.shape[1:] != (197, 768):
        raise ValueError(f"Unexpected BiomedCLIP token shape: {final.shape}")
    patch = final[:, 1:].reshape(len(images), 14, 14, 768)
    pooled = torch.stack([patch[:, r0:r1, c0:c1].mean((1, 2))
                          for r0, r1, c0, c1 in REGION_BOUNDS], dim=1)
    cls = F.normalize(visual.head(final[:, 0]).float(), dim=-1)
    regions = F.normalize(visual.head(pooled).float(), dim=-1)
    return cls, regions


def make_image_inputs(paths, preprocess, pool):
    def load(path):
        with Image.open(path) as image:
            return preprocess(image.convert("RGB"))
    return torch.stack(list(pool.map(load, paths))).cuda()


def baseline_check(model, preprocess, tokenizer, pool):
    """Verify new full-image extraction against a few existing TRAIN images."""
    paired = pd.read_csv(CFG.manifest_path, dtype=str, keep_default_na=False)
    train = paired.loc[paired.split.eq("train")].reset_index(drop=True)
    with np.load(FEATURE_DIR / "train.npz", allow_pickle=False) as original:
        if original["uids"].tolist() != train.uid.tolist():
            raise ValueError("Paired TRAIN features have incompatible UID order")
        sample = np.linspace(0, len(train) - 1, 4, dtype=int)
        subset = train.iloc[sample]
        paths = subset[["frontal_path", "lateral_path"]].to_numpy().reshape(-1).tolist()
        cls, regions = encode_image_batch(make_image_inputs(paths, preprocess, pool), model)
        expected_cls = torch.as_tensor(original["global_images"][sample], device=cls.device).view(-1, 512)
        expected_regions = torch.as_tensor(original["regions"][sample], device=cls.device).view(-1, 16, 512)
        global_cos = float(F.cosine_similarity(cls, expected_cls, dim=-1).min())
        patch_cos = float(F.cosine_similarity(regions, expected_regions.float(), dim=-1).min())
        texts = encode_texts(subset.report.tolist(), model, tokenizer)
        text_cos = float((texts * original["global_texts"][sample]).sum(axis=-1).min())
    if min(global_cos, patch_cos, text_cos) < 0.9999:
        raise ValueError(f"New extractor failed pinned TRAIN regression: {global_cos}, {patch_cos}, {text_cos}")
    return dict(global_cosine_min=global_cos, region_cosine_min=patch_cos, report_cosine_min=text_cos)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    ids = identity()
    manifest = OUT / "manifest.csv"
    features = OUT / "train.npz"
    marker = OUT / "complete.json"
    if marker.exists() and manifest.exists() and features.exists():
        old = json.loads(marker.read_text(encoding="utf-8"))
        if (all(old.get(key) == value for key, value in ids.items())
                and old.get("manifest_sha256") == file_hash(manifest)
                and old.get("feature_sha256") == file_hash(features)):
            # Pixel hashes bind the previously audited inputs to the current files.
            rows = pd.read_csv(manifest, dtype=str, keep_default_na=False)
            with ThreadPoolExecutor(max_workers=8) as pool:
                if list(pool.map(pixel_hash, rows.image_path)) == rows.image_hash.tolist():
                    print(f"Verified single-view cache for {len(rows)} studies", flush=True)
                    return

    rows, report = audit()
    print(f"Audited {report['retained']} single-view training studies, "
          f"view counts {report['retained_views']}", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Extraction requires CUDA")
    view_index = rows.projection.map(dict(zip(VIEWS, range(len(VIEWS)), strict=True))).to_numpy()
    mask = np.arange(2)[None, :] == view_index[:, None]
    globals_ = np.zeros((len(rows), 2, 512), dtype=np.float32)
    local = np.zeros((len(rows), 2, len(REGION_BOUNDS), 512), dtype=np.float16)
    model, preprocess, tokenizer, revision, _ = load_encoder(CFG, revision=REVISION, target_device="cuda")
    if revision != REVISION:
        raise ValueError("Unexpected BiomedCLIP revision")
    with ThreadPoolExecutor(max_workers=5) as pool:
        consistency = baseline_check(model, preprocess, tokenizer, pool)
        for start in range(0, len(rows), 16):
            indices = np.arange(start, min(start + 16, len(rows)))
            cls, regions = encode_image_batch(make_image_inputs(rows.image_path.iloc[indices], preprocess, pool),
                                               model)
            views = view_index[indices]
            globals_[indices, views] = cls.cpu().numpy()
            local[indices, views] = regions.half().cpu().numpy()
    text = encode_texts(rows.report.tolist(), model, tokenizer)
    sentences, sections, sentence_text = pad_sentences(report_sentences(rows), model, tokenizer)
    if not (np.isfinite(globals_).all() and np.isfinite(local).all() and np.isfinite(text).all()
            and (np.linalg.norm(globals_[mask], axis=-1) > 0.999).all()
            and (np.linalg.norm(local[mask], axis=-1) > 0.999).all()):
        raise ValueError("Invalid image or report vectors")
    temp_manifest = manifest.with_suffix(".tmp")
    rows.to_csv(temp_manifest, index=False, lineterminator="\n", encoding="utf-8")
    with features.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, uids=rows.uid.to_numpy(dtype=str), view_mask=mask,
                 global_images=globals_, regions=local, global_texts=text, sentences=sentences,
                 sentence_mask=sections > 0, sentence_section=sections, sentence_text=sentence_text,
                 region_bounds=np.array(REGION_BOUNDS, dtype=np.int8))
    temp_manifest.replace(manifest)
    features.with_suffix(".tmp").replace(features)
    write_json(marker, dict(ids, **report, **consistency, manifest_sha256=file_hash(manifest),
                            feature_sha256=file_hash(features), maximum_sentences=sentences.shape[1],
                            sentences=int((sections > 0).sum())))
    print(f"Saved {features}", flush=True)


if __name__ == "__main__":
    main()
