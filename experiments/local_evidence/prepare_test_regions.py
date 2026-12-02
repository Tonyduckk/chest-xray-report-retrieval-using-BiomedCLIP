"""Reproduce the frozen regional image features for a locked TEST evaluation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.nn import functional as F

from prepare import (
    CFG, FEATURE_DIR, MINIMUM_BASELINE_COSINE, REGION_BOUNDS, REVISION, RUN,
    file_hash, load_encoder, write_json,
)


OUT = RUN / "feature_inputs_test"
REGIONS_PATH = OUT / "regions.npz"
MARKER_PATH = OUT / "regions.json"
VERIFY_PATH = OUT / "verification.json"
FEATURE_PROTOCOL = CFG.feature_dir / "protocol.json"
VIEW_ORDER = ("frontal", "lateral")
MANIFEST_COLUMNS = (
    "uid", "split", "frontal_path", "lateral_path", "frontal_hash", "lateral_hash",
)
BATCH_SIZE = CFG.extract_batch_size


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_lock(path, expected_sha256):
    contents = Path(path).read_bytes()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256) or sha256(contents).hexdigest() != expected_sha256:
        raise ValueError("Selection lock SHA-256 does not match the frozen VAL decision")
    record = json.loads(contents)
    if record.get("selected_on") != "val" or record.get("eligible_for_test") is not True:
        raise ValueError("The frozen VAL decision must explicitly permit TEST extraction")


def _rows(split):
    rows = pd.read_csv(CFG.manifest_path, dtype=str, keep_default_na=False, usecols=MANIFEST_COLUMNS)
    rows = rows.loc[rows["split"].eq(split)].reset_index(drop=True)
    if rows.empty or rows.uid.duplicated().any() or rows[list(MANIFEST_COLUMNS)].eq("").any().any():
        raise ValueError(f"Expected a complete image manifest for {split}")
    return rows


def _identity():
    protocol = _read_json(FEATURE_PROTOCOL)
    manifest_hash = file_hash(CFG.manifest_path)
    if (protocol.get("format") != "paired_views_v1" or protocol.get("data_id") != manifest_hash
            or protocol.get("repo") != CFG.model_repo or protocol.get("resolved_revision") != REVISION):
        raise ValueError("Historical image protocol does not match the locked manifest and encoder")
    installed = {library: importlib.metadata.version(library) for library in protocol["versions"]}
    if installed != protocol["versions"]:
        raise ValueError("The image encoder libraries differ from the pinned historical protocol")
    return {
        "format": "paired_regions_v1",
        "biomedclip_repo": CFG.model_repo,
        "biomedclip_revision": REVISION,
        "extractor_sha256": file_hash(__file__),
        "manifest_sha256": manifest_hash,
        "feature_protocol_sha256": file_hash(FEATURE_PROTOCOL),
        "view_order": list(VIEW_ORDER),
        "region_bounds": [list(box) for box in REGION_BOUNDS],
        "prefix_mode": "float16 after ViT block 10, float32 for last two blocks and projection",
    }, protocol


def _model(device, protocol):
    model, preprocess, _, revision, _ = load_encoder(CFG, revision=REVISION, target_device=device)
    stable = lambda value: re.sub(r" at 0x[0-9a-fA-F]+", "", value)
    if (revision != REVISION or model.training or any(parameter.requires_grad for parameter in model.parameters())
            or stable(repr(preprocess)) != stable(protocol["preprocess"])):
        raise ValueError("The frozen visual encoder or its preprocessing differs from the historical protocol")
    trunk = model.visual.trunk
    if (len(trunk.blocks) != 12 or trunk.global_pool != "token"
            or not isinstance(trunk.head, torch.nn.Identity)
            or not isinstance(trunk.fc_norm, torch.nn.Identity)):
        raise ValueError("Expected the locked BiomedCLIP vision transformer")
    return model, preprocess


def _extract(rows, model, preprocess):
    paths = rows[[f"{view}_path" for view in VIEW_ORDER]].to_numpy().ravel()
    digests = rows[[f"{view}_hash" for view in VIEW_ORDER]].to_numpy().ravel()
    device = next(model.parameters()).device
    trunk = model.visual.trunk
    regions = np.empty((len(paths), len(REGION_BOUNDS), 512), dtype=np.float16)
    global_images = np.empty((len(paths), 512), dtype=np.float32)

    def load_image(pair):
        path, digest = pair
        with Image.open(path) as source:
            image = source.convert("RGB")
            pixels = str(image.size).encode() + image.tobytes()
            if sha256(pixels).hexdigest() != digest:
                raise ValueError(f"Image pixels differ from the locked manifest: {path}")
            return preprocess(image)

    with ThreadPoolExecutor(max_workers=4) as workers, torch.inference_mode():
        for start in range(0, len(paths), 2 * BATCH_SIZE):
            stop = min(len(paths), start + 2 * BATCH_SIZE)
            images = torch.stack(list(workers.map(load_image, zip(paths[start:stop], digests[start:stop]))))
            tokens = trunk.patch_embed(images.to(device))
            tokens = trunk.norm_pre(trunk.patch_drop(trunk._pos_embed(tokens)))
            prefix = trunk.blocks[:-2](tokens).half()
            if tuple(prefix.shape[1:]) != (197, 768):
                raise ValueError(f"Unexpected BiomedCLIP patch shape: {prefix.shape}")
            final = trunk.norm(trunk.blocks[-2:](prefix.float()))
            patches = final[:, 1:].reshape(len(images), 14, 14, 768)
            pooled = torch.stack([
                patches[:, top:bottom, left:right].mean((1, 2))
                for top, bottom, left, right in REGION_BOUNDS
            ], dim=1)
            regions[start:stop] = F.normalize(model.visual.head(pooled).float(), dim=-1).half().cpu().numpy()
            global_images[start:stop] = F.normalize(model.visual.head(final[:, 0]).float(), dim=-1).cpu().numpy()
    if not np.isfinite(regions).all() or not np.isfinite(global_images).all():
        raise ValueError("Nonfinite image features")
    return regions.reshape(len(rows), 2, 16, 512), global_images.reshape(len(rows), 2, 512)


def _validate_regions(regions, count):
    if (regions.shape != (count, 2, 16, 512) or regions.dtype != np.float16
            or not np.isfinite(regions).all()
            or not np.allclose(np.linalg.norm(regions.astype(np.float32), axis=-1), 1, atol=0.002)):
        raise ValueError("Invalid paired region feature array")


def _verify_cached(identity, model, preprocess):
    samples = {}
    for split in ("train", "val"):
        rows = _rows(split)
        cache = FEATURE_DIR / f"{split}.npz"
        marker = _read_json(FEATURE_DIR / f"{split}.json")
        if (marker["sha256"] != file_hash(cache) or marker["revision"] != REVISION
                or marker["manifest_sha256"] != identity["manifest_sha256"]
                or marker["region_bounds"] != identity["region_bounds"]):
            raise ValueError(f"Cannot verify the archived {split} regional extracts")
        chosen = np.linspace(0, len(rows) - 1, num=12, dtype=int)
        with np.load(cache, allow_pickle=False) as source:
            if source["uids"].tolist() != rows.uid.tolist():
                raise ValueError(f"The archived {split} image features have different UIDs")
            expected_regions = source["regions"][chosen]
            expected_globals = source["global_images"][chosen]
        regions, global_images = _extract(rows.iloc[chosen], model, preprocess)
        _validate_regions(regions, len(chosen))
        region_cosine = F.cosine_similarity(torch.from_numpy(regions).float(), torch.from_numpy(expected_regions).float(), dim=-1)
        global_cosine = F.cosine_similarity(torch.from_numpy(global_images), torch.from_numpy(expected_globals), dim=-1)
        region_min, global_min = float(region_cosine.min()), float(global_cosine.min())
        if min(region_min, global_min) < MINIMUM_BASELINE_COSINE:
            raise ValueError(f"Raw {split} replay differs from historical image features: {region_min:.8f}, {global_min:.8f}")
        samples[split] = {
            "studies": len(chosen), "uids": rows.uid.iloc[chosen].tolist(),
            "region_cosine_min": region_min, "global_cosine_min": global_min,
            "max_region_absolute_difference": float(np.max(np.abs(regions.astype(np.float32) - expected_regions))),
        }
    result = {**identity, "samples": samples}
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(VERIFY_PATH, result)
    return result


def verify_train_val(*, device="cuda"):
    """Verify the raw image pipeline on archived regions without materializing TEST arrays."""
    identity, protocol = _identity()
    model, preprocess = _model(device, protocol)
    return _verify_cached(identity, model, preprocess)


def extract_test_regions(lock_path, expected_lock_sha256, *, device="cuda"):
    """Read TEST image inputs after the precommitted VAL selection grants eligibility."""
    _validate_lock(lock_path, expected_lock_sha256)
    identity, protocol = _identity()
    rows = _rows("test")
    metadata = {**identity, "split": "test", "studies": len(rows), "selection_lock_sha256": expected_lock_sha256}
    if MARKER_PATH.is_file():
        record = _read_json(MARKER_PATH)
        if any(record.get(k) != v for k, v in metadata.items()) or record["npz_sha256"] != file_hash(REGIONS_PATH):
            raise ValueError("Existing TEST image inputs do not match their protocol")
        with np.load(REGIONS_PATH, allow_pickle=False) as archive:
            if archive["uids"].tolist() != rows.uid.tolist():
                raise ValueError("Existing TEST image input UID order differs")
            _validate_regions(archive["regions"], len(rows))
        return REGIONS_PATH

    model, preprocess = _model(device, protocol)
    _verify_cached(identity, model, preprocess)
    regions, _ = _extract(rows, model, preprocess)
    _validate_regions(regions, len(rows))
    temporary = REGIONS_PATH.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, uids=rows.uid.to_numpy(dtype=str), regions=regions)
    temporary.replace(REGIONS_PATH)
    write_json(MARKER_PATH, {
        **metadata, "npz_sha256": file_hash(REGIONS_PATH), "verification_sha256": file_hash(VERIFY_PATH),
    })
    return REGIONS_PATH


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--verify", action="store_true")
    task.add_argument("--test-lock", type=Path)
    parser.add_argument("--lock-sha256")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.verify:
        print(json.dumps(verify_train_val(device=args.device)["samples"], indent=2))
    else:
        if args.lock_sha256 is None:
            parser.error("--test-lock requires --lock-sha256")
        print(extract_test_regions(args.test_lock, args.lock_sha256, device=args.device))
