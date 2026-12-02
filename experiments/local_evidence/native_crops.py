"""Extract native-encoder full-frame and overlapping square-crop embeddings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F

from prepare import CFG, MINIMUM_BASELINE_COSINE, REVISION, RUN, file_hash, write_json
from prepare_test_regions import VIEW_ORDER, _identity, _model, _read_json, _rows, _validate_lock


OUT = RUN / "native_crops"
CROP_ORDER = ("full", "top_left", "top_right", "bottom_left", "bottom_right")
CROP_FRACTION = 2 / 3
PADDING_COLOR = (0, 0, 0)
SOURCE_IMAGE_BATCH = 16
PIXEL_WORKERS = 6


def _load_source(source):
    path, digest = source
    with Image.open(path) as original:
        image = original.convert("RGB")
    if sha256(str(image.size).encode() + image.tobytes()).hexdigest() != digest:
        raise ValueError(f"Image pixels differ from the locked manifest: {path}")
    return image


def _crop_images(image):
    width, height = image.size
    side = max(width, height)
    left, top = (side - width) // 2, (side - height) // 2
    full = ImageOps.expand(image, (left, top, side - width - left, side - height - top), fill=PADDING_COLOR)
    crop_side = max(1, round(side * CROP_FRACTION))
    end = side - crop_side
    quadrants = (full.crop((x, y, x + crop_side, y + crop_side)) for x, y in ((0, 0), (end, 0), (0, end), (end, end)))
    return (full, *quadrants)


def _sources(rows):
    paths = rows[[f"{view}_path" for view in VIEW_ORDER]].to_numpy().ravel()
    digests = rows[[f"{view}_hash" for view in VIEW_ORDER]].to_numpy().ravel()
    return list(zip(paths, digests))


def _encode(model, images):
    device = next(model.parameters()).device
    return F.normalize(model.encode_image(images.to(device)).float(), dim=-1).cpu()


def _check_center(model, preprocess, split, workers):
    rows = _rows(split)
    sample = np.linspace(0, len(rows) - 1, num=8, dtype=int)
    with np.load(CFG.feature_dir / f"{split}.npz", allow_pickle=False) as old:
        if old["uids"].tolist() != rows.uid.tolist():
            raise ValueError(f"Existing centered image features have different {split} UID order")
        target = torch.from_numpy(np.stack([old[view][sample] for view in VIEW_ORDER], axis=1).reshape(-1, 512))
    images = list(workers.map(_load_source, _sources(rows.iloc[sample])))
    actual = _encode(model, torch.stack([preprocess(image) for image in images]))
    cosine = float(F.cosine_similarity(actual, target, dim=-1).min())
    if cosine < MINIMUM_BASELINE_COSINE:
        raise ValueError(f"Original center transform failed the {split} historical replay: {cosine:.8f}")
    return cosine


def _extract(rows, model, preprocess, workers, split):
    sources = _sources(rows)
    crops = np.empty((len(sources), len(CROP_ORDER), 512), dtype=np.float16)
    device = next(model.parameters()).device
    started = time.perf_counter()

    def tensor_views(source):
        return torch.stack([preprocess(image) for image in _crop_images(_load_source(source))])

    for position in range(0, len(sources), SOURCE_IMAGE_BATCH):
        stop = min(position + SOURCE_IMAGE_BATCH, len(sources))
        batch = torch.stack(list(workers.map(tensor_views, sources[position:stop])))
        if batch.shape[2:] != (3, 224, 224):
            raise ValueError(f"Unexpected native encoder pixel shape {batch.shape}")
        if device.type == "cuda":
            batch = batch.pin_memory()
        values = _encode(model, batch.flatten(0, 1)).reshape(stop - position, len(CROP_ORDER), 512)
        crops[position:stop] = values.half().numpy()
        if position % (40 * SOURCE_IMAGE_BATCH) == 0 or stop == len(sources):
            elapsed = time.perf_counter() - started
            print(f"{split}: encoded {stop:,}/{len(sources):,} source images ({elapsed:.1f}s)", flush=True)
    return crops.reshape(len(rows), len(VIEW_ORDER), len(CROP_ORDER), 512)


def _check_arrays(crops, shape):
    if (list(crops.shape) != shape or crops.dtype != np.float16 or not np.isfinite(crops).all()
            or not np.allclose(np.linalg.norm(crops.astype(np.float32), axis=-1), 1.0, atol=0.002)):
        raise ValueError("Invalid native crop embeddings")


@torch.inference_mode()
def build_crops(splits, *, lock_path=None, expected_lock_sha256=None, device="cuda"):
    """Build requested splits, with TEST image access after a hash-locked VAL decision."""
    splits = tuple(dict.fromkeys(splits))
    if not splits or not set(splits) <= {"train", "val", "test"}:
        raise ValueError("Choose train, val, or test")
    if "test" in splits:
        if lock_path is None or expected_lock_sha256 is None:
            raise ValueError("TEST crops require the confirmed VAL selection lock and its SHA-256")
        _validate_lock(lock_path, expected_lock_sha256)
    historical, protocol = _identity()
    common = {
        "format": "native_crops_v1", "model_repo": CFG.model_repo, "revision": REVISION,
        "source_sha256": file_hash(__file__), "manifest_sha256": historical["manifest_sha256"],
        "feature_protocol_sha256": historical["feature_protocol_sha256"], "view_order": list(VIEW_ORDER),
        "crop_order": list(CROP_ORDER), "crop_side_fraction": CROP_FRACTION,
        "padding_rgb": list(PADDING_COLOR), "dtype": "float16",
    }
    results = {}
    model, preprocess = None, None
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=PIXEL_WORKERS) as workers:
        for split in splits:
            rows = _rows(split)
            path, marker = OUT / f"{split}.npz", OUT / f"{split}.json"
            metadata = {**common, "split": split, "shape": [len(rows), 2, 5, 512]}
            if split == "test":
                metadata["selection_lock_sha256"] = expected_lock_sha256
            if marker.is_file():
                recorded = _read_json(marker)
                if any(recorded.get(k) != v for k, v in metadata.items()) or recorded["sha256"] != file_hash(path):
                    raise ValueError(f"Existing {split} crop cache differs from its protocol")
                with np.load(path, allow_pickle=False) as archive:
                    if archive["uids"].tolist() != rows.uid.tolist():
                        raise ValueError(f"Existing {split} crop UIDs differ")
                    _check_arrays(archive["crops"], metadata["shape"])
                results[split] = path
                continue
            if model is None:
                model, preprocess = _model(device, protocol)
            center_splits = ("train", "val") if split == "test" else (split,)
            center = {name: _check_center(model, preprocess, name, workers) for name in center_splits}
            print(f"{split}: original center replay {center}", flush=True)
            crops = _extract(rows, model, preprocess, workers, split)
            _check_arrays(crops, metadata["shape"])
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez(stream, uids=rows.uid.to_numpy(dtype=str), crops=crops)
            temporary.replace(path)
            write_json(marker, {**metadata, "sha256": file_hash(path), "center_cosine_min": center})
            results[split] = path
    return results


def extract_native_crops(split, lock_path=None, expected_lock_sha256=None, device="cuda"):
    """Return the verified path to uids and [study, view, crop, 512] arrays."""
    return build_crops((split,), lock_path=lock_path, expected_lock_sha256=expected_lock_sha256, device=device)[split]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "val", "test"), action="append")
    parser.add_argument("--test-lock", type=Path)
    parser.add_argument("--lock-sha256")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(build_crops(args.split or ("train", "val"), lock_path=args.test_lock,
                      expected_lock_sha256=args.lock_sha256, device=args.device), flush=True)
