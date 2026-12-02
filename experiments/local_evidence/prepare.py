"""Extract aligned image-region and sentence embeddings with frozen BiomedCLIP."""

import argparse
import json
import os
from pathlib import Path
import re
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from retrieval.config import Config
from retrieval.features import load_features
from retrieval.models.biomedclip import load_encoder
from retrieval.utils import file_hash


CFG = Config()
RUN = CFG.output_dir / "runs/local_evidence_20261201"
FEATURE_DIR = RUN / "features"
PREFIX_DIR = (ROOT / "history/2026-11-09_before_D_semantic/artifacts/outputs"
              / "dual_view_retrieval/prefix_tokens_v4/last_2")
REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
GRID_EDGES = (0, 3, 7, 10, 14)
REGION_BOUNDS = tuple(
    (top, bottom, left, right)
    for top, bottom in zip(GRID_EDGES, GRID_EDGES[1:])
    for left, right in zip(GRID_EDGES, GRID_EDGES[1:])
)
SPLITS = ("train", "val")
MINIMUM_BASELINE_COSINE = 0.9999


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def split_sentences(text):
    """Keep deidentified wording and negation; remove only list markers."""
    text = re.sub(r"(?<!\S)\d+[.)](?=\s+[A-Z])", " ", str(text))
    # Keep punctuation attached to the preceding sentence and preserve decimals.
    pieces = re.split(r"(?<=[.!?])\s+|\r?\n+", text.strip())
    return [clean for piece in pieces if (clean := " ".join(piece.split())).strip(".!? ")]


def report_sentences(rows):
    sentences = []
    for row in rows.itertuples(index=False):
        parts = [(text, code) for code, section in ((1, row.findings), (2, row.impression))
                 for text in split_sentences(section)]
        if not parts:
            parts = [(text, 3) for text in split_sentences(row.report)]
        if not parts:
            raise ValueError(f"Study {row.uid} has no usable report sentences")
        sentences.append(parts)
    return sentences


def encode_texts(texts, model, tokenizer, batch_size=48):
    """Trim only trailing padding to avoid running attention on padded tokens."""
    result = np.empty((len(texts), 512), dtype=np.float32)
    pad = model.text.config.pad_token_id
    device = next(model.parameters()).device
    # Sorting by text length keeps unusually long reports out of short batches.
    order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    for start in range(0, len(order), batch_size):
        positions = order[start:start + batch_size]
        tokens = tokenizer([texts[index] for index in positions], context_length=CFG.context_length)
        last = int(torch.where((tokens != pad).any(dim=0))[0].max()) + 1
        values = F.normalize(model.encode_text(tokens[:, :last].to(device)).float(), dim=-1)
        result[positions] = values.cpu().numpy()
    return result


def encode_regions(tokens, model, reference):
    """Pool 16 non-overlapping regions from the 14-by-14 final patch grid."""
    trunk = model.visual.trunk
    if (trunk.global_pool != "token" or not isinstance(trunk.head, torch.nn.Identity)
            or not isinstance(trunk.fc_norm, torch.nn.Identity)):
        raise ValueError("The pinned visual encoder no longer exposes the expected CLIP projection")
    if tokens.shape != (len(reference), 2, 197, 768) or tokens.dtype != np.float16:
        raise ValueError(f"Unexpected visual prefix array {tokens.shape} {tokens.dtype}")
    regions = np.empty((len(reference), 2, len(REGION_BOUNDS), 512), dtype=np.float16)
    minimum = 1.0
    device = next(model.parameters()).device
    for start in range(0, len(tokens), 16):
        batch = torch.from_numpy(tokens[start:start + 16].copy()).flatten(0, 1)
        hidden = trunk.blocks[-2:](batch.to(device, dtype=torch.float32))
        final = trunk.norm(hidden)
        cls = F.normalize(model.visual.head(final[:, 0]).float(), dim=-1)
        ref = torch.as_tensor(reference[start:start + 16], device=device).flatten(0, 1)
        minimum = min(minimum, float((cls * ref).sum(dim=-1).min()))
        patch = final[:, 1:].reshape(len(batch), 14, 14, -1)
        pooled = torch.stack([patch[:, r0:r1, c0:c1].mean((1, 2))
                              for r0, r1, c0, c1 in REGION_BOUNDS], dim=1)
        projected = F.normalize(model.visual.head(pooled).float(), dim=-1).half().cpu().numpy()
        regions[start:start + 16] = projected.reshape(-1, 2, len(REGION_BOUNDS), 512)
    if minimum < MINIMUM_BASELINE_COSINE:
        raise ValueError(f"Visual CLS features do not reproduce the locked baseline: {minimum:.7f}")
    return regions, minimum


def pad_sentences(sentences, model, tokenizer):
    unique = list(dict.fromkeys(text for row in sentences for text, _ in row))
    ordinal = {text: index for index, text in enumerate(unique)}
    encoded = encode_texts(unique, model, tokenizer).astype(np.float16)
    shape = (len(sentences), max(map(len, sentences)))
    vectors = np.zeros((*shape, 512), dtype=np.float16)
    sections = np.zeros(shape, dtype=np.int8)
    texts = np.full(shape, "", dtype=f"<U{max(map(len, unique))}")
    for index, row in enumerate(sentences):
        values, codes = zip(*row)
        vectors[index, :len(row)] = encoded[[ordinal[text] for text in values]]
        sections[index, :len(row)] = codes
        texts[index, :len(row)] = values
    return vectors, sections, texts


def input_identity(split):
    """Verify the archived prefix against the pinned baseline and manifest."""
    baseline = load_features(CFG, split)
    path = CFG.feature_dir / f"{split}.npz"
    prefix = PREFIX_DIR / f"{split}.npy"
    meta = json.loads((PREFIX_DIR / f"{split}.complete.json").read_text(encoding="utf-8"))
    manifest_sha = file_hash(CFG.manifest_path)
    baseline_sha = file_hash(path)
    prefix_sha = file_hash(prefix)
    if (meta["uids"] != baseline.rows.uid.tolist()
            or meta["identity"]["feature_protocol"]["resolved_revision"] != REVISION
            or meta["identity"]["manifest_sha256"] != manifest_sha
            or meta["feature_npz_sha256"] != baseline_sha
            or meta["token_sha256"] != prefix_sha):
        raise ValueError(f"Archived {split} prefix does not match the locked features")
    identity = dict(version=1, split=split, rows=len(baseline.rows), revision=REVISION,
                    manifest_sha256=manifest_sha, baseline_sha256=baseline_sha, token_sha256=prefix_sha,
                    extractor_sha256=file_hash(Path(__file__)), region_bounds=[list(x) for x in REGION_BOUNDS])
    return baseline, path, prefix, identity


def cached_record(path, marker, identity):
    if not path.is_file() or not marker.is_file():
        return None
    record = json.loads(marker.read_text(encoding="utf-8"))
    if any(record.get(key) != value for key, value in identity.items()):
        return None
    return record if record.get("sha256") == file_hash(path) else None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, action="append")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if not torch.cuda.is_available():
        raise RuntimeError("Extraction requires CUDA")
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    model, tokenizer = None, None
    for split in dict.fromkeys(args.split or SPLITS):
        baseline, reference_path, prefix_path, identity = input_identity(split)
        path = FEATURE_DIR / f"{split}.npz"
        marker = FEATURE_DIR / f"{split}.json"
        if cached_record(path, marker, identity) is not None:
            print(f"{split}: verified existing cache", flush=True)
            continue
        if model is None:
            model, _, tokenizer, revision, _ = load_encoder(CFG, revision=REVISION, target_device="cuda")
            if revision != REVISION:
                raise ValueError("Unexpected BiomedCLIP revision")
        with np.load(reference_path, allow_pickle=False) as original:
            global_images = np.stack([original["frontal"], original["lateral"]], axis=1)
        regions, image_min = encode_regions(np.load(prefix_path, mmap_mode="r"), model, global_images)
        print(f"{split}: pooled {len(regions)} studies; CLS cosine minimum {image_min:.7f}", flush=True)
        report_check = encode_texts(baseline.rows.report.tolist(), model, tokenizer)
        text_min = float((report_check * baseline.texts).sum(axis=-1).min())
        if text_min < MINIMUM_BASELINE_COSINE:
            raise ValueError(f"Full report features do not reproduce the locked baseline: {text_min:.7f}")
        sentences, sections, texts = pad_sentences(report_sentences(baseline.rows), model, tokenizer)
        mask = sections > 0
        if not (np.isfinite(regions).all() and np.isfinite(sentences).all()
                and mask.any(axis=1).all() and (np.linalg.norm(sentences[mask], axis=-1) > 0.999).all()):
            raise ValueError(f"Invalid local embeddings for {split}")
        with path.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream, uids=baseline.rows.uid.to_numpy(dtype=str), regions=regions,
                     global_images=global_images, global_texts=baseline.texts, sentences=sentences,
                     sentence_mask=mask, sentence_section=sections, sentence_text=texts,
                     region_bounds=np.array(REGION_BOUNDS, dtype=np.int8))
        path.with_suffix(".tmp").replace(path)
        write_json(marker, dict(identity, sha256=file_hash(path), sentences=int(mask.sum()),
                                maximum_sentences=sentences.shape[1], minimum_image_cosine=image_min,
                                minimum_text_cosine=text_min))
        print(f"{split}: {mask.sum()} sentences (maximum {sentences.shape[1]} per study); "
              f"full text cosine minimum {text_min:.7f}; saved {path}", flush=True)


if __name__ == "__main__":
    main()
