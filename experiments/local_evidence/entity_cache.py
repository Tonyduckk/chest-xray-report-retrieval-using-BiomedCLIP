"""Encode exact RadGraph entity phrases with the frozen BiomedCLIP text encoder."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from data import atom_set, graph_bank, read, write
from huggingface_hub import try_to_load_from_cache
from prepare import (
    CFG, MINIMUM_BASELINE_COSINE, REVISION, RUN, encode_texts, file_hash,
    load_encoder, load_features,
)
from single_view_labels import GRAPHS as EXTRA_GRAPHS, verified_inputs, verify_outputs


ATOM_PATH = RUN / "entity_semantics" / "atoms.npz"
PAIRED_GRAPHS = {
    "train": CFG.output_dir / "runs/radgraph_guided_20261125/train_graphs.json",
    "val": CFG.output_dir / "report_features/radgraph_xl_v4/val.annotations.json",
}


def _typed_atoms(graphs):
    return sorted({atom for graph in graphs for atom in atom_set(graph)})


def _unit_vectors(phrases, vectors):
    if vectors.shape != (len(phrases), 512) or vectors.dtype != np.float32:
        raise ValueError("Invalid BiomedCLIP entity embedding shape or dtype")
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("BiomedCLIP entity embeddings must be finite unit vectors")
    return dict(zip(phrases, vectors))


def _encoder(device):
    model, _, tokenizer, revision, _ = load_encoder(CFG, revision=REVISION, target_device=device)
    if revision != REVISION or any(param.requires_grad for param in model.parameters()) or model.training:
        raise ValueError("The locked frozen BiomedCLIP encoder is required")
    return model, tokenizer


@torch.inference_mode()
def encode_atoms(graphs, *, device=None):
    """Return exact entity phrase -> 512-D unit vector for supplied graphs."""
    phrases = sorted({phrase for phrase, _, _ in _typed_atoms(graphs)})
    if not phrases:
        return {}
    model, tokenizer = _encoder(device)
    return _unit_vectors(phrases, encode_texts(phrases, model, tokenizer))


def load_atoms(path=ATOM_PATH):
    """Load the verified phrase cache. Polarity and relation remain in the graph keys."""
    path = Path(path)
    marker = read(path.with_suffix(".json"))
    if marker["revision"] != REVISION or marker["npz_sha256"] != file_hash(path):
        raise ValueError("Entity cache failed its BiomedCLIP revision or file checksum")
    with np.load(path, allow_pickle=False) as archive:
        phrases = archive["phrases"].tolist()
        rows = archive["atom_phrase_index"]
        labels = archive["atom_labels"].tolist()
        relations = archive["atom_has_relation"].tolist()
        atoms = list(zip(rows.tolist(), labels, relations))
        if (phrases != sorted(set(phrases)) or len(phrases) != marker["unique_phrases"]
                or rows.shape != (len(labels),) or len(labels) != len(relations)
                or len(atoms) != marker["typed_atoms"] or atoms != sorted(set(atoms))
                or (rows < 0).any() or (rows >= len(phrases)).any()):
            raise ValueError("Invalid typed RadGraph atom index")
        return _unit_vectors(phrases, archive["vectors"])


def _graph_inputs():
    paired = {split: load_features(CFG, split) for split in PAIRED_GRAPHS}
    graphs = {split: graph_bank(features.rows, split) for split, features in paired.items()}
    extra, audit = verified_inputs()
    hashes = [sha256(report.encode("utf8")).hexdigest() for report in extra.report]
    identity = {key: audit[key] for key in ("split", "manifest_sha256", "feature_sha256")}
    if not verify_outputs(extra.uid.tolist(), hashes, identity):
        raise ValueError("Verified extra TRAIN annotations are required")
    annotations = read(EXTRA_GRAPHS)["annotations"]
    graphs["train_single_view"] = [annotations[key] for key in hashes]
    return paired["train"], graphs


def _encoder_checksums():
    digests = {}
    for asset in ("open_clip_config.json", "open_clip_pytorch_model.bin"):
        path = try_to_load_from_cache(
            CFG.model_repo, asset, revision=REVISION, cache_dir=CFG.model_dir / "hf_cache",
        )
        if not isinstance(path, (str, Path)):
            raise FileNotFoundError(f"Missing cached BiomedCLIP {asset} at {REVISION}")
        digests[asset] = file_hash(path)
    return digests


@torch.inference_mode()
def build_cache(device):
    train, groups = _graph_inputs()
    atoms = _typed_atoms(graph for graphs in groups.values() for graph in graphs)
    phrases = sorted({phrase for phrase, _, _ in atoms})
    positions = {phrase: idx for idx, phrase in enumerate(phrases)}
    marker_path = ATOM_PATH.with_suffix(".json")
    identity = {
        "version": 1,
        "code_sha256": file_hash(__file__),
        "model_repo": CFG.model_repo,
        "revision": REVISION,
        "encoder_sha256": _encoder_checksums(),
        "annotation_sha256": {
            split: file_hash(path) for split, path in {**PAIRED_GRAPHS, "train_single_view": EXTRA_GRAPHS}.items()
        },
        "report_count": {split: len(graphs) for split, graphs in groups.items()},
        "context_length": CFG.context_length,
        "unique_phrases": len(phrases),
        "typed_atoms": len(atoms),
        "dimension": 512,
    }
    if marker_path.exists():
        manifest = read(marker_path)
        if any(manifest.get(key) != value for key, value in identity.items()):
            raise ValueError("Existing entity cache diverges from verified source identity")
        load_atoms()
        return manifest

    model, tokenizer = _encoder(device)
    sample = np.linspace(0, len(train.rows) - 1, num=12, dtype=int)
    replay = encode_texts(train.rows.report.iloc[sample].tolist(), model, tokenizer)
    replay_min = float((replay * train.texts[sample]).sum(1).min())
    if replay_min < MINIMUM_BASELINE_COSINE:
        raise ValueError(f"Frozen BiomedCLIP cannot reproduce paired TRAIN report vectors: {replay_min:.8f}")
    vectors = encode_texts(phrases, model, tokenizer)
    _unit_vectors(phrases, vectors)
    ATOM_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = ATOM_PATH.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(
            stream, phrases=np.asarray(phrases, dtype=str), vectors=vectors,
            atom_phrase_index=np.asarray([positions[phrase] for phrase, _, _ in atoms], dtype=np.int32),
            atom_labels=np.asarray([label for _, label, _ in atoms], dtype=str),
            atom_has_relation=np.asarray([relation for _, _, relation in atoms], dtype=bool),
        )
    temporary.replace(ATOM_PATH)
    manifest = dict(identity, npz_sha256=file_hash(ATOM_PATH), original_train_report_cosine_min=replay_min)
    write(marker_path, manifest)
    load_atoms()
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    result = build_cache(args.device)
    print(f"Cached {result['unique_phrases']} entity phrases and {result['typed_atoms']} typed atoms")
    print(f"Training report replay minimum cosine {result['original_train_report_cosine_min']:.8f}")
