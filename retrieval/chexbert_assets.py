"""Download and verify fixed official CheXbert assets; no model execution."""

import hashlib
import json
from pathlib import Path
import shutil
import urllib.request


SOURCE_COMMIT = "6d22a96d73f18d0a7cf5b0dbebdac50cf8e4c1aa"
SOURCE_HASHES = {
    "README.md": "d09fdb44de9d69742c257c5afb8a9dcd3c20329657ef32089f71044ffe5bbfbb",
    "src/models/bert_labeler.py": "da2a96bde3256347a6f404a269b57b8be7b96a19f718932c8dbe5da9aa0f0949",
    "src/constants.py": "86136c44c37f769b0672512dd13ca0c91189ae75f80ec395cc89355a4f173a30",
}
CHECKPOINT_REPO = "StanfordAIMI/RRG_scorers"
CHECKPOINT_REVISION = "6646433b3ad83a10f6e141db76d0ece44312b236"
CHECKPOINT_SHA256 = "6550703c92d640e1e04d8105a7a185d76ece0f25fcbf033d292785bf22c0fde1"
CHECKPOINT_SIZE = 1314414442
TOKENIZER_REPO = "google-bert/bert-base-uncased"
TOKENIZER_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url, target, expected):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "COMP4471-CheXbert-setup"})
    with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as stream:
        shutil.copyfileobj(response, stream, length=1024 * 1024)
    if _sha256(temporary) != expected:
        raise ValueError(f"Downloaded file failed SHA256 verification: {temporary}")
    temporary.replace(target)


def ensure_chexbert(cfg, *, download=True):
    """Prepare known official source and weights without importing a model.

    Args:
    - cfg: Existing chexbert_repo and chexbert_checkpoint destination paths.
    - download: Download missing assets; existing mismatched files are rejected.

    Returns:
    - Fixed source/checkpoint/tokenizer provenance for cache identities.
      The checkpoint is about 1.31 GB. This never labels reports or trains W.
    """
    for name, expected in SOURCE_HASHES.items():
        path = cfg.chexbert_repo / name
        if not path.is_file():
            if not download:
                raise FileNotFoundError(f"Missing CheXbert source: {path}")
            url = f"https://raw.githubusercontent.com/stanfordmlgroup/CheXbert/{SOURCE_COMMIT}/{name}"
            _download(url, path, expected)
        if _sha256(path) != expected:
            raise ValueError(f"CheXbert source differs from the pinned official version: {path}")
    checkpoint = cfg.chexbert_checkpoint
    if not checkpoint.is_file():
        if not download:
            raise FileNotFoundError("Missing CheXbert checkpoint; run python -m retrieval.chexbert_assets")
        print("Downloading Stanford AIMI CheXbert checkpoint (1.31 GB)...", flush=True)
        url = f"https://huggingface.co/{CHECKPOINT_REPO}/resolve/{CHECKPOINT_REVISION}/chexbert.pth"
        _download(url, checkpoint, CHECKPOINT_SHA256)
    if checkpoint.stat().st_size != CHECKPOINT_SIZE or _sha256(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("CheXbert checkpoint differs from the pinned Stanford AIMI weights")
    record = {"source_repo": "https://github.com/stanfordmlgroup/CheXbert",
              "source_commit": SOURCE_COMMIT, "source_hashes": SOURCE_HASHES,
              "checkpoint_repo": CHECKPOINT_REPO, "checkpoint_revision": CHECKPOINT_REVISION,
              "checkpoint_sha256": CHECKPOINT_SHA256, "checkpoint_size": CHECKPOINT_SIZE,
              "tokenizer_repo": TOKENIZER_REPO, "tokenizer_revision": TOKENIZER_REVISION}
    cfg.chexbert_repo.mkdir(parents=True, exist_ok=True)
    (cfg.chexbert_repo / "asset_protocol.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8")
    return record


if __name__ == "__main__":
    from .config import Config
    ensure_chexbert(Config())
    print("CheXbert assets verified. No inference or training was run.")
