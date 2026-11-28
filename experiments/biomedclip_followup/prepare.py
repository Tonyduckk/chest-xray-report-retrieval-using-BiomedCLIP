"""Make the additional frozen features for this experiment from the pinned BiomedCLIP."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from retrieval.config import Config
from retrieval.features import load_features
from retrieval.models.biomedclip import load_encoder
from retrieval.utils import file_hash

CFG = Config()
OUT = CFG.output_dir / "runs/biomedclip_followup_20261122"
ARCHIVE = ROOT / "history/2026-11-09_before_D_semantic/artifacts/outputs/dual_view_retrieval"
REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def padded_image(path, preprocess):
    with Image.open(path) as image:
        square = ImageOps.pad(image.convert("L"), (224, 224), Image.Resampling.BICUBIC, color=0)
        return preprocess(square.convert("RGB"))


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    out = OUT / "features"
    out.mkdir(parents=True, exist_ok=True)
    model, preprocess, tokenizer, rev, _ = load_encoder(CFG, revision=REVISION, target_device="cuda")
    assert rev == REVISION
    model.eval()
    trunk = model.visual.trunk
    block = trunk.blocks[-1]
    assert trunk.global_pool == "token" and isinstance(block.ls2, torch.nn.Identity)
    assert isinstance(trunk.head, torch.nn.Identity) and isinstance(trunk.fc_norm, torch.nn.Identity)
    weights = {"norm_w": trunk.norm.weight.cpu(), "norm_b": trunk.norm.bias.cpu(),
               "norm_eps": trunk.norm.eps, "visual_proj": model.visual.head.proj.weight.cpu(),
               "text_proj": model.text.proj[-1].weight.cpu()}
    torch.save(weights, out / "frozen_tail.pt")
    for split in ("train", "val"):
        cache = out / f"{split}.npz"
        marker = out / f"{split}.json"
        if marker.exists() and cache.exists():
            record = json.loads(marker.read_text())
            if record["sha256"] == file_hash(cache) and record["revision"] == rev:
                print(f"{split}: already verified", flush=True)
                continue
        baseline = load_features(CFG, split)
        rows = baseline.rows
        with np.load(CFG.feature_dir / f"{split}.npz", allow_pickle=False) as original:
            reference = np.stack([original["frontal"], original["lateral"]], axis=1)
        directory = ARCHIVE / "prefix_tokens_v4/last_2"
        meta = json.loads((directory / f"{split}.complete.json").read_text())
        token_path = directory / f"{split}.npy"
        assert (meta["uids"] == rows.uid.tolist() and meta["identity"]["feature_protocol"]["resolved_revision"] == rev
                and meta["identity"]["manifest_sha256"] == file_hash(CFG.manifest_path)
                and meta["feature_npz_sha256"] == file_hash(CFG.feature_dir / f"{split}.npz")
                and meta["token_sha256"] == file_hash(token_path))
        tokens = np.load(token_path, mmap_mode="r")
        saved = {}
        handle = block.mlp.fc2.register_forward_pre_hook(lambda m, inp: saved.update(h=inp[0][:, 0].clone()))
        cls, hidden, patches, check = [], [], [], []
        for i in range(0, len(rows), 8):
            batch = torch.from_numpy(tokens[i:i+8].copy()).flatten(0, 1).to("cuda", dtype=torch.float32)
            output = trunk.blocks[-2:](batch)
            normal = trunk.norm(output)
            check.append(F.normalize(model.visual.head(normal[:, 0])).cpu().numpy())
            patches.append(F.normalize(model.visual.head(normal[:, 1:].mean(1))).cpu().numpy())
            cls.append(output[:, 0].cpu().numpy())
            hidden.append(saved.pop("h").cpu().numpy())
        handle.remove()
        minimum = (np.concatenate(check).reshape(reference.shape) * reference).sum(-1).min()
        assert minimum > 0.9999, minimum
        text_hidden, text_check = [], []
        handle = model.text.proj[-1].register_forward_pre_hook(lambda m, inp: saved.update(t=inp[0].clone()))
        for i in range(0, len(rows), 16):
            tok = tokenizer(rows.report.iloc[i:i+16].tolist(), context_length=CFG.context_length).cuda()
            text_check.append(F.normalize(model.encode_text(tok).float()).cpu().numpy())
            text_hidden.append(saved.pop("t").cpu().numpy())
        handle.remove()
        text_min = (np.concatenate(text_check) * baseline.texts).sum(-1).min()
        assert text_min > 0.9999, text_min
        sections = {}
        for name in ("findings", "impression"):
            strings = [str(s).strip() or report for s, report in zip(rows[name], rows.report)]
            unique, inverse = np.unique(strings, return_inverse=True)
            vectors = []
            for i in range(0, len(unique), 16):
                tok = tokenizer(unique[i:i+16].tolist(), context_length=CFG.context_length).cuda()
                vectors.append(F.normalize(model.encode_text(tok).float()).cpu().numpy())
            sections[name] = np.concatenate(vectors)[inverse]
        print(f"{split}: original image/text cosine minima {minimum:.7f}/{text_min:.7f}; encoding full frames", flush=True)
        paths = rows[["frontal_path", "lateral_path"]].to_numpy().flatten().tolist()
        padded = []
        with ThreadPoolExecutor(max_workers=5) as pool:
            for i in range(0, len(paths), 16):
                batch = torch.stack(list(pool.map(lambda p: padded_image(p, preprocess), paths[i:i+16]))).cuda()
                padded.append(F.normalize(model.encode_image(batch).float()).cpu().numpy())
        with cache.with_suffix(".tmp").open("wb") as stream:
            np.savez(stream, uids=rows.uid.to_numpy(dtype=str), cls=np.concatenate(cls).reshape(len(rows),2,-1),
                     hidden=np.concatenate(hidden).reshape(len(rows),2,-1),
                     patches=np.concatenate(patches).reshape(len(rows),2,-1),
                     padded=np.concatenate(padded).reshape(len(rows),2,-1),
                     text_hidden=np.concatenate(text_hidden), **sections)
        cache.with_suffix(".tmp").replace(cache)
        write_json(marker, dict(revision=rev, sha256=file_hash(cache), rows=len(rows),
                   manifest_sha256=file_hash(CFG.manifest_path), token_sha256=meta["token_sha256"],
                   minimum_image_cosine=float(minimum), minimum_text_cosine=float(text_min)))
        print(f"{split}: saved", flush=True)


if __name__ == "__main__":
    main()
