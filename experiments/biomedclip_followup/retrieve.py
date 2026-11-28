"""Rank an existing report gallery for a real image pair using a saved follow-up checkpoint."""
import argparse
import json
from pathlib import Path

from prepare import CFG, OUT, REVISION, padded_image
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

from evaluate import load_checkpoint
from refine import EXTRA, TITLES, adjusted, terms
from model import gpu, score, unit
from retrieval.features import load_features
from retrieval.models.biomedclip import load_encoder
from retrieval.utils import file_hash
from search import frozen_weights, initialize


@torch.inference_mode()
def prepare_pair(encoder, preprocess, paths, setting):
    images=[]
    for path in paths:
        with Image.open(path) as f:
            images.append(preprocess(f.convert("RGB")))
    trunk=encoder.visual.trunk
    saved={}
    handle=trunk.blocks[-1].mlp.fc2.register_forward_pre_hook(
        lambda m,inp:saved.update(hidden=inp[0][:,0].clone()))
    try:
        tokens=trunk._pos_embed(trunk.patch_embed(torch.stack(images).cuda()))
        tokens=trunk.blocks(trunk.norm_pre(trunk.patch_drop(tokens)))
    finally:
        handle.remove()
    norm=trunk.norm(tokens)
    views=unit(encoder.visual.head(norm[:,0]))[None]
    if "patch" in setting:
        patches=unit(encoder.visual.head(norm[:,1:].mean(1)))[None]
        views=unit(torch.lerp(views,patches,setting["patch"]))
    if "padded" in setting:
        full=torch.stack([padded_image(path,preprocess) for path in paths]).cuda()
        views=unit(torch.lerp(views,unit(encoder.encode_image(full))[None],setting["padded"]))
    return dict(views=views,cls=tokens[:,0][None],hidden=saved["hidden"][None])


def gallery_inputs(split,setting,frozen):
    # A gallery needs only BiomedCLIP report embeddings and the texts to display.
    if split not in ("train","val"):
        raise ValueError("Supported galleries: train, val")
    data=load_features(CFG,split)
    prepared={"texts":gpu(data.texts)}
    if "section" in setting or setting["family"] in ("text_lora","both_lora"):
        path=OUT/"features"/f"{split}.npz"
        marker=json.loads(path.with_suffix(".json").read_text())
        assert marker["sha256"]==file_hash(path)
        with np.load(path,allow_pickle=False) as extra:
            assert extra["uids"].tolist()==data.rows.uid.tolist()
            if "section" in setting:
                sections=unit(torch.lerp(gpu(extra["findings"]),gpu(extra["impression"]),setting["impression_share"]))
                prepared["texts"]=unit(torch.lerp(prepared["texts"],sections,setting["section"]))
            else:
                prepared["text_hidden"]=gpu(extra["text_hidden"])
                prepared["text_raw"]=F.linear(prepared["text_hidden"],frozen["text_proj"])
    return data.rows,prepared


@torch.inference_mode()
def rank_images(frontal,lateral,family=None,seed=42,gallery="train"):
    initialize()
    if family is None:
        family=json.loads((OUT/"selection_lock.json").read_text())["nominated"]
    frozen=frozen_weights()
    model,support,pack=load_checkpoint(family,seed,frozen)
    rows,prepared=gallery_inputs(gallery,pack["spec"],frozen)
    encoder,preprocess,_,rev,_=load_encoder(CFG,revision=REVISION,target_device="cuda")
    assert rev==REVISION
    encoder.eval()
    prepared.update(prepare_pair(encoder,preprocess,[Path(frontal),Path(lateral)],pack["spec"]))
    if family in TITLES:
        original,clinical=terms(model,prepared,support)
        values=adjusted(original,clinical,pack["spec"]).cpu().numpy()[0]
    else:
        values=score(model,prepared,support).cpu().numpy()[0]
    perm=np.random.default_rng(CFG.gallery_seed).permutation(len(rows))
    order=perm[np.argsort(-values[perm],kind="stable")]
    return pd.DataFrame(dict(rank=np.arange(1,len(rows)+1),uid=rows.uid.to_numpy()[order],
                        score=values[order],report=rows.report.to_numpy()[order]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("frontal")
    parser.add_argument("lateral")
    parser.add_argument("--family",default=None)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--gallery",choices=("train","val"),default="train")
    args=parser.parse_args()
    print(rank_images(args.frontal,args.lateral,args.family,args.seed,args.gallery).head().to_string(index=False))
