"""Shared frozen BiomedCLIP inputs for the finding-aware retrieval experiment."""
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.append(str(ROOT/"experiments/biomedclip_followup"))

import numpy as np
import torch
from torch.nn import functional as F

from metrics import setup, evaluate
from model import targets, eligible
from prepare import write_json
from search import grouped_folds, initialize, save_table
from retrieval.config import Config
from retrieval.features import load_features
from retrieval.final_model import final_model_info
from retrieval.report_evaluation import _load_labels
from retrieval.semantic import load_report_features
from retrieval.utils import file_hash

CFG = Config()
RUN = CFG.output_dir/"runs/finding_aware_20261130"
PRIOR = CFG.output_dir/"runs/biomedclip_followup_20261122"
LABELS = ROOT/("history/2026-11-09_before_D_semantic/artifacts/outputs/dual_view_retrieval/"
              "runs/adaptation_v4_20261107/train_clinical_labels.npz")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def seal(path,record):
    if path.exists():
        if read(path)!=record:
            raise ValueError(f"Protocol changed: {path}")
    else:
        write_json(path,record)


def gpu(array):
    return torch.as_tensor(array,device="cuda")


def load_split(split):
    if split not in ("train","val"):
        raise ValueError("This experiment uses TRAIN and VAL.")
    front = load_features(replace(CFG,view="frontal"),split)
    side = load_features(replace(CFG,view="lateral"),split)
    rows = front.rows
    if not rows.uid.equals(side.rows.uid):
        raise ValueError("Frontal and lateral views are misaligned")
    if split=="train":
        with np.load(LABELS,allow_pickle=False) as z:
            if z["uids"].tolist()!=rows.uid.tolist() or z["reports"].tolist()!=rows.report.tolist():
                raise ValueError("TRAIN findings are misaligned")
            labels = z["labels"][:,:13]
    else:
        labels = _load_labels(CFG.run_dir/"val/chexbert_pairs.csv",rows)[:,:13]
    if not np.isin(labels,[0,1,2,3]).all():
        raise ValueError("Unknown CheXbert state")
    data = dict(views=gpu(np.stack([front.images,side.images],axis=1)), images=gpu(F.normalize(
        torch.from_numpy(0.5*front.images+0.5*side.images),dim=1).numpy()), texts=gpu(front.texts),
        teacher=gpu(load_report_features(CFG,split)), labels=gpu(labels.astype(np.int64)))
    return rows,data


def take(rows,bank,ids):
    idx = gpu(ids)
    return rows.iloc[ids].reset_index(drop=True),{k:v[idx] for k,v in bank.items()}


def train_folds(rows,bank):
    folds = grouped_folds(rows,bank["labels"])
    previous = read(PRIOR/"protocol.json")
    if previous["manifest"]!=file_hash(CFG.manifest_path):
        raise ValueError("Prior fold weights refer to a different manifest")
    if [rows.uid.iloc[idx].tolist() for _,idx in folds]!=previous["folds"]:
        raise ValueError("Prior fold weights do not align with TRAIN folds")
    return folds


def fold_weight(number):
    path = PRIOR/"shared_trajectories"/f"fold{number}_42.pt"
    pack = torch.load(path,map_location="cuda",weights_only=True)
    w = pack[950]["w.weight"]
    if tuple(w.shape)!=(512,512) or not bool(torch.isfinite(w).all()):
        raise ValueError("Unexpected fold adapter")
    return w


def final_weight():
    path = final_model_info()["checkpoint"]
    return torch.load(path,map_location="cuda",weights_only=True)["state_dict"]["adapter.projection.weight"]


@torch.inference_mode()
def similarity(weight,queries,gallery):
    q = F.normalize(F.linear(queries["images"],weight),dim=-1)
    return (q@gallery["texts"].T).cpu().numpy()


def top_order(scores,env,mask=True):
    perm = env["perm"]
    permuted = scores[:,perm]
    if mask:
        permuted = np.where(env["allowed"],permuted,-np.inf)
    return perm[np.argsort(-permuted,axis=1,kind="stable")]


def top5_metrics(order,labels,groups):
    q = labels==1
    picks = labels[order[:,:5]]
    covered = q & (picks==1).any(1)
    # Evaluation counts explicit disagreements against each known reference state.
    reversals = ((q[:,None,:] & (picks==2)) | ((labels==2)[:,None,:] & (picks==1))).sum()
    diversity = np.mean([len(set(groups[row])) for row in order[:,:5]])
    return dict(positive_coverage5=covered.sum()/max(q.sum(),1), any_reversal5=reversals/
                (5*max(np.isin(labels,[1,2]).sum(),1)), distinct_reports5=diversity)


def fold_baseline_ids():
    return {str(i):file_hash(PRIOR/"shared_trajectories"/f"fold{i}_42.pt") for i in (1,2,3)}
