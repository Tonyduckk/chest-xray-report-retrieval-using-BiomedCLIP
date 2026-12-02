"""Verified study, report, and graph inputs for local evidence experiments."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import torch
from torch.nn import functional as F
from retrieval.config import Config
from retrieval.features import load_features
from retrieval.final_model import final_model_info
from retrieval.report_evaluation import _load_labels
from retrieval.semantic import load_report_features
from retrieval.utils import file_hash

CFG = Config()
RUN = CFG.output_dir/"runs/local_evidence_20261201"
PRIOR = CFG.output_dir/"runs/biomedclip_followup_20261122"
TRAIN_LABELS = ROOT/("history/2026-11-09_before_D_semantic/artifacts/outputs/dual_view_retrieval/"
                     "runs/adaptation_v4_20261107/train_clinical_labels.npz")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path,rec):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding="utf8")
    tmp.replace(path)


def seal(path,rec):
    if path.exists():
        if read(path)!=rec:
            raise ValueError(f"Protocol changed at {path}")
    else:
        write(path,rec)


def save_table(frame,path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp,index=False)
    tmp.replace(path)


def init():
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def core(split):
    if split not in ("train","val"):
        raise ValueError("Use the TRAIN or VAL source")
    front = load_features(replace(CFG,view="frontal"),split)
    side = load_features(replace(CFG,view="lateral"),split)
    rows = front.rows
    if not rows.uid.equals(side.rows.uid):
        raise ValueError("Misaligned views")
    if split=="train":
        with np.load(TRAIN_LABELS,allow_pickle=False) as a:
            if a["uids"].tolist()!=rows.uid.tolist() or a["reports"].tolist()!=rows.report.tolist():
                raise ValueError("Mismatched TRAIN labels")
            labels = a["labels"][:,:13]
    else:
        labels = _load_labels(CFG.run_dir/"val/chexbert_pairs.csv",rows)[:,:13]
    views = np.stack([front.images,side.images],axis=1)
    return rows,dict(views=views,text=front.texts,teacher=load_report_features(CFG,split),labels=labels.astype(int))


def graph_bank(rows,split):
    if split=="train":
        root = CFG.output_dir/"runs/radgraph_guided_20261125"
        payload,marker = root/"train_graphs.json",root/"train_graphs.complete.json"
        ordered = read(payload)
        metadata = read(marker)
        uids,hashes = ordered["uids"],ordered["report_hashes"]
    elif split=="val":
        root = CFG.output_dir/"report_features/radgraph_xl_v4"
        payload,marker = root/"val.annotations.json",root/"val.complete.json"
        ordered = read(payload)
        metadata = read(marker)
        uids,hashes = (ordered["identity"][key] for key in ("uids","report_hashes"))
    else:
        raise ValueError("TRAIN/VAL graph cache required")
    truth = [sha256(t.encode("utf8")).hexdigest() for t in rows.report]
    if (file_hash(payload)!=metadata["annotation_sha256"] or uids!=rows.uid.tolist() or hashes!=truth):
        raise ValueError("RadGraph and gallery are misaligned")
    return [ordered["annotations"][key] for key in truth]


def atom_set(g):
    return {(e["tokens"],e["label"],bool(e["relations"])) for e in g["entities"].values()}


def graph_rewards(graphs):
    vocabulary,indices,starts = {},[],[0]
    for graph in graphs:
        indices.extend(vocabulary.setdefault(a,len(vocabulary)) for a in sorted(atom_set(graph)))
        starts.append(len(indices))
    signature = csr_matrix((np.ones(len(indices),np.float32),indices,starts),
                           shape=(len(graphs),len(vocabulary)))
    overlap = (signature@signature.T).toarray()
    denominator = np.diff(starts)
    denominator = denominator[:,None]+denominator[None,:]
    return np.divide(2*overlap,denominator,out=np.zeros_like(overlap),where=denominator>0)


def train_folds(rows):
    protocol = read(PRIOR/"protocol.json")
    if protocol["manifest"]!=file_hash(CFG.manifest_path):
        raise ValueError("TRAIN fold identity changed")
    for held in protocol["folds"]:
        valid = rows.index[rows.uid.isin(held)].to_numpy()
        train = rows.index[~rows.uid.isin(held)].to_numpy()
        if rows.uid.iloc[valid].tolist()!=held:
            raise ValueError("Misaligned TRAIN fold IDs")
        for name in ("group_id","report_group"):
            if set(rows.iloc[valid][name])&set(rows.iloc[train][name]):
                raise ValueError(f"Leaked groups through {name}")
        yield train,valid


def base_weight(fold=None,device="cuda"):
    if fold is None:
        info = final_model_info()
        frozen = torch.load(info["checkpoint"],map_location=device,weights_only=True)
        return frozen["state_dict"]["adapter.projection.weight"]
    path = PRIOR/"shared_trajectories"/f"fold{fold}_42.pt"
    return torch.load(path,map_location=device,weights_only=True)[950]["w.weight"]


@torch.inference_mode()
def score(weight,views,text):
    x = torch.as_tensor(views,device=weight.device)
    y = torch.as_tensor(text,device=weight.device)
    return (F.normalize(F.linear(F.normalize(x.mean(1),dim=1),weight),dim=1)@y.T).cpu().numpy()


def eligible(a,b):
    return ((a.group_id.to_numpy()[:,None]!=b.group_id.to_numpy())&
            (a.report_group.to_numpy()[:,None]!=b.report_group.to_numpy()))


def shortlist(scores,allowed,k,seed=2026):
    order = np.random.default_rng(seed).permutation(scores.shape[1])
    return order[np.argsort(-np.where(allowed[:,order],scores[:,order],-np.inf),axis=1,kind="stable")[:,:k]]


def stats(top,rows,labels,reward,teacher):
    n = len(top)
    real = labels[top]
    p,neg = labels==1,labels==2
    events = np.stack((p.sum(1),neg.sum(1),(p&(real==1)).sum(1),(neg&(real==2)).sum(1),
                       (p&(real==2)).sum(1),(neg&(real==1)).sum(1)),axis=1)
    pn,nn,pk,nk,pf,nf = events.sum(0)
    sem = np.einsum("ij,ij->i",teacher,teacher[top]).clip(-1,1)
    rad = reward[np.arange(n),top]
    pairs = pd.DataFrame(dict(query_uid=rows.uid,top1_uid=rows.uid.iloc[top].to_numpy(),
                         reference_report=rows.report,retrieved_report=rows.report.iloc[top].to_numpy()))
    return dict(clinical=0.5*((pk-pf)/pn+(nk-nf)/nn),pos_keep=pk/pn,neg_keep=nk/nn,
                pos_flip=pf/pn,neg_flip=nf/nn,concentration=np.bincount(top).max()/n,
                radgraph_er=float(rad.mean()),teacher=float(sem.mean())),pairs,events,rad
