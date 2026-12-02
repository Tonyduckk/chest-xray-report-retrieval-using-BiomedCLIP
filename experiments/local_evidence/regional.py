"""Fit a region-to-sentence interaction scorer on TRAIN report alternatives."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import (CFG, RUN, core, graph_bank, graph_rewards, train_folds, score, base_weight,
                  eligible, shortlist, stats, init, file_hash, read, save_table, seal)
from model import RegionalEvidence

SETTINGS = (
    dict(rank=64,region_reduction="lse",report_reduction="mean",initial_weight=0.02),
    dict(rank=64,region_reduction="top3",report_reduction="hybrid",initial_weight=0.02),
    dict(rank=128,region_reduction="lse",report_reduction="hybrid",initial_weight=0.02),
    dict(rank=128,region_reduction="max",report_reduction="mean",initial_weight=0.02),
)
STEPS = (0,180,450,900)
STRENGTHS = (0.4,0.8,1.2)


def local_features(rows,name,global_data):
    path = RUN/"features"/f"{name}.npz"
    with np.load(path,allow_pickle=False) as f:
        if f["uids"].tolist()!=rows.uid.tolist():
            raise ValueError("Local cache UIDs are misaligned")
        for key,source in (("global_images","views"),("global_texts","text")):
            if np.min(np.sum(f[key]*global_data[source],axis=-1))<0.9999:
                raise ValueError("Local extraction disagrees with the frozen vectors")
        return {k:torch.as_tensor(f[k],device="cuda") for k in ("regions","sentences","sentence_mask")}


def subset(data,ids):
    return {k:v[ids] for k,v in data.items()}


def training_arrays(rows,d,rg,baseline):
    unique = np.flatnonzero(~rows.report_group.duplicated().to_numpy())
    mask = eligible(rows,rows.iloc[unique])
    p,n = ((d["labels"]==i).astype(np.float32) for i in (1,2))
    pos = p @ (p[unique]-1.25*n[unique]).T / p.sum(1,keepdims=True).clip(1)
    neg = n @ (n[unique]-1.25*p[unique]).T / n.sum(1,keepdims=True).clip(1)
    semantics = d["teacher"]@d["teacher"][unique].T
    utility = semantics*0.55 + 0.32*pos + 0.24*neg + 0.75*rg[:,unique]
    hard = shortlist(baseline[:,unique],mask,27)
    valid_elsewhere = mask.copy()
    np.put_along_axis(valid_elsewhere,hard,False,axis=1)
    better = shortlist(utility,valid_elsewhere,9)
    cand = np.concatenate((hard,better),axis=1)
    target = np.take_along_axis(utility,cand,axis=1)
    cols = unique[cand]
    prior = np.take_along_axis(baseline,cols,axis=1)
    return tuple(torch.as_tensor(x,device="cuda") for x in (cols,target,prior))


def fit(spec,local,train,seed,steps):
    torch.manual_seed(seed)
    head = RegionalEvidence(**spec).cuda()
    optimizer = torch.optim.AdamW(head.parameters(),lr=0.00045,weight_decay=0.003,fused=True)
    indices,target,prior = train
    q = (target/0.10).softmax(1)
    base_logits = prior/0.045
    rng = torch.Generator(device="cuda").manual_seed(seed)
    batches = iter(())
    if 0 in steps:
        yield 0,head
    for step in range(1,max(steps)+1):
        batch = next(batches,None)
        if batch is None:
            batches = iter(torch.randperm(len(indices),device="cuda",generator=rng).split(24))
            batch = next(batches)
        optimizer.zero_grad(set_to_none=True)
        local_score = head.score_bank(local["regions"][batch],local["sentences"],
                                      local["sentence_mask"],indices[batch])
        logits = base_logits[batch]+local_score/0.045
        loss = -(q[batch]*logits.log_softmax(1)).sum(1).mean()
        loss.backward()
        optimizer.step()
        if step in steps:
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite region objective")
            yield step,head


@torch.inference_mode()
def local_score(head,local,indices):
    whole = torch.as_tensor(indices,device="cuda")
    output = []
    head.eval()
    for a,b in zip(local["regions"].split(12),whole.split(12),strict=True):
        output.append(head.score_bank(a,local["sentences"],local["sentence_mask"],b).cpu().numpy())
    head.train()
    return np.concatenate(output)


def top_for(base,cands,correction,scale,k):
    positions = np.arange(len(base))[:,None]
    values = base[positions,cands[:,:k]]+scale*correction[:,:k]
    return cands[np.arange(len(cands)),values.argmax(1)]


def search():
    init()
    folder = RUN/"region"
    folder.mkdir(parents=True,exist_ok=True)
    rows,d = core("train")
    local = local_features(rows,"train",d)
    rg = graph_rewards(graph_bank(rows,"train"))
    seal(folder/"protocol.json",dict(manifest=file_hash(CFG.manifest_path),settings=list(SETTINGS),
         source={p:file_hash(Path(__file__).with_name(p)) for p in ("data.py","regional.py","model.py")},
         local_cache=file_hash(RUN/"features/train.npz"),steps=list(STEPS),strengths=list(STRENGTHS),
         selection="Maximize the smaller of the normalized gains in clinical agreement and RadGraph ER across TRAIN folds.",
         original_checkpoint=base_weight().shape[0]))
    records = []
    for number,(tr,va) in enumerate(train_folds(rows),1):
        path = folder/f"fold{number}.csv"
        if path.exists():
            records.append(pd.read_csv(path))
            continue
        train_rows,valid_rows = rows.iloc[tr].reset_index(drop=True),rows.iloc[va].reset_index(drop=True)
        a,b = subset(d,tr),subset(d,va)
        lt,lv = subset(local,tr),subset(local,va)
        w = base_weight(number)
        train = training_arrays(train_rows,a,rg[np.ix_(tr,tr)],score(w,a["views"],a["text"]))
        val_score = score(w,b["views"],b["text"])
        candidates = shortlist(val_score,eligible(valid_rows,valid_rows),60)
        reference = rg[np.ix_(va,va)]
        def check(i,step,w,k,top):
            result,_,_,_ = stats(top,valid_rows,b["labels"],reference,b["teacher"])
            return dict(fold=number,config=i,step=step,strength=w,k=k,**result)
        log = [check(-1,0,0.,0,candidates[:,0])]
        for i,s in enumerate(SETTINGS):
            for step,head in fit(s,lt,train,42,STEPS):
                corr = local_score(head,lv,candidates)
                for weight in STRENGTHS:
                    for k in (20,60):
                        log.append(check(i,step,weight,k,top_for(val_score,candidates,corr,weight,k)))
            print(f"Regional TRAIN fold {number}: finished configuration {i+1}/{len(SETTINGS)}",flush=True)
        frame = pd.DataFrame(log)
        save_table(frame,path)
        records.append(frame)
    group = ["config","step","strength","k"]
    result = pd.concat(records,ignore_index=True)
    save_table(result,folder/"inner_folds.csv")
    means = result.groupby(group,as_index=False).mean(numeric_only=True)
    base = means[means.config.eq(-1)].iloc[0]
    means["balance"] = np.minimum((means.clinical-base.clinical)/0.045,(means.radgraph_er-base.radgraph_er)/0.04)
    options = means[means.config.ge(0)].sort_values(["balance","clinical","radgraph_er"],ascending=False)
    learned = options[options.step.gt(0)].iloc[0]
    fixed = options[options.step.eq(0)].iloc[0]
    def selected(s):
        return dict(spec=SETTINGS[int(s.config)],step=int(s.step),strength=float(s.strength),k=int(s.k))
    package = {"learned":selected(learned),"untrained":selected(fixed)}
    seal(folder/"selection.json",dict(methods=package,protocol_sha256=file_hash(folder/"protocol.json")))
    save_table(means,folder/"inner_means.csv")
    return package,rows,d,local,rg


def run():
    configs,rows,d,local,rg = search()
    folder = RUN/"region"
    w = base_weight()
    problem = training_arrays(rows,d,rg,score(w,d["views"],d["text"]))
    vr,v = core("val")
    lv = local_features(vr,"val",v)
    graph = graph_rewards(graph_bank(vr,"val"))
    baseline = score(w,v["views"],v["text"])
    candidates = shortlist(baseline,eligible(vr,vr),60)
    outputs = [dict(method="Final_D",seed=42,**stats(candidates[:,0],vr,v["labels"],graph,v["teacher"])[0])]
    for name,s in configs.items():
        for seed in ((42,43,44) if s["step"] else (42,)):
            for _,head in fit(s["spec"],local,problem,seed,(s["step"],)):
                correction = local_score(head,lv,candidates)
                top = top_for(baseline,candidates,correction,s["strength"],s["k"])
                values,pairs,_,_ = stats(top,vr,v["labels"],graph,v["teacher"])
                outputs.append(dict(method=name,seed=seed,**values))
                save_table(pairs,folder/f"{name}_{seed}_pairs.csv")
                torch.save(dict(config=s,state=head.state_dict(),seed=seed),folder/f"{name}_{seed}.pt")
    frame = pd.DataFrame(outputs)
    save_table(frame,folder/"val.csv")
    print(frame.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
