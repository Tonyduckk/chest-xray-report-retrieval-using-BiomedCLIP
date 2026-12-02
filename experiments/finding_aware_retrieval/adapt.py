"""Train W with candidate-level positive preservation and batch repetition losses."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from common import (CFG, RUN, LABELS, evaluate, final_model_info, final_weight, file_hash,
                    fold_baseline_ids, fold_weight, initialize, load_split, read, save_table,
                    seal, setup, similarity, take, targets, train_folds)

SEEDS = (42,43,44,45)
STEPS = (125,350,750)
SETTINGS = {
    "continuation": [(0.,0.)],
    "positive_reward": [(0.16,0.),(0.42,0.)],
    "repetition_loss": [(0.,0.22),(0.,0.75)],
    "joint_loss": [(0.16,0.22),(0.42,0.22),(0.42,0.75)],
}


def training_problem(rows, bank):
    unique,allowed,q,_,_ = targets(bank,rows,{})
    p,n = (bank["labels"].eq(code).float() for code in (1,2))
    positive = p @ (p[unique]-1.5*n[unique]).T / p.sum(1,keepdim=True).clamp_min(1)
    negative = n @ (n[unique]-1.5*p[unique]).T / n.sum(1,keepdim=True).clamp_min(1)
    return bank["images"], bank["texts"][unique], allowed, q, positive+0.25*negative


def train(start, problem, reward_weight, repeat_weight, seed, steps):
    images,text,allowed,q,reward = problem
    w = nn.Parameter(start.detach().clone())
    optimizer = torch.optim.AdamW([w],lr=2.5e-5,weight_decay=5.123065034532936e-05,fused=True)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    batches = iter(())
    saved = {}
    for step in range(1,max(steps)+1):
        batch = next(batches,None)
        if batch is None:
            batches = iter(torch.randperm(len(images),device="cuda",generator=rng).split(64))
            batch = next(batches)
        optimizer.zero_grad(set_to_none=True)
        scores = F.normalize(F.linear(images[batch],w),dim=-1) @ text.T
        scores = scores.masked_fill(~allowed[batch],-torch.inf)
        ce = -((scores/0.07).log_softmax(1).masked_fill(~allowed[batch],0)*q[batch]).sum(1).mean()
        loss = ce
        if reward_weight or repeat_weight:
            top = scores.detach().topk(32,dim=1).indices
            probability = (scores.gather(1,top)/0.028).softmax(1)
            if reward_weight:
                matched = reward[batch].gather(1,top)
                loss = loss - reward_weight*(probability*matched).sum(1).mean()
            if repeat_weight and len(batch)>1:
                totals = torch.zeros(scores.shape[1],device=w.device).scatter_add(
                    0,top.flatten(),probability.flatten())
                cross_query = (totals.square().sum()-probability.square().sum())/(len(batch)*(len(batch)-1))
                loss = loss + repeat_weight*cross_query
        loss.backward()
        optimizer.step()
        if step in steps:
            if not bool(torch.isfinite(w).all()):
                raise FloatingPointError("Nonfinite weight in objective sweep")
            saved[step] = w.detach().clone()
    return saved


def search_and_fit():
    initialize()
    rows,bank = load_split("train")
    folds = train_folds(rows,bank)
    out = RUN/"adapt"
    out.mkdir(parents=True,exist_ok=True)
    seal(out/"protocol.json",dict(source=file_hash(Path(__file__)),manifest=file_hash(CFG.manifest_path),
         labels=file_hash(LABELS),fold_weights=fold_baseline_ids(),starting_weight=final_model_info()["checkpoint_sha256"],
         settings={k:[list(z) for z in v] for k,v in SETTINGS.items()},seeds=list(SEEDS),steps=list(STEPS),
         selection="Maximize clinical agreement among settings preserving both reversal rates within 1.5 points "
                   "of the fold anchor; fall back to highest clinical if none meet. Repeat tie: lower concentration.",
         test_access=False))
    entries = []
    for number,(train_ids,val_ids) in enumerate(folds,1):
        path = out/f"fold{number}.csv"
        if path.exists():
            entries.append(pd.read_csv(path))
            continue
        tr,x = take(rows,bank,train_ids)
        vr,y = take(rows,bank,val_ids)
        env = setup(vr,y)
        problem = training_problem(tr,x)
        start = fold_weight(number)
        there = [dict(fold=number,family="anchor",reward=0.0,repeat=0.0,step=0,
                      **evaluate(similarity(start,y,y),env))]
        for family,options in SETTINGS.items():
            for rw,dw in options:
                for step,w in train(start,problem,rw,dw,42,STEPS).items():
                    there.append(dict(fold=number,family=family,reward=rw,repeat=dw,step=step,
                                      **evaluate(similarity(w,y,y),env)))
        frame = pd.DataFrame(there)
        save_table(frame,path)
        entries.append(frame)
        print(f"Adapter objective TRAIN fold {number}: {len(frame)} comparisons",flush=True)
    folds_table = pd.concat(entries,ignore_index=True)
    save_table(folds_table,out/"inner_folds.csv")
    avg = folds_table.groupby(["family","reward","repeat","step"],as_index=False).mean(numeric_only=True)
    anchor = avg.loc[avg.family.eq("anchor")].iloc[0]
    avg["within_limits"] = (avg.pos_flip.le(anchor.pos_flip+0.015)&avg.neg_flip.le(anchor.neg_flip+0.015))
    selected = avg.loc[avg.family.isin(SETTINGS)].sort_values(
        ["within_limits","clinical","concentration","step"],ascending=[False,False,True,True],kind="stable"
    ).drop_duplicates("family")
    specs = {r.family:dict(reward=r.reward,repeat=r.repeat,step=r.step) for r in selected.itertuples()}
    lock = out/"selection.json"
    seal(lock,dict(protocol_sha256=file_hash(out/"protocol.json"),specs=specs))
    save_table(avg,out/"inner_means.csv")
    start = final_weight()
    problem = training_problem(rows,bank)
    steps = tuple(sorted({s["step"] for s in specs.values()}))
    # Save the original-loss continuation at the same steps as every candidate.
    checkpoints = []
    for family,s in specs.items():
        for seed in SEEDS:
            for step,w in train(start,problem,s["reward"],s["repeat"],seed,steps if family=="continuation"
                                else (s["step"],)).items():
                path = out/f"{family}_{step}_{seed}.pt"
                pending = path.with_suffix(".tmp")
                torch.save(dict(weight=w.cpu(),family=family,step=step,seed=seed,
                                selection_sha256=file_hash(lock)),pending)
                pending.replace(path)
                checkpoints.append(path)
        print(f"Full TRAIN objective: {family}, selected step {s['step']}",flush=True)
    seal(out/"complete.json",dict(selection_sha256=file_hash(lock),
        files={p.name:file_hash(p) for p in checkpoints}))


if __name__=="__main__":
    search_and_fit()
