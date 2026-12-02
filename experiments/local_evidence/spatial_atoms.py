"""Learn report graph facts by pooling image regions separately for each fact."""
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from atom_experiment import clinical_evidence, pick_top
from data import (CFG,RUN,base_weight,core,eligible,file_hash,graph_bank,graph_rewards,init,read,
                  save_table,score,seal,shortlist,stats,train_folds)
from graph_atoms import _incidence, fit_atoms
from regional import local_features

STEPS = (100,350,850)
REGIMES = ((0.0,0.12),(0.15,0.12),(0.0,0.22))
GRID = tuple(product((0.08,0.18,0.32),(0.045,0.085),(20,60,140),("expected","mixed")))


class FactEvidence(nn.Module):
    def __init__(self,size,temperature,prior):
        super().__init__()
        self.temperature = temperature
        self.image = nn.Linear(1024,96,bias=False)
        self.region = nn.Linear(512,96,bias=False)
        self.global_head = nn.Linear(96,size)
        self.region_head = nn.Linear(96,size,bias=False)
        nn.init.zeros_(self.global_head.weight)
        nn.init.zeros_(self.global_head.bias)
        nn.init.zeros_(self.region_head.weight)
        self.register_buffer("prior",torch.logit(prior.clamp(0.002,0.998)))

    def forward(self,views,regions):
        gl = self.global_head(F.gelu(self.image(views.flatten(1)*5)))
        region = self.region_head(F.gelu(self.region(regions.flatten(1,2).float()*5)))
        pool = self.temperature*((region/self.temperature).logsumexp(dim=1)-np.log(region.shape[1]))
        return self.prior+gl+pool


def fit(a,regions,y,regime,epochs,seed):
    torch.manual_seed(seed)
    x = torch.as_tensor(a["views"],device="cuda")
    targets = torch.as_tensor(y,device="cuda")
    rarity,temp = regime
    prior = targets.mean(0).clamp(0.002,0.998)
    head = FactEvidence(y.shape[1],temp,prior).cuda()
    weights = prior.pow(-rarity)
    weights /= weights.mean()
    opt = torch.optim.AdamW(head.parameters(),lr=0.001,weight_decay=0.015,fused=True)
    rng = torch.Generator(device="cuda").manual_seed(seed)
    batches = iter(())
    for step in range(1,max(epochs)+1):
        ids = next(batches,None)
        if ids is None:
            batches = iter(torch.randperm(len(x),device="cuda",generator=rng).split(40))
            ids = next(batches)
        opt.zero_grad(set_to_none=True)
        logits = head(x[ids],regions[ids])
        loss = (F.binary_cross_entropy_with_logits(logits,targets[ids],reduction="none")*weights).mean()
        loss.backward()
        opt.step()
        if step in epochs:
            if not bool(torch.isfinite(loss)):
                raise ValueError("Fact prediction became nonfinite")
            yield step,head


@torch.inference_mode()
def predict(head,b,regions):
    x = torch.as_tensor(b["views"],device="cuda")
    return torch.cat([head(u,v).sigmoid().cpu() for u,v in zip(x.split(64),regions.split(64),strict=True)]).numpy()


def rewards(pred,model,b,dest):
    matrix,n = _incidence(dest,model.atom_index)
    _,size = model.predict(b["views"])
    denom = size[:,None]+n[None,:]
    # The mixed score keeps the image-conditioned increment and 30% of the common prior.
    values = {}
    for mode,prob in (("expected",pred),("mixed",pred-0.70*model.prior)):
        sums = (matrix@prob.T).T
        values[mode] = np.divide(2*sums,denom,out=np.zeros_like(sums),where=denom>0)
    return values


def evaluate_partition(a,b,ar,br,graphs_a,graphs_b,local_a,local_b,reference,base,out,seed,spec=None):
    probe = fit_atoms(a["views"],graphs_a,feature="concat",regularization=0.35,min_count=5)
    labels = _incidence(graphs_a,probe.atom_index)[0].toarray()
    clinical,finder = clinical_evidence(a,b)
    order = shortlist(base,eligible(br,br),140)
    baseline = stats(order[:,0],br,b["labels"],reference,b["teacher"])[0]
    settings = range(len(REGIMES)) if spec is None else (spec["regime"],)
    result = [dict(regime=-1,step=0,setting=-1,**baseline)]
    for i in settings:
        steps = STEPS if spec is None else (spec["step"],)
        for step,head in fit(a,local_a,labels,REGIMES[i],steps,seed):
            estimated = rewards(predict(head,b,local_b),probe,b,graphs_b)
            for index in range(len(GRID)) if spec is None else (spec["setting"],):
                weight,cw,k,mode = GRID[index]
                setting = dict(weight=weight,clinical_weight=cw,k=k)
                top = pick_top(setting,order,base,estimated[mode],clinical)
                result_values,pairs,_,_ = stats(top,br,b["labels"],reference,b["teacher"])
                result.append(dict(regime=i,step=step,setting=index,**result_values))
                if spec is not None:
                    save_table(pairs,out/f"seed{seed}_val_pairs.csv")
                    torch.save(dict(state=head.state_dict(),atom_model=asdict(probe),seed=seed,
                                    spec=spec,clinical_config=dict(method="logistic",feature="concat",regularization=1.0)),
                               out/f"seed{seed}.pt")
    return pd.DataFrame(result)


def run():
    init()
    folder = RUN/"spatial_atoms"
    folder.mkdir(exist_ok=True)
    rows,bank = core("train")
    graphs = graph_bank(rows,"train")
    rg = graph_rewards(graphs)
    loc = local_features(rows,"train",bank)["regions"]
    seal(folder/"protocol.json",dict(manifest=file_hash(CFG.manifest_path),local=file_hash(RUN/"features/train.npz"),
        steps=list(STEPS),regimes=[list(x) for x in REGIMES],grid=[list(x) for x in GRID],
        source={p:file_hash(Path(__file__).with_name(p)) for p in ("spatial_atoms.py","atom_experiment.py","graph_atoms.py","data.py")},
        selector="Best minimum normalized gain in clinical and graph scores over three TRAIN folds, no VAL setting search."))
    records = []
    for fold,(tr,va) in enumerate(train_folds(rows),1):
        path = folder/f"fold{fold}.csv"
        if path.exists():
            records.append(pd.read_csv(path))
            continue
        a,b = ({k:v[ix] for k,v in bank.items()} for ix in (tr,va))
        ar,br = rows.iloc[tr].reset_index(drop=True),rows.iloc[va].reset_index(drop=True)
        ga,gb = ([graphs[j] for j in ix] for ix in (tr,va))
        scores = score(base_weight(fold),b["views"],b["text"])
        result = evaluate_partition(a,b,ar,br,ga,gb,loc[tr],loc[va],rg[np.ix_(va,va)],scores,folder,42)
        result["fold"] = fold
        records.append(result)
        save_table(result,path)
        print(f"Spatial graph TRAIN fold {fold}: {len(result)} settings and checkpoints",flush=True)
    all_rows = pd.concat(records,ignore_index=True)
    save_table(all_rows,folder/"inner_folds.csv")
    means = all_rows.groupby(["regime","step","setting"],as_index=False).mean(numeric_only=True)
    base = means[means.step.eq(0)].iloc[0]
    means["balance"] = np.minimum((means.clinical-base.clinical)/0.045,(means.radgraph_er-base.radgraph_er)/0.04)
    chosen = means[means.step.gt(0)].sort_values(["balance","clinical","radgraph_er"],ascending=False).iloc[0]
    spec = {k:int(chosen[k]) for k in ("regime","step","setting")}
    seal(folder/"selection.json",dict(spec=spec,protocol_sha256=file_hash(folder/"protocol.json")))
    save_table(means,folder/"inner_means.csv")
    val,v = core("val")
    lv = local_features(val,"val",v)["regions"]
    vg = graph_bank(val,"val")
    baseline = score(base_weight(),v["views"],v["text"])
    result = []
    for seed in (42,43,44):
        table = evaluate_partition(bank,v,rows,val,graphs,vg,loc,lv,graph_rewards(vg),
                                   baseline,folder,seed,spec)
        table["seed"] = seed
        result.append(table)
    output = pd.concat(result,ignore_index=True)
    save_table(output,folder/"val.csv")
    print(output.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
