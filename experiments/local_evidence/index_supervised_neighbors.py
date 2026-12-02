"""Use TRAIN report-index tags as auxiliary supervision for the BiomedCLIP image metric."""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  save_table, score, seal, shortlist, stats, train_folds)
from neighbor_reports import clinical_reward, unit
from supervised_neighbors import neighbor_mass, polarity_target
from utility_calibration import exclude_overlaps


OUT = RUN / "index_supervised_neighbors"
PROBLEMS = CFG.data_dir / "indiana_reports.csv"
WEIGHTS = (0., .20, .60, 1.00)
STEPS = (90,240)
SEEDS = (42,43,137)
RANKING = ((.21,65,0.),(.26,115,0.),(.31,115,0.),(.35,115,0.),(.26,115,.12),(.35,115,.12))


def index_terms(train_uids):
    data = pd.read_csv(PROBLEMS,usecols=["uid","Problems"],dtype=str,keep_default_na=False)
    source = data[data.uid.isin(train_uids)].drop_duplicates()
    if source.uid.duplicated().any():
        raise ValueError("Index contains duplicated studies with inconsistent tags")
    by_uid = source.set_index("uid").Problems.to_dict()
    terms = [set(v.strip().casefold() for v in by_uid.get(uid,"").split(";") if v.strip()) for uid in train_uids]
    return terms


def tag_matrix(terms):
    counts = Counter(k for row in terms for k in row)
    vocabulary = sorted(k for k,n in counts.items() if n>=12)
    return np.asarray([[k in row for k in vocabulary] for row in terms],dtype=np.float32),vocabulary


class AuxiliaryMetric(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.feature = nn.Linear(192,96,bias=False)
        self.metadata = nn.Linear(96,count)

    def forward(self, views):
        return F.normalize(self.feature(views),dim=-1)


def train_metric(a, b, a_labels, tags, allowed, graph, weight, seed, checkpoints):
    samples = np.flatnonzero(tags.any(1))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = AuxiliaryMetric(tags.shape[1]).cuda()
    x,y = a.cuda(),b.cuda()
    targets = torch.from_numpy(polarity_target(a_labels)+1.4*graph).cuda()
    available = torch.from_numpy(allowed).cuda()
    observed = torch.from_numpy(tags).cuda()
    prior = observed.mean(0).clamp(.006,.994)
    class_scale = prior.pow(-.27)
    class_scale /= class_scale.mean()
    opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.022,fused=True)
    has_positive = (a_labels==1).any(1)
    groups = [np.flatnonzero(has_positive==flag) for flag in (True,False)]
    for step in range(1,max(checkpoints)+1):
        ix = np.concatenate([rng.choice(pool,size=40,replace=True) for pool in groups])
        bank = rng.choice(len(x),size=min(384,len(x)),replace=False)
        mask = available[ix[:,None],bank]
        target = (targets[ix[:,None],bank]/.23).masked_fill(~mask,-1e4).softmax(1)
        predicted = (model(x[ix]) @ model(x[bank]).T / .095).masked_fill(~mask,-1e4).log_softmax(1)
        loss = -(target*predicted).sum(1).mean()
        if weight:
            selected = rng.choice(samples,size=112,replace=len(samples)<112)
            annotation = model.metadata(model(x[selected])*6)+prior.logit()
            aux = (F.binary_cross_entropy_with_logits(annotation,observed[selected],reduction="none")
                   *class_scale).mean()
            loss=loss+weight*aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),3)
        opt.step()
        if step in checkpoints:
            if not torch.isfinite(loss.detach()):
                raise ValueError("Nonfinite supervised image metric loss")
            with torch.inference_mode():
                sim=(model(y)@model(x).T).cpu().numpy()
            yield step,sim,{k:v.cpu() for k,v in model.state_dict().items()}


def rank(sim, gr, cl, cos, allow, config):
    w,k,base=config
    values=neighbor_mass(sim,k,.085)@(gr+w*cl)+base*cos
    return shortlist(values,allow,1)[:,0]


def evaluate(a,b,ar,br,ga,gb,terms,cos,selected=None):
    n=len(ar)
    graph=graph_rewards(ga+gb)
    try_graph, er = graph[:n,n:],graph[n:,n:]
    clinic=clinical_reward(a["labels"],b["labels"])
    allowed=eligible(br,br)
    initial=stats(shortlist(cos,allowed,1)[:,0],br,b["labels"],er,b["teacher"])[0]
    rows=[dict(method="Final_D",weight=-1,step=0,config=-1,seed=-1,**initial)]
    va,vb=[v["views"].reshape(len(v["views"]),-1) for v in (a,b)]
    with threadpool_limits(limits=2):
        projection=PCA(n_components=192,svd_solver="randomized",random_state=42).fit(va)
        x,y=[torch.from_numpy(unit(projection.transform(f))) for f in (va,vb)]
    tags,vocab=tag_matrix(terms)
    eligible_pairs=eligible(ar,ar)
    setting_ids=range(len(WEIGHTS)) if selected is None else selected.keys()
    for i in setting_ids:
        stamps=STEPS if selected is None else (selected[i]["step"],)
        options=range(len(RANKING)) if selected is None else (selected[i]["config"],)
        seeds=(42,) if selected is None else SEEDS
        record=[]
        for seed in seeds:
            for step,sim,weights in train_metric(x,y,a["labels"],tags,eligible_pairs,graph[:n,:n],WEIGHTS[i],seed,stamps):
                for j in options:
                    top=rank(sim,try_graph,clinic,cos,allowed,RANKING[j])
                    values=stats(top,br,b["labels"],er,b["teacher"])[0]
                    rows.append(dict(method="label_index" if i else "paired_control",weight=i,step=step,
                                     config=j,seed=seed,**values))
                if selected is not None:
                    record.append(sim)
                    torch.save(dict(state=weights,pca=torch.from_numpy(projection.components_),
                                    mean=torch.from_numpy(projection.mean_),vocabulary=vocab),
                               OUT/f"metric_{i}_{seed}.pt")
        if selected is not None:
            top=rank(np.mean(record,axis=0),try_graph,clinic,cos,allowed,RANKING[j])
            values,pairs,_,_=stats(top,br,b["labels"],er,b["teacher"])
            name="label_index" if i else "paired_control"
            save_table(pairs,OUT/f"{name}_val_pairs.csv")
            rows.append(dict(method=name,weight=i,step=step,config=j,seed=-1,**values))
    return pd.DataFrame(rows)


def run():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    seal(OUT/"protocol.json",{
        "manifest":file_hash(CFG.manifest_path),"train_annotation_source":file_hash(PROBLEMS),
        "source":{p:file_hash(Path(__file__).with_name(p)) for p in ("index_supervised_neighbors.py",
                 "data.py","supervised_neighbors.py","neighbor_reports.py")},
        "aux_weights":list(WEIGHTS),"steps":list(STEPS),"seeds":list(SEEDS),"ranking":[list(x) for x in RANKING],
        "scope":"Only TRAIN Problems index tags as an auxiliary objective. Tags are not a clinical gold standard "
                "and are unavailable to retrieval at validation or TEST. Rank uses the original report-based targets.",
        "selection":"Fix matched control and best auxiliary regime on grouped TRAIN folds using the smaller "
                    "target margin. Track concentration and positive preservation. Three fixed seeds averaged.",
    })
    tr,train=core("train")
    g=graph_bank(tr,"train")
    terms=index_terms(tr.uid.tolist())
    def take(ix):
        return {k:v[ix] for k,v in train.items()}
    folds=[]
    for fold,(a,b) in enumerate(train_folds(tr),1):
        a=a[exclude_overlaps(tr.iloc[a],tr.iloc[b])]
        ba,bb=take(a),take(b)
        base=score(base_weight(fold,device="cpu"),bb["views"],bb["text"])
        df=evaluate(ba,bb,tr.iloc[a],tr.iloc[b],[g[i] for i in a],[g[i] for i in b],[terms[i] for i in a],base)
        df["fold"]=fold
        save_table(df,OUT/f"fold{fold}.csv")
        folds.append(df)
        print(f"Metadata auxiliary TRAIN fold {fold}: {len(df)-1} evaluations",flush=True)
    mean=pd.concat(folds).groupby(["weight","step","config"],as_index=False).mean(numeric_only=True)
    original=mean[mean.weight.eq(-1)].iloc[0]
    mean["score"]=(np.minimum((mean.clinical-.50)/.045,(mean.radgraph_er-.35)/.04)
                   -.6*np.maximum(mean.concentration-.35,0)-1.5*np.maximum(original.pos_keep-mean.pos_keep,0))
    order=mean.sort_values(["score","clinical","radgraph_er"],ascending=False)
    picks=[order[order.weight.eq(0)].iloc[0],order[order.weight.gt(0)].iloc[0]]
    chosen={int(row.weight):{k:int(row[k]) for k in ("step","config")} for row in picks}
    vr,val=core("val")
    vg=graph_bank(vr,"val")
    a=exclude_overlaps(tr,vr)
    seal(OUT/"selection.json",dict(settings={str(k):v for k,v in chosen.items()},
                                   train_uids=tr.uid.iloc[a].tolist(),protocol_sha256=file_hash(OUT/"protocol.json")))
    save_table(mean,OUT/"inner_means.csv")
    base=score(base_weight(device="cpu"),val["views"],val["text"])
    result=evaluate(take(a),val,tr.iloc[a],vr,[g[i] for i in a],vg,[terms[i] for i in a],base,selected=chosen)
    save_table(result,OUT/"val.csv")
    print(result.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
