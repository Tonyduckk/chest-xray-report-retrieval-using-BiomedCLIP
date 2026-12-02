"""Test native source crops in a matched frozen-BiomedCLIP image-neighbor metric."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  read, save_table, score, seal, shortlist, stats, train_folds)
from neighbor_reports import clinical_reward, unit
from prepare import REVISION
from supervised_neighbors import neighbor_mass, polarity_target
from utility_calibration import exclude_overlaps


OUT = RUN / "native_multiscale_metric"
INPUT = RUN / "native_crops"
ARCHITECTURES = ("center", "native_full", "native_tiles", "native_side_differences")
STEPS = (90,240)
SEEDS = (42,43,137)
RANKING = tuple(product((.20,.26,.35), (65,115), (.0,.15)))


def load_crops(rows, split):
    filename = INPUT/f"{split}.npz"
    seal_ = read(filename.with_suffix(".json"))
    if (seal_["sha256"]!=file_hash(filename) or seal_["manifest_sha256"]!=file_hash(CFG.manifest_path)
            or seal_["revision"]!=REVISION):
        raise ValueError(f"Invalid native-crop archive for {split}")
    with np.load(filename,allow_pickle=False) as data:
        if data["uids"].tolist()!=rows.uid.tolist():
            raise ValueError(f"Unexpected {split} native-crop study order")
        crops = data["crops"].astype(np.float32)
        if crops.shape!=(len(rows),2,5,512) or not np.isfinite(crops).all():
            raise ValueError(f"Invalid {split} native crops")
        return unit(crops)


def blocks(views, crops, setting):
    original = views.reshape(len(views),-1)
    if setting == "center":
        return original,None
    full = crops[:,:,0]
    if setting=="native_full":
        context = full
    elif setting=="native_tiles":
        context = np.concatenate([full,unit(crops[:,:,1:].mean(axis=2))],axis=-1)
    else:
        tl,tr,bl,br = [crops[:,:,i] for i in range(1,5)]
        horiz = (tl+bl-tr-br)*.5
        vert = (tl+tr-bl-br)*.5
        context = np.concatenate([full,unit((tl+tr+bl+br)*.25),horiz,vert],axis=-1)
    return original,context.reshape(len(context),-1)


def transform(a,b,ca,cb,setting):
    x,xc = blocks(a["views"],ca,setting)
    y,yc = blocks(b["views"],cb,setting)
    g = PCA(n_components=192,svd_solver="randomized",random_state=42).fit(x)
    fitted = {"mean":torch.from_numpy(g.mean_),"pca":torch.from_numpy(g.components_),"setting":setting}
    train,held = unit(g.transform(x)),unit(g.transform(y))
    if xc is not None:
        n = PCA(n_components=112,svd_solver="randomized",random_state=42).fit(xc)
        fitted.update(local_mean=torch.from_numpy(n.mean_),local_pca=torch.from_numpy(n.components_))
        train = np.concatenate([train*.80,unit(n.transform(xc))*.60],axis=1)
        held = np.concatenate([held*.80,unit(n.transform(yc))*.60],axis=1)
    return torch.from_numpy(train).cuda(),torch.from_numpy(held).cuda(),fitted


def encode(model, x):
    return F.normalize(model(x),dim=1)


def fit(train,query,refs,training_labels,legal,seed,stops):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=nn.Linear(train.shape[1],96,bias=False).cuda()
    optim=torch.optim.AdamW(model.parameters(),lr=.0020,weight_decay=.02,fused=True)
    target=torch.from_numpy(polarity_target(training_labels)+1.4*refs).cuda()
    allowed=torch.from_numpy(legal).cuda()
    pos=(training_labels==1).any(axis=1)
    pools=[np.flatnonzero(pos==sign) for sign in (True,False)]
    for step in range(1,max(stops)+1):
        anchor=np.concatenate([rng.choice(k,40,replace=True) for k in pools])
        gallery=rng.choice(len(train),size=min(384,len(train)),replace=False)
        mask=allowed[anchor[:,None],gallery]
        q=(target[anchor[:,None],gallery]/.23).masked_fill(~mask,-1e4).softmax(1)
        raw=encode(model,train[anchor])@encode(model,train[gallery]).T
        loss=-(q*(raw/.095).masked_fill(~mask,-1e4).log_softmax(1)).sum(1).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if step in stops:
            if not torch.isfinite(loss.detach()):
                raise ValueError("Nonfinite native crop metric loss")
            with torch.inference_mode():
                sim=(encode(model,query)@encode(model,train).T).cpu().numpy()
            yield step,sim,model.weight.detach().cpu()


def rank(similarity, pair_graph, pair_clinical, base, allowed, options):
    clinic,k,weight = options
    value = neighbor_mass(similarity,k,.085)@(pair_graph+clinic*pair_clinical) + weight*base
    return shortlist(value,allowed,1)[:,0]


def evaluate(a,b,ar,br,ga,gb,ca,cb,base,selected=None):
    n=len(ar)
    g=graph_rewards(ga+gb)
    allowed,legal=eligible(br,br),eligible(ar,ar)
    clinic=clinical_reward(a["labels"],b["labels"])
    actual=g[n:,n:]
    initial=stats(shortlist(base,allowed,1)[:,0],br,b["labels"],actual,b["teacher"])[0]
    records=[dict(method="Final_D",step=0,option=-1,seed=-1,**initial)]
    methods=ARCHITECTURES if selected is None else selected
    for method in methods:
        with threadpool_limits(limits=3):
            train,query,weights=transform(a,b,ca,cb,method)
        stops=STEPS if selected is None else (selected[method]["step"],)
        options=range(len(RANKING)) if selected is None else (selected[method]["option"],)
        ensemble=[]
        for seed in ((42,) if selected is None else SEEDS):
            for step,sim,head in fit(train,query,g[:n,:n],a["labels"],legal,seed,stops):
                for option in options:
                    top=rank(sim,g[:n,n:],clinic,base,allowed,RANKING[option])
                    result=stats(top,br,b["labels"],actual,b["teacher"])[0]
                    records.append(dict(method=method,step=step,option=option,seed=seed,**result))
                if selected is not None:
                    ensemble.append(sim)
                    torch.save(dict(**weights,head=head),OUT/f"{method}_{seed}.pt")
        if selected is not None:
            top=rank(np.mean(ensemble,axis=0),g[:n,n:],clinic,base,allowed,RANKING[option])
            result,pairs,_,_=stats(top,br,b["labels"],actual,b["teacher"])
            save_table(pairs,OUT/f"{method}_val_pairs.csv")
            records.append(dict(method=method,step=step,option=option,seed=-1,**result))
    return pd.DataFrame(records)


def run():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    seal(OUT/"protocol.json",{
        "manifest":file_hash(CFG.manifest_path),"native_features":{s:file_hash(INPUT/f"{s}.json") for s in ("train","val")},
        "sources":{p:file_hash(Path(__file__).with_name(p)) for p in ("native_multiscale_metric.py","native_crops.py",
                  "data.py","supervised_neighbors.py","neighbor_reports.py")},
        "architectures":list(ARCHITECTURES),"choices":[list(x) for x in RANKING],"steps":list(STEPS),"seeds":list(SEEDS),
        "selection":"Matched image metric, ranking and data selection for all four representations. Select within "
                    "each method on TRAIN folds only. Among VAL methods reaching both thresholds, nominate the "
                    "one with the larger minimum standardized margin, then better positive preservation.",
    })
    tr,a=core("train")
    gt=graph_bank(tr,"train")
    crops=load_crops(tr,"train")
    def take(ix):
        return {k:v[ix] for k,v in a.items()}
    folds=[]
    for fold,(i,j) in enumerate(train_folds(tr),1):
        path=OUT/f"fold{fold}.csv"
        if path.exists():
            folds.append(pd.read_csv(path))
            continue
        i=i[exclude_overlaps(tr.iloc[i],tr.iloc[j])]
        x,y=take(i),take(j)
        base=score(base_weight(fold,device="cpu"),y["views"],y["text"])
        result=evaluate(x,y,tr.iloc[i],tr.iloc[j],[gt[k] for k in i],[gt[k] for k in j],crops[i],crops[j],base)
        result["fold"]=fold
        save_table(result,path)
        folds.append(result)
        print(f"Native images TRAIN fold {fold}: {len(result)-1} settings",flush=True)
    summary=pd.concat(folds).groupby(["method","step","option"],as_index=False).mean(numeric_only=True)
    old=summary[summary.method.eq("Final_D")].iloc[0]
    summary["monitor"]=(np.minimum((summary.clinical-.50)/.045,(summary.radgraph_er-.35)/.04)
                        -.60*np.maximum(summary.concentration-.34,0)-1.35*np.maximum(old.pos_keep-summary.pos_keep,0))
    order=summary.sort_values(["monitor","clinical","radgraph_er"],ascending=False)
    picked={}
    for method in ARCHITECTURES:
        row=order[order.method.eq(method)].iloc[0]
        picked[method]={k:int(row[k]) for k in ("step","option")}
    vr,val=core("val")
    vg=graph_bank(vr,"val")
    keep=exclude_overlaps(tr,vr)
    seal(OUT/"selection.json",dict(config=picked,train_uids=tr.uid.iloc[keep].tolist(),
                                  protocol_sha256=file_hash(OUT/"protocol.json")))
    save_table(summary,OUT/"inner_means.csv")
    base=score(base_weight(device="cpu"),val["views"],val["text"])
    table=evaluate(take(keep),val,tr.iloc[keep],vr,[gt[k] for k in keep],vg,crops[keep],load_crops(vr,"val"),base,picked)
    save_table(table,OUT/"val.csv")
    print(table.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
