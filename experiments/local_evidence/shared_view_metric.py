"""Learn a view-consensus subspace from paired BiomedCLIP views and TRAIN findings."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from sklearn.decomposition import PCA
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits
import torch

from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  save_table, score, seal, shortlist, stats, train_folds)
from graph_atoms import _incidence, er_atoms
from native_multiscale_metric import RANKING, SEEDS, STEPS, fit, rank
from neighbor_reports import clinical_reward, unit
from utility_calibration import exclude_overlaps


OUT = RUN / "shared_view_metric"
TYPES = ("image_consensus", "clinical_consensus", "clinical_consensus_only")


def whitening(x, d=128):
    mean=x.mean(0)
    xc=x-mean
    cov=xc.T@xc
    count=min(d,cov.shape[0])
    s,v=eigh(cov,subset_by_index=(cov.shape[0]-count,cov.shape[0]-1),check_finite=False)
    ridge=.17*(np.trace(cov)/len(cov))
    matrix=v/np.sqrt(np.maximum(s,0)+max(ridge,1e-6))
    return xc@matrix,mean,matrix


def report_mask(graphs, labels):
    from collections import Counter
    counter=Counter(atom for g in graphs for atom in er_atoms(g))
    inventory={k:i for i,k in enumerate([name for name,_ in counter.most_common(200)])}
    entities=_incidence(graphs,inventory)[0].toarray()
    states=np.concatenate([(labels==j).astype(np.float32) for j in (1,2,3)],axis=1)
    frequency=states.mean(0).clip(.009)
    return np.concatenate([entities*.65,states*frequency**(-.28)],axis=1)


def consensus(a,b,graphs,method):
    a_views,b_views=a["views"],b["views"]
    front=whitening(a_views[:,0])
    side=whitening(a_views[:,1])
    z=[front[0],side[0]]
    if method!="image_consensus":
        labels=whitening(report_mask(graphs,a["labels"]),d=112)[0]
        report=whitening(a["text"],d=96)[0]
        z.extend([.70*labels,.45*report])
    _,_,rotation=randomized_svd(np.concatenate(z,axis=1),n_components=90,n_iter=3,random_state=42)
    right=rotation.T
    p_front=front[2]@right[:front[0].shape[1]]
    p_side=side[2]@right[front[0].shape[1]:front[0].shape[1]+side[0].shape[1]]
    mt={"front_mean":torch.from_numpy(front[1]),"front_projection":torch.from_numpy(p_front),
        "side_mean":torch.from_numpy(side[1]),"side_projection":torch.from_numpy(p_side),"method":method}
    def both(o):
        c1=unit((o[:,0]-front[1])@p_front)
        c2=unit((o[:,1]-side[1])@p_side)
        return unit(.5*(c1+c2))
    x,y=[both(v) for v in (a_views,b_views)]
    if method!="clinical_consensus_only":
        data=a_views.reshape(len(a_views),-1)
        orig=PCA(n_components=136,svd_solver="randomized",random_state=42).fit(data)
        mt.update(mean=torch.from_numpy(orig.mean_),pca=torch.from_numpy(orig.components_))
        x=np.concatenate([x*.63,unit(orig.transform(data))*.7766],1)
        y=np.concatenate([y*.63,unit(orig.transform(b_views.reshape(len(b_views),-1)))*.7766],1)
    return torch.from_numpy(x).cuda(),torch.from_numpy(y).cuda(),mt


def evaluate(a,b,ar,br,ga,gb,base,selected=None):
    n=len(ar)
    graph=graph_rewards(ga+gb)
    amount=clinical_reward(a["labels"],b["labels"])
    legal,allowed=eligible(ar,ar),eligible(br,br)
    truth=graph[n:,n:]
    top=shortlist(base,allowed,1)[:,0]
    result=[dict(method="Final_D",step=0,option=-1,seed=-1,**stats(top,br,b["labels"],truth,b["teacher"])[0])]
    for method in (TYPES if selected is None else selected):
        with threadpool_limits(limits=3):
            x,y,parts=consensus(a,b,ga,method)
        steps=STEPS if selected is None else (selected[method]["step"],)
        options=range(len(RANKING)) if selected is None else (selected[method]["option"],)
        samples=[]
        for seed in ((42,) if selected is None else SEEDS):
            for step,similarity,head in fit(x,y,graph[:n,:n],a["labels"],legal,seed,steps):
                for option in options:
                    top=rank(similarity,graph[:n,n:],amount,base,allowed,RANKING[option])
                    metrics=stats(top,br,b["labels"],truth,b["teacher"])[0]
                    result.append(dict(method=method,step=step,option=option,seed=seed,**metrics))
                if selected is not None:
                    samples.append(similarity)
                    torch.save(dict(**parts,head=head),OUT/f"{method}_{seed}.pt")
        if selected is not None:
            top=rank(np.mean(samples,axis=0),graph[:n,n:],amount,base,allowed,RANKING[option])
            values,pairs,_,_=stats(top,br,b["labels"],truth,b["teacher"])
            result.append(dict(method=method,step=step,option=option,seed=-1,**values))
            save_table(pairs,OUT/f"{method}_val_pairs.csv")
    return pd.DataFrame(result)


def run():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    seal(OUT/"protocol.json",{
        "manifest":file_hash(CFG.manifest_path),"sources":{p:file_hash(Path(__file__).with_name(p)) for p in
        ("shared_view_metric.py","native_multiscale_metric.py","graph_atoms.py","data.py","supervised_neighbors.py")},
        "types":list(TYPES),"seeds":list(SEEDS),"steps":list(STEPS),"ranking":[list(x) for x in RANKING],
        "features":"Joint regularized canonical subspace of frontal and lateral image views. The supervised "
                   "version includes TRAIN report embeddings, clinical states and typed RadGraph atoms in "
                   "consensus fitting. Inference projects images only.",
        "selector":"Grouped TRAIN folds, smaller target margin with positive and concentration costs. "
                   "Predeclared mean image similarities from three seeds evaluated on VAL.",
    })
    groups,bank=core("train")
    g=graph_bank(groups,"train")
    def get(ids):
        return {k:v[ids] for k,v in bank.items()}
    folds=[]
    for fold,(a,b) in enumerate(train_folds(groups),1):
        a=a[exclude_overlaps(groups.iloc[a],groups.iloc[b])]
        train,held=get(a),get(b)
        base=score(base_weight(fold,device="cpu"),held["views"],held["text"])
        table=evaluate(train,held,groups.iloc[a],groups.iloc[b],[g[i] for i in a],[g[i] for i in b],base)
        table["fold"]=fold
        save_table(table,OUT/f"fold{fold}.csv")
        folds.append(table)
        print(f"Shared-view representation TRAIN fold {fold}: {len(table)-1} settings",flush=True)
    m=pd.concat(folds).groupby(["method","step","option"],as_index=False).mean(numeric_only=True)
    original=m[m.method.eq("Final_D")].iloc[0]
    m["score"]=(np.minimum((m.clinical-.5)/.045,(m.radgraph_er-.35)/.04)
                -.6*np.maximum(m.concentration-.34,0)-1.35*np.maximum(original.pos_keep-m.pos_keep,0))
    m=m.sort_values(["score","clinical","radgraph_er"],ascending=False)
    params={key:{col:int(m[m.method.eq(key)].iloc[0][col]) for col in ("step","option")} for key in TYPES}
    vr,val=core("val")
    ga=graph_bank(vr,"val")
    keep=exclude_overlaps(groups,vr)
    seal(OUT/"selection.json",dict(config=params,train_uids=groups.uid.iloc[keep].tolist(),
                                   protocol_sha256=file_hash(OUT/"protocol.json")))
    save_table(m,OUT/"inner_means.csv")
    base=score(base_weight(device="cpu"),val["views"],val["text"])
    result=evaluate(get(keep),val,groups.iloc[keep],vr,[g[i] for i in keep],ga,base,selected=params)
    save_table(result,OUT/"val.csv")
    print(result.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
