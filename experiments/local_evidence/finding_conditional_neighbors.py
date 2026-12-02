"""Learn a separate image similarity for each report finding's observed polarity."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, read, save_table,
                  score, seal, shortlist, stats, train_folds)
from neighbor_reports import unit
from prompt_finding import pair_context
from supervised_neighbors import neighbor_mass
from utility_calibration import exclude_overlaps


OUT = RUN / "finding_conditional_neighbors"
TEMPERATURE = (.065, .12)
STEPS = (120, 300)
RANKS = tuple(product((.35,.65,1.), (.20,.28,.40), (.75,1.25), (.0,.17), (.0,.20)))
SEEDS = (42,43,137)


class FindingMetric(nn.Module):
    """Shared BiomedCLIP projection with a small residual metric for each finding."""
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(192, 48, bias=False)
        self.low = nn.Parameter(torch.empty(13, 192, 16))
        self.high = nn.Parameter(torch.zeros(13, 16, 48))
        nn.init.normal_(self.low, std=.025)

    def forward(self, x, condition):
        residual = (x @ self.low[condition]) @ self.high[condition]
        return F.normalize(self.shared(x) + .5 * residual, dim=-1)


def solve(a, b, legal, seed, stops):
    x, y = [z["views"].reshape(len(z["views"]), -1) for z in (a,b)]
    pca = PCA(n_components=192, svd_solver="randomized", random_state=42).fit(x)
    train, query = [torch.from_numpy(unit(pca.transform(v))).cuda() for v in (x,y)]
    eligible_t = torch.as_tensor(legal, device="cuda")
    pools = [{k:np.flatnonzero(a["labels"][:,c]==k) for k in (1,2)} for c in range(13)]
    available = [c for c, sides in enumerate(pools) if min(map(len, sides.values())) >= 8]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = FindingMetric().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0025, weight_decay=.045, fused=True)
    for step in range(1,max(stops)+1):
        c = available[(step-1)%len(available)]
        known = pools[c]
        p, n = [rng.choice(known[k], size=24, replace=len(known[k]) < 24) for k in (1,2)]
        gp, gn = [rng.choice(known[k], size=64, replace=len(known[k]) < 64) for k in (1,2)]
        anchor, search = np.concatenate([p,n]), np.concatenate([gp,gn])
        valid = eligible_t[anchor[:,None], search]
        matching = torch.as_tensor((np.arange(len(anchor))[:,None]<24) ==
                                   (np.arange(len(search))[None,:]<64), device="cuda")
        related = model(train[anchor],c) @ model(train[search],c).T
        value = (related/.10).masked_fill(~valid,-1e4)
        positive = value.masked_fill(~matching,-1e4)
        usable = (valid & matching).any(dim=1)
        likelihood = value.logsumexp(dim=1) - positive.logsumexp(dim=1)
        loss = likelihood[usable].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),3)
        opt.step()
        if step in stops:
            if not torch.isfinite(loss.detach()):
                raise ValueError("Nonfinite finding-specific metric objective")
            scores = infer(model, train, query, a["labels"], available)
            yield step, scores, {
                "state": {k:v.detach().cpu() for k,v in model.state_dict().items()},
                "mean": torch.from_numpy(pca.mean_), "pca": torch.from_numpy(pca.components_),
                "available": available, "step": step, "seed": seed,
            }


@torch.inference_mode()
def infer(model, train, query, labels, available):
    output = np.zeros((len(TEMPERATURE),len(query),13),dtype=np.float32)
    for c in available:
        similarity = (model(query,c) @ model(train,c).T).cpu().numpy()
        evidence = []
        amounts = []
        for k in (1,2):
            mask = labels[:,c]==k
            values = similarity[:,mask]
            count = min(values.shape[1],32)
            evidence.append(np.partition(values, -count, axis=1)[:,-count:])
            amounts.append(mask.sum())
        prior = np.log((amounts[0]+4)/(amounts[1]+4))
        for j, temp in enumerate(TEMPERATURE):
            ll = [np.log(np.exp((v-1)/temp).mean(axis=1).clip(1e-18))
                  for v in evidence]
            # Class-normalized local evidence times the prior odds of an explicitly mentioned polarity.
            output[j,:,c] = expit(ll[0] - ll[1] + prior)
    return output


def clinical_probabilities(model, a, b):
    pca = model["pca"].numpy().T
    center = model["mean"].numpy() @ pca
    weights = model["head"].numpy().T
    x, y = [unit(unit(z["views"].reshape(len(z["views"]),-1) @ pca-center) @ weights) for z in (a,b)]
    mass = neighbor_mass(y @ x.T,115,.085)
    return np.stack([mass @ (a["labels"]==k).astype(np.float32) for k in (1,2)],axis=-1)


def blended(neighbor, conditional, amount):
    known = neighbor.sum(-1)
    best = neighbor[...,0]/known.clip(1e-6)
    current = best.clip(.008,.992)
    calibrated = conditional.clip(.008,.992)
    joint = expit((1-amount)*logit(current) + amount*logit(calibrated))
    joint = np.where(conditional > 0,joint,best)
    return np.stack((joint*known,(1-joint)*known),axis=-1)


def retrieve(prob, candidate_labels, incidence, graph, cosine, mask, choice):
    _, clinic, pos_weight, base, discount = choice
    pos, neg = [(candidate_labels==k).astype(np.float32) for k in (1,2)]
    p = prob[...,0] @ (pos-neg).T / incidence[0]
    n = prob[...,1] @ (neg-pos).T / incidence[1]
    utility = .5*(pos_weight*p+n)
    utility -= discount*utility.mean(axis=0, keepdims=True)
    return shortlist(graph+clinic*utility+base*cosine,mask,1)[:,0]


def evaluate(a,b,ra,rb,ga,gb,base,selected=None):
    legal, mask = eligible(ra,ra),eligible(rb,rb)
    with threadpool_limits(limits=2):
        graph, legacy, truth, saved = pair_context(a,b,ga,gb,legal)
        neighbor = clinical_probabilities(saved,a,b)
    incidence = [float((a["labels"]==k).sum(axis=1).mean()) for k in (1,2)]
    base_top = shortlist(base,mask,1)[:,0]
    anchor_top = shortlist(graph+.26*legacy,mask,1)[:,0]
    table = [dict(method=method,step=0,temp=-1,index=-1,seed=-1,
                  **stats(top,rb,b["labels"],truth,b["teacher"])[0])
             for method,top in (("Final_D",base_top),("neighbor",anchor_top))]
    stops = STEPS if selected is None else (selected["step"],)
    a_temps = range(len(TEMPERATURE)) if selected is None else (selected["temp"],)
    ids = range(len(RANKS)) if selected is None else (selected["index"],)
    if selected is not None:
        torch.save(saved,OUT/"neighbor_projection.pt")
    fitted = []
    for seed in ((SEEDS[0],) if selected is None else SEEDS):
        for step, local, checkpoint in solve(a,b,legal,seed,stops):
            for t in a_temps:
                for i in ids:
                    params = RANKS[i]
                    probabilities = blended(neighbor,local[t],params[0])
                    top = retrieve(probabilities,b["labels"],incidence,graph,base,mask,params)
                    actual = stats(top,rb,b["labels"],truth,b["teacher"])[0]
                    table.append(dict(method="conditional",step=step,temp=t,index=i,seed=seed,**actual))
            if selected is not None:
                fitted.append(probabilities)
                torch.save(checkpoint,OUT/f"metric_{seed}.pt")
    if selected is not None:
        avg = np.mean(fitted,axis=0)
        top = retrieve(avg,b["labels"],incidence,graph,base,mask,params)
        actual,pairs,_,_ = stats(top,rb,b["labels"],truth,b["teacher"])
        target = b["labels"]==1
        ap = average_precision_score(target,avg[...,0],average="micro")
        control = average_precision_score(target,neighbor[...,0],average="micro")
        table.append(dict(method="conditional",step=step,temp=t,index=i,seed=-1,
                          positive_ap=ap,neighbor_positive_ap=control,**actual))
        save_table(pairs,OUT/"conditional_val_pairs.csv")
    return pd.DataFrame(table)


def run():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    seal(OUT/"protocol.json",{
        "manifest":file_hash(CFG.manifest_path),"sources":{p:file_hash(Path(__file__).with_name(p)) for p in
        ("finding_conditional_neighbors.py","supervised_neighbors.py","prompt_finding.py","data.py")},
        "temps":list(TEMPERATURE),"steps":list(STEPS),"seeds":list(SEEDS),"ranks":[list(x) for x in RANKS],
        "selection":"Minimize the deficit to both targets in three TRAIN folds, penalizing recurring "
                    "top reports and loss of positives. Ensemble the fixed three model seeds.",
        "model":"Finding-specific contrastive metrics trained only on explicit positive/negative image pairs. "
                "Preserve estimated mention probability from the original neighbors. Transfer exact graph "
                "utility from the original image metric.",
    })
    tr,train=core("train")
    graphs=graph_bank(tr,"train")
    def take(ix):
        return {k:v[ix] for k,v in train.items()}
    folds=[]
    for fold,(a,b) in enumerate(train_folds(tr),1):
        path=OUT/f"fold{fold}.csv"
        if path.exists():
            folds.append(pd.read_csv(path))
            continue
        a=a[exclude_overlaps(tr.iloc[a],tr.iloc[b])]
        x,y=take(a),take(b)
        base=score(base_weight(fold,device="cpu"),y["views"],y["text"])
        df=evaluate(x,y,tr.iloc[a],tr.iloc[b],[graphs[i] for i in a],[graphs[i] for i in b],base)
        df["fold"]=fold
        folds.append(df)
        save_table(df,path)
        print(f"Finding-specific metric TRAIN fold {fold}: {len(df)-2} evaluations",flush=True)
    mean=pd.concat(folds).groupby(["method","step","temp","index"],as_index=False).mean(numeric_only=True)
    old=mean[mean.method.eq("Final_D")].iloc[0]
    mean["selection"]=(np.minimum((mean.clinical-.50)/.045,(mean.radgraph_er-.35)/.04)
                      -.65*np.maximum(mean.concentration-.34,0)-1.5*np.maximum(old.pos_keep-mean.pos_keep,0))
    chosen=mean[mean.method.eq("conditional")].sort_values(["selection","clinical","radgraph_er"],
                ascending=False).iloc[0]
    settings={k:int(chosen[k]) for k in ("step","temp","index")}
    vr,val=core("val")
    vg=graph_bank(vr,"val")
    a=exclude_overlaps(tr,vr)
    seal(OUT/"selection.json",dict(settings=settings,train_uids=tr.uid.iloc[a].tolist(),
                                   protocol_sha256=file_hash(OUT/"protocol.json")))
    save_table(mean,OUT/"inner_means.csv")
    base=score(base_weight(device="cpu"),val["views"],val["text"])
    df=evaluate(take(a),val,tr.iloc[a],vr,[graphs[i] for i in a],vg,base,selected=settings)
    save_table(df,OUT/"val.csv")
    print(df.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
