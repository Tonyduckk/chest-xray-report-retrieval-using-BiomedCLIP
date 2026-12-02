"""Train a clinical image metric through report-vote ranking loss."""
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
                  save_table, score, seal, shortlist, stats, train_folds)
from neighbor_reports import clinical_reward, unit
from supervised_neighbors import neighbor_mass, train_metric
from utility_calibration import exclude_overlaps


OUT = RUN / "report_vote_training"
STEPS = (140, 420, 850)
MODES = (.28, .52)
RANKS = tuple(product((.19,.26,.35), (.0,.15), (0.,.25), (65,115)))
SEEDS = (42,43,137)


def neighbor_setup(train, gallery, graph, legal):
    xa, xb = [d["views"].reshape(len(d["views"]), -1) for d in (train,gallery)]
    pca = PCA(n_components=192, svd_solver="randomized", random_state=42).fit(xa)
    a,b = [torch.from_numpy(unit(pca.transform(z))) for z in (xa,xb)]
    _, saved, _ = train_metric(a,b,graph,train["labels"],legal,1.4)
    return a,b,{"pca":torch.from_numpy(pca.components_),"mean":torch.from_numpy(pca.mean_),
                "weight":saved[1.4,90]}


class VoteMetric(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.register_buffer("start", weight)
        self.change = nn.Sequential(nn.Linear(96,48,bias=False), nn.GELU(), nn.Linear(48,96,bias=False))
        nn.init.zeros_(self.change[-1].weight)

    def forward(self, x):
        plain = F.normalize(F.linear(x,self.start),dim=-1)
        return F.normalize(plain + .6*self.change(plain*4),dim=-1), plain


def grouped_slates(rows, rng):
    grouped = rows.report_group.drop_duplicates().to_numpy()
    assignment = {name:k%3 for k,name in enumerate(rng.permutation(grouped))}
    return np.asarray([assignment[g] for g in rows.report_group])


def train_fit(x, rows, tags, graph, clinical, weight, coefficient, checkpoints, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = VoteMetric(weight).cuda()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0016,weight_decay=.035,fused=True)
    x = x.cuda()
    value = torch.as_tensor(graph + coefficient*clinical,device="cuda")
    positive = (tags==1).any(axis=1)
    for step in range(1,max(checkpoints)+1):
        if step % 18 == 1:
            group = grouped_slates(rows,rng)
            pools = [np.flatnonzero(group==i) for i in range(3)]
            group_pos = [p[positive[p]] for p in pools]
        i,j,k = rng.permutation(3)
        anchor = np.concatenate([rng.choice(pools[i],size=40,replace=False),
                                 rng.choice(group_pos[i],size=28,replace=True)])
        voters = rng.choice(pools[j],size=min(360,len(pools[j])),replace=False)
        report_pool = rows.iloc[pools[k]].drop_duplicates("report_group").index.to_numpy()
        # Rows are reset before fit; distinct report groups cannot occur in two roles.
        reports = rng.choice(report_pool,size=min(240,len(report_pool)),replace=False)
        query, query_old = model(x[anchor])
        support, support_old = model(x[voters])
        votes = (query @ support.T / .085).softmax(dim=1)
        real = value[anchor[:,None],reports]
        pred = votes @ value[voters[:,None],reports]
        target = (real/.14).softmax(dim=1)
        likelihood = -(target * (pred/.14).log_softmax(dim=1)).sum(1).mean()
        regret = real.max(1).values.mean() - (real * (pred/.09).softmax(1)).sum(1).mean()
        distortion = 1 - .5*((query*query_old).sum(1).mean()+(support*support_old).sum(1).mean())
        loss = likelihood + .55*regret + .28*distortion
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),3)
        optimizer.step()
        if step in checkpoints:
            if not torch.isfinite(loss.detach()):
                raise ValueError("Nonfinite report voting loss")
            yield step, model, float(loss.detach()), float(regret.detach())


@torch.inference_mode()
def predict(model, train, query):
    a,b = model(train.cuda())[0],model(query.cuda())[0]
    return (b @ a.T).cpu().numpy()


def choice(g, c, similarity, base, label_gallery, setting):
    clinical, base_coef, debias, k = setting
    votes = neighbor_mass(similarity,k,.085)
    # The fixed estimate of a generic report's utility uses only the TRAIN voter bank.
    basic = g + clinical*c
    utility = votes @ basic - debias*basic.mean(axis=0,keepdims=True) + base_coef*base
    return shortlist(utility,label_gallery,1)[:,0]


def experiment(a,b,ar,br,ga,gb,base,locked=None):
    ar = ar.reset_index(drop=True)
    n = len(ar)
    rel = graph_rewards(ga+gb)
    graph = rel[:n,n:]
    truth = rel[n:,n:]
    clinic = clinical_reward(a["labels"],b["labels"])
    allowed = eligible(br,br)
    with threadpool_limits(limits=3):
        x,y,weights = neighbor_setup(a,b,rel[:n,:n],eligible(ar,ar))
        fit_clinic = clinical_reward(a["labels"],a["labels"])
    base_top = shortlist(base,allowed,1)[:,0]
    anchor_model = VoteMetric(weights["weight"]).cuda()
    before = predict(anchor_model,x,y)
    before_top = choice(graph,clinic,before,base,allowed,(.26,0.,0.,115))
    result = [dict(mode=-1,step=0,option=-1,seed=-1,**stats(base_top,br,b["labels"],truth,b["teacher"])[0]),
              dict(mode=-2,step=0,option=-1,seed=-1,**stats(before_top,br,b["labels"],truth,b["teacher"])[0])]
    modes = range(len(MODES)) if locked is None else (locked["mode"],)
    steps = STEPS if locked is None else (locked["step"],)
    opts = range(len(RANKS)) if locked is None else (locked["option"],)
    samples = []
    for mode in modes:
        for seed in ((42,) if locked is None else SEEDS):
            for step, model, loss, regret in train_fit(x,ar,a["labels"],rel[:n,:n],fit_clinic,weights["weight"],
                                                     MODES[mode],steps,seed):
                votes = predict(model,x,y)
                for opt in opts:
                    top = choice(graph,clinic,votes,base,allowed,RANKS[opt])
                    metric = stats(top,br,b["labels"],truth,b["teacher"])[0]
                    result.append(dict(mode=mode,step=step,option=opt,seed=seed,loss=loss,regret=regret,**metric))
                if locked is not None:
                    samples.append(votes)
                    torch.save(dict(**weights,state={k:v.cpu() for k,v in model.state_dict().items()}),
                               OUT/f"vote_metric_{seed}.pt")
    if locked is not None:
        top = choice(graph,clinic,np.mean(samples,axis=0),base,allowed,RANKS[opt])
        metric,pairs,_,_ = stats(top,br,b["labels"],truth,b["teacher"])
        save_table(pairs,OUT/"end_to_end_val_pairs.csv")
        result.append(dict(mode=mode,step=step,option=opt,seed=-1,**metric))
    return pd.DataFrame(result)


def run():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    seal(OUT/"protocol.json",{
        "manifest":file_hash(CFG.manifest_path),"sources":{p:file_hash(Path(__file__).with_name(p)) for p in
                 ("report_vote_training.py","neighbor_reports.py","supervised_neighbors.py","data.py")},
        "graph_clinical_coefficients":list(MODES),"steps":list(STEPS),"seeds":list(SEEDS),"ranking":[list(x) for x in RANKS],
        "objective":"Direct report ranking soft-label cross entropy and expected regret through the "
                    "near-image votes. Query, voter and report-target roles are separated by report group. "
                    "The frozen BiomedCLIP and original image metric are initialization.",
        "selection":"Maximize the minimum absolute TRAIN-fold margin to each goal. Penalize concentration "
                    "and loss of positive labels. Use the fixed three-seed ensemble at inference.",
    })
    tr,train = core("train")
    graph = graph_bank(tr,"train")
    def take(ix):
        return {k:v[ix] for k,v in train.items()}
    logs = []
    for fold,(a,b) in enumerate(train_folds(tr),1):
        path=OUT/f"fold{fold}.csv"
        if path.exists():
            logs.append(pd.read_csv(path))
            continue
        a = a[exclude_overlaps(tr.iloc[a],tr.iloc[b])]
        x,y=take(a),take(b)
        base=score(base_weight(fold,device="cpu"),y["views"],y["text"])
        table=experiment(x,y,tr.iloc[a],tr.iloc[b],[graph[i] for i in a],[graph[i] for i in b],base)
        table["fold"]=fold
        save_table(table,path)
        logs.append(table)
        print(f"End-to-end report vote TRAIN fold {fold}: {len(table)-2} combinations",flush=True)
    mean=pd.concat(logs).groupby(["mode","step","option"],as_index=False).mean(numeric_only=True)
    original=mean[mean["mode"].eq(-1)].iloc[0]
    mean["selector"]=(np.minimum((mean.clinical-.50)/.045,(mean.radgraph_er-.35)/.04)
                      -.65*np.maximum(mean.concentration-.34,0)-1.5*np.maximum(original.pos_keep-mean.pos_keep,0))
    chosen=mean[mean["mode"].ge(0)].sort_values(["selector","clinical","radgraph_er"],ascending=False).iloc[0]
    options={k:int(chosen[k]) for k in ("mode","step","option")}
    vr,val=core("val")
    vg=graph_bank(vr,"val")
    a=exclude_overlaps(tr,vr)
    seal(OUT/"selection.json",dict(settings=options,train_uids=tr.uid.iloc[a].tolist(),
                                   protocol_sha256=file_hash(OUT/"protocol.json")))
    save_table(mean,OUT/"inner_means.csv")
    base=score(base_weight(device="cpu"),val["views"],val["text"])
    table=experiment(take(a),val,tr.iloc[a],vr,[graph[i] for i in a],vg,base,locked=options)
    table["method"]=table["mode"].map({-1:"Final_D",-2:"learned_image_neighbor",**{i:"end_to_end_vote" for i in range(len(MODES))}})
    save_table(table,OUT/"val.csv")
    print(table.round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    run()
