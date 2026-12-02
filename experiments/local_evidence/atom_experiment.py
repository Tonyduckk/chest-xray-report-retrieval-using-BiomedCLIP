"""Learn image evidence for exact graph atoms and rank by expected graph agreement."""
from itertools import product
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data import (CFG, ROOT, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  save_table, score, seal, shortlist, stats, train_folds)
from graph_atoms import fit_atoms
sys.path.insert(0,str(ROOT/"experiments/finding_aware_retrieval"))
from probes import fit_probe

PROBES = (
    dict(feature="concat",regularization=0.16,min_count=5),
    dict(feature="concat",regularization=0.65,min_count=7),
    dict(feature="mean",regularization=0.35,min_count=5),
    dict(feature="frontal",regularization=0.32,min_count=5),
)


def options():
    return [dict(id=i,probe=p,mode=mode,weight=w,k=k,clinical_weight=c)
            for i,(p,mode,w,k,c) in enumerate(product(range(len(PROBES)),("expected","centered","mixed"),
                    (0.045,0.11,0.21,0.4),(20,60,140),(0.0,0.045,0.085)))]


def clinical_evidence(train,valid):
    predictor = fit_probe(train["views"],train["labels"],method="logistic",feature="concat",regularization=1.0)
    prob = predictor.predict_proba(valid["views"])
    pos,neg = (np.maximum(prob[:,:,k]-predictor.class_prior[None,:,k]-(0.02 if k==1 else 0.),0)
               for k in (1,2))
    cp,cn = ((valid["labels"]==k).astype(np.float32) for k in (1,2))
    positive = pos/(0.25+pos.sum(1,keepdims=True))
    negative = neg/(0.50+neg.sum(1,keepdims=True))
    evidence = positive @ (cp-1.25*cn).T + 0.30*negative @ (cn-cp).T
    return evidence,predictor


def pick_top(setting,first_pass,base,atom,clinic):
    top = first_pass[:,:setting["k"]]
    q = np.arange(len(top))[:,None]
    combined = base[q,top]+setting["weight"]*atom[q,top]+setting["clinical_weight"]*clinic[q,top]
    return top[np.arange(len(top)),combined.argmax(1)]


def graph_component(head,views,graphs,mode):
    if mode=="mixed":
        return 0.30*head.score(views,graphs)+0.70*head.score(views,graphs,centered=True)
    return head.score(views,graphs,centered=mode=="centered")


def run():
    import torch
    torch.set_num_threads(2)
    out = RUN/"atoms"
    out.mkdir(parents=True,exist_ok=True)
    rows,bank = core("train")
    graphs = graph_bank(rows,"train")
    rg = graph_rewards(graphs)
    settings = options()
    seal(out/"protocol.json",dict(manifest=file_hash(CFG.manifest_path),options=settings,probes=list(PROBES),
         source={p:file_hash(Path(__file__).with_name(p)) for p in ("atom_experiment.py","data.py","graph_atoms.py")},
         train_features=file_hash(CFG.feature_dir/"train.npz"),
         selection="Within each tested family, maximize the smaller of the normalized gains in clinical agreement "
                   "and RadGraph ER across TRAIN folds; keep a separate graph-only winner and a joint clinical/graph winner.",
         baseline= "BiomedCLIP with fold-specific W; original Final D on VAL."))
    records = []
    for f,(tr,va) in enumerate(train_folds(rows),1):
        path = out/f"fold{f}.csv"
        if path.exists():
            records.append(pd.read_csv(path))
            continue
        a,b = ({k:v[ix] for k,v in bank.items()} for ix in (tr,va))
        vals = rows.iloc[va].reset_index(drop=True)
        graph_fit,graph_val = ([graphs[i] for i in ix] for ix in (tr,va))
        baseline = score(base_weight(f,device="cpu"),b["views"],b["text"])
        order = shortlist(baseline,eligible(vals,vals),140)
        reference = rg[np.ix_(va,va)]
        def metric(i,top):
            v,_,_,_ = stats(top,vals,b["labels"],reference,b["teacher"])
            return dict(fold=f,id=i,**v)
        with threadpool_limits(limits=2):
            clinical,_ = clinical_evidence(a,b)
            scores = {}
            for i,s in enumerate(PROBES):
                head = fit_atoms(a["views"],graph_fit,**s)
                for mode in ("expected","centered"):
                    scores[i,mode] = head.score(b["views"],graph_val,centered=mode=="centered")
                scores[i,"mixed"] = 0.30*scores[i,"expected"]+0.70*scores[i,"centered"]
        log = [metric(-1,order[:,0])]
        for s in settings:
            graph = scores[s["probe"],s["mode"]]
            log.append(metric(s["id"],pick_top(s,order,baseline,graph,clinical)))
        result = pd.DataFrame(log)
        save_table(result,path)
        records.append(result)
        print(f"Graph-atom TRAIN fold {f}: {len(settings)} ranking settings",flush=True)
    frame = pd.concat(records,ignore_index=True)
    save_table(frame,out/"inner_folds.csv")
    means = frame.groupby("id",as_index=False).mean(numeric_only=True)
    base = means.loc[means.id.eq(-1)].iloc[0]
    means["balance"] = np.minimum((means.clinical-base.clinical)/0.045,(means.radgraph_er-base.radgraph_er)/0.04)
    ranked = means[means.id.ge(0)].sort_values(["balance","clinical","radgraph_er"],ascending=False)
    chosen = {}
    for family, test in (("graph_atoms",lambda s:s["clinical_weight"]==0.),
                         ("graph_plus_clinical",lambda s:s["clinical_weight"]>0.)):
        chosen[family] = next(settings[i] for i in ranked.id if test(settings[i]))
    seal(out/"selection.json",dict(chosen=chosen,protocol_sha256=file_hash(out/"protocol.json")))
    save_table(means,out/"inner_means.csv")
    vals,b = core("val")
    val_graphs = graph_bank(vals,"val")
    reference = graph_rewards(val_graphs)
    baseline = score(base_weight(device="cpu"),b["views"],b["text"])
    first_pass = shortlist(baseline,eligible(vals,vals),140)
    summary = [dict(method="Final_D",**stats(first_pass[:,0],vals,b["labels"],reference,b["teacher"])[0])]
    with threadpool_limits(limits=2):
        clinical,probe = clinical_evidence(bank,b)
        joblib.dump(probe,out/"clinical_probe.joblib")
        for family,s in chosen.items():
            model = fit_atoms(bank["views"],graphs,**PROBES[s["probe"]])
            ranking = graph_component(model,b["views"],val_graphs,s["mode"])
            top = pick_top(s,first_pass,baseline,ranking,clinical)
            values,pairs,_,_ = stats(top,vals,b["labels"],reference,b["teacher"])
            summary.append(dict(method=family,**values))
            save_table(pairs,out/f"{family}_val_pairs.csv")
            joblib.dump(model,out/f"{family}.joblib")
    table = pd.DataFrame(summary)
    save_table(table,out/"val.csv")
    print(table.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
