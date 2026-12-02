"""Use the image to balance graph and finding evidence for each study."""
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from atom_experiment import PROBES, clinical_evidence
from data import (CFG,RUN,base_weight,core,eligible,file_hash,graph_bank,graph_rewards,read,
                  save_table,score,seal,shortlist,stats,train_folds)
from graph_atoms import fit_atoms

APPROACHES = tuple(product((0.10,0.22,0.42),(0.0,0.16,0.34),(0.045,0.095),(1,2),(30,80,140)))


def fit_case_gate(data):
    x = data["views"].reshape(len(data["views"]),-1)
    target = (data["labels"]==1).any(1)
    return LogisticRegression(C=1.5,max_iter=250,random_state=42).fit(x,target)


def components(head,gate,train,valid,graphs):
    positive = gate.predict_proba(valid["views"].reshape(len(valid["views"]),-1))[:,1].astype(np.float32)
    expected = head.score(valid["views"],graphs)
    centered = head.score(valid["views"],graphs,centered=True)
    finding,clinic_head = clinical_evidence(train,valid)
    return (positive,expected,centered,finding),clinic_head


def top(scores,order,components,option):
    g,c,m,power,k = option
    prob,expected,centered,clinic = components
    row = np.arange(len(scores))[:,None]
    cand = order[:,:k]
    # The case gate reduces the generic graph prior when image evidence suggests positive findings.
    absolute = (0.22+0.78*(1-prob)**power)[:,None]
    factual = (0.40+0.60*prob)[:,None]
    utility = (scores[row,cand]+g*absolute*expected[row,cand]+c*centered[row,cand]
               +m*factual*clinic[row,cand])
    return cand[np.arange(len(cand)),utility.argmax(1)]


def run():
    import torch
    torch.set_num_threads(3)
    out = RUN/"adaptive"
    out.mkdir(exist_ok=True)
    rows,d = core("train")
    graphs = graph_bank(rows,"train")
    rewards = graph_rewards(graphs)
    atom_lock = read(RUN/"atoms/selection.json")
    probe = PROBES[atom_lock["chosen"]["graph_plus_clinical"]["probe"]]
    seal(out/"protocol.json",dict(manifest=file_hash(CFG.manifest_path),atom_config=probe,
         source={p:file_hash(Path(__file__).with_name(p)) for p in ("adaptive_atoms.py","graph_atoms.py")},
         settings=[list(a) for a in APPROACHES],inference="Image-only sigmoid gate for report-positive "
         "likelihood, 0.22 prior floor, exponential attenuation of generic atom score.",
         selection="Highest smallest normalized clinical and graph gains in TRAIN folds. "
                   "Retain the original clinical comparison and report Top-1 concentration."))
    records = []
    for fold,(train,valid) in enumerate(train_folds(rows),1):
        path = out/f"fold{fold}.csv"
        if path.exists():
            records.append(pd.read_csv(path))
            continue
        a,b = ({k:v[i] for k,v in d.items()} for i in (train,valid))
        val_rows = rows.iloc[valid].reset_index(drop=True)
        ga,gb = ([graphs[i] for i in ix] for ix in (train,valid))
        base = score(base_weight(fold),b["views"],b["text"])
        order = shortlist(base,eligible(val_rows,val_rows),140)
        actual = rewards[np.ix_(valid,valid)]
        with threadpool_limits(limits=2):
            head = fit_atoms(a["views"],ga,**probe)
            gate = fit_case_gate(a)
            v,_ = components(head,gate,a,b,gb)
        result = [dict(fold=fold,id=-1,**stats(order[:,0],val_rows,b["labels"],actual,b["teacher"])[0])]
        for i,o in enumerate(APPROACHES):
            p = top(base,order,v,o)
            result.append(dict(fold=fold,id=i,**stats(p,val_rows,b["labels"],actual,b["teacher"])[0]))
        frame = pd.DataFrame(result)
        records.append(frame)
        save_table(frame,path)
        print(f"Adaptive graph TRAIN fold {fold}: fit and evaluated {len(APPROACHES)} settings",flush=True)
    means = pd.concat(records,ignore_index=True).groupby("id",as_index=False).mean(numeric_only=True)
    base = means.loc[means.id.eq(-1)].iloc[0]
    means["balance"] = np.minimum((means.clinical-base.clinical)/0.045,(means.radgraph_er-base.radgraph_er)/0.04)
    ranked = means[means.id.ge(0)].sort_values(["balance","clinical","concentration"],ascending=[False,False,True])
    chosen = int(ranked.iloc[0].id)
    setting = APPROACHES[chosen]
    seal(out/"selection.json",dict(id=chosen,option=list(setting),probe=probe,protocol_sha256=file_hash(out/"protocol.json")))
    save_table(means,out/"inner_means.csv")
    vr,v = core("val")
    vg = graph_bank(vr,"val")
    base = score(base_weight(),v["views"],v["text"])
    order = shortlist(base,eligible(vr,vr),140)
    with threadpool_limits(limits=2):
        head = fit_atoms(d["views"],graphs,**probe)
        gate = fit_case_gate(d)
        comp,clinical = components(head,gate,d,v,vg)
    choices = top(base,order,comp,setting)
    value,pairs,_,_ = stats(choices,vr,v["labels"],graph_rewards(vg),v["teacher"])
    save_table(pairs,out/"val_pairs.csv")
    save_table(pd.DataFrame([dict(method="adaptive_atoms",**value)]),out/"val.csv")
    joblib.dump(dict(atom=head,gate=gate,clinical=clinical,setting=setting),out/"adaptive.joblib")
    print(value,flush=True)


if __name__=="__main__":
    run()
