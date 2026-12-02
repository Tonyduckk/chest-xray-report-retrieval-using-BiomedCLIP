"""Reproduce a validation-qualified image representation before historical TEST."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from confirm import GRAPH_FIELDS, baseline_records, load_test_assets, measure_labels, pair_summary, paired_ci
from data import (CFG, ROOT, TRAIN_LABELS, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  read, save_table, score, seal)
from native_multiscale_metric import OUT as NATIVE, RANKING, SEEDS, blocks, load_crops, rank
from neighbor_reports import clinical_reward, unit
from retrieval.final_model import FINAL_PROTOCOL_SHA256, final_model_info
from shared_view_metric import OUT as SHARED


def common_linear(array, state, prefix=""):
    mean=state[prefix+"mean"].numpy()
    matrix=state[prefix+"pca"].numpy().T
    return unit(array@matrix-mean@matrix)


def features(state, bank, crops, source, method):
    views=bank["views"]
    if source=="native":
        x,c=blocks(views,crops,method)
        base=common_linear(x,state)
        if c is None:
            return base
        return np.concatenate([.80*base,.60*common_linear(c,state,"local_")],axis=1)
    directions=[]
    for i,key in enumerate(("front","side")):
        offset=state[f"{key}_mean"].numpy()
        transform=state[f"{key}_projection"].numpy()
        directions.append(unit((views[:,i]-offset)@transform))
    common=unit(.5*(directions[0]+directions[1]))
    if "pca" not in state:
        return common
    standard=common_linear(views.reshape(len(views),-1),state)
    return np.concatenate([common*.63,standard*.7766],axis=1)


def predict(states, train, query, train_crops, query_crops, ga, gb, rows, base, source, method, choice):
    sims=[]
    with threadpool_limits(limits=2):
        for state in states:
            W=state["head"].numpy().T
            x,y=[unit(features(state,f,c,source,method)@W) for f,c in
                 ((train,train_crops),(query,query_crops))]
            sims.append(y@x.T)
        n=len(ga)
        graph=graph_rewards(ga+gb)[:n,n:]
        clinic=clinical_reward(train["labels"],query["labels"])
    return rank(np.mean(sims,axis=0),graph,clinic,base,eligible(rows,rows),choice)


def run(source):
    torch.set_num_threads(2)
    parent=NATIVE if source=="native" else SHARED
    settings=read(parent/"selection.json")
    if settings["protocol_sha256"]!=file_hash(parent/"protocol.json"):
        raise ValueError("Model selection protocol changed")
    val=pd.read_csv(parent/"val.csv")
    options=val[val.seed.eq(-1)&~val.method.isin(["Final_D","center"])
                &val.clinical.ge(.50)&val.radgraph_er.ge(.35)].copy()
    if options.empty:
        raise ValueError("No trained representation meets both frozen VAL targets")
    options["margin"]=np.minimum((options.clinical-.50)/.045,(options.radgraph_er-.35)/.04)
    picked=options.sort_values(["margin","pos_keep","radgraph_er"],ascending=False).iloc[0]
    method=picked.method
    option=settings["config"][method]
    if option!={"step":int(picked.step),"option":int(picked.option)}:
        raise ValueError("VAL outcome does not match the TRAIN-selected operating point")
    choice=RANKING[option["option"]]
    packages=[parent/f"{method}_{seed}.pt" for seed in SEEDS]
    states=[torch.load(p,map_location="cpu",weights_only=True) for p in packages]
    tr,train=core("train")
    gt=graph_bank(tr,"train")
    indices=pd.Index(tr.uid).get_indexer(settings["train_uids"])
    if (indices<0).any() or len(np.unique(indices))!=len(indices):
        raise ValueError("Train UID identity changed")
    a={k:v[indices] for k,v in train.items()}
    ga=[gt[i] for i in indices]
    vr,b=core("val")
    gb=graph_bank(vr,"val")
    ca=load_crops(tr,"train")[indices] if source=="native" else None
    cv=load_crops(vr,"val") if source=="native" else None
    w=base_weight(device="cpu")
    top=predict(states,a,b,ca,cv,ga,gb,vr,score(w,b["views"],b["text"]),source,method,choice)
    val_pairs=parent/f"{method}_val_pairs.csv"
    record=pd.read_csv(val_pairs,dtype=str)
    if record.query_uid.tolist()!=vr.uid.tolist() or record.top1_uid.tolist()!=vr.uid.iloc[top].tolist():
        raise ValueError("Saved ensemble could not reproduce its locked VAL rankings")
    out=parent/"test"
    out.mkdir(exist_ok=True)
    filenames=["confirm_view_metrics.py","native_multiscale_metric.py","shared_view_metric.py",
               "supervised_neighbors.py","neighbor_reports.py","data.py","confirm.py"]
    assets=packages+[parent/"selection.json",parent/"protocol.json",parent/"val.csv",val_pairs,
                   CFG.manifest_path,CFG.feature_dir/"train.npz",TRAIN_LABELS,final_model_info()["checkpoint"],
                   CFG.output_dir/"runs/radgraph_guided_20261125/train_graphs.json"]
    if source=="native":
        from native_multiscale_metric import INPUT
        filenames.append("native_crops.py")
        assets.extend(INPUT/f"{s}.json" for s in ("train","val"))
    assets.extend(Path(__file__).with_name(n) for n in filenames)
    lock=out/"protocol.json"
    seal(lock,{
        "selected_on":"val","eligible_for_test":True,"representation":method,
        "historical_test_protocol_sha256":FINAL_PROTOCOL_SHA256,
        "selection":"Qualifies on both VAL metrics, ranked by smaller standardized margin within the "
                    "family. Reproduced all 507 prior validation rankings before reading TEST.",
        "val":{"clinical":float(picked.clinical),"RadGraph_ER_F1":float(picked.radgraph_er)},
        "thresholds":{"clinical":.50,"RadGraph_ER_F1":.35},"ranking":list(choice),
        "assets":{p.relative_to(ROOT).as_posix():file_hash(p) for p in assets},
    })
    f,l,labels,annotated,reward,protocol,_=load_test_assets()
    rows=f.rows
    test={"views":np.stack([f.images,l.images],axis=1),"text":f.texts,"labels":labels}
    if source=="native":
        from native_crops import extract_native_crops
        extract_native_crops("test",lock_path=lock,expected_lock_sha256=file_hash(lock))
        ct=load_crops(rows,"test")
    else:
        ct=None
    gb=[annotated[t] for t in rows.report]
    top=predict(states,a,test,ca,ct,ga,gb,rows,score(w,test["views"],test["text"]),source,method,choice)
    if not eligible(rows,rows)[np.arange(len(top)),top].all():
        raise ValueError("Invalid TEST gallery prediction")
    original,events,graphs,_,_=baseline_records(rows,labels)
    observed=measure_labels(labels,top)
    graph_scores=np.asarray([reward(gb[j],gb[i],"all") for i,j in enumerate(top)])
    if graph_scores.shape!=(len(rows),len(GRAPH_FIELDS)) or not np.isfinite(graph_scores).all():
        raise ValueError("Official graph scoring failed")
    result=pd.DataFrame(graph_scores,columns=GRAPH_FIELDS)
    summary=pd.DataFrame([
        dict(method="Final D",**original["D"],**graphs["D"][GRAPH_FIELDS].mean().to_dict()),
        dict(method=method,**pair_summary(observed,top,rows),**result.mean().to_dict()),
    ])
    bounds=paired_ci(rows,events["D"],observed,graphs["D"].RadGraph_ER_F1.to_numpy(),
                     result.RadGraph_ER_F1.to_numpy(),protocol["bootstrap"])
    predictions=pd.DataFrame(dict(query_uid=rows.uid,top1_uid=rows.uid.iloc[top].to_numpy())).join(result)
    save_table(summary,out/"comparison.csv")
    save_table(bounds,out/"paired_95ci.csv")
    save_table(predictions,out/"top1.csv")
    print(summary.round(6).to_string(index=False),flush=True)
    print(bounds.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",choices=("native","shared"))
    run(cli.parse_args().source)
