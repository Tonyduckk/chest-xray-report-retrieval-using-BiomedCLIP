"""Retrospective TEST confirmation for the four TRAIN-locked ranking variants."""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from common import (CFG, ROOT, RUN, evaluate, file_hash, final_model_info, final_weight, gpu,
                    initialize, load_split, read, save_table, seal, similarity, top5_metrics,
                    top_order)
from evaluate import grouped_weights, paired_intervals
from ranking import diversify, specificity
from rerank import finding_score, shortlist
from retrieval.final_model import load_final_test_table
from retrieval.report_scoring import evaluate_bertscore
from validate import bert_config

sys.path.insert(0,str(ROOT/"experiments/fusion_residual"))
from test_eval import load_test_assets, measure_labels, pair_summary, GRAPH_FIELDS


def run():
    initialize()
    lock_path = RUN/"ranking/selection.json"
    lock = read(lock_path)
    if lock["protocol_sha256"]!=file_hash(RUN/"ranking/protocol.json"):
        raise ValueError("Ranking configuration is not linked to TRAIN")
    cfgs = lock["configs"]
    probes = sorted({s["probe"] for s in cfgs.values() if "probe" in s})
    probe_paths = {i:RUN/f"finding_probe_{i}.joblib" for i in probes}
    seal(RUN/"test_protocol.json",dict(phase="retrospective fixed-config TEST",
        selection_sha256=file_hash(lock_path),val_sha256=file_hash(RUN/"val_all.csv"),
        model=final_model_info()["checkpoint_sha256"], probe_sha256={str(i):file_hash(p) for i,p in probe_paths.items()},
        source=file_hash(Path(__file__)),test_used_for_selection=False,methods=list(cfgs)))
    f,l,labels,graphs,rg_reward,_,marker = load_test_assets()
    rows = f.rows
    _,train = load_split("train")
    from torch.nn.functional import normalize
    test = {"images":normalize(gpu(0.5*f.images+0.5*l.images),dim=1),"texts":gpu(f.texts)}
    w = final_weight()
    score = similarity(w,test,test)
    bg = similarity(w,train,test)
    groups = rows.report_group.to_numpy()
    data_groups = rows.group_id.to_numpy()
    allowed = (groups[:,None]!=groups[None,:])&(data_groups[:,None]!=data_groups[None,:])
    priority = np.random.default_rng(CFG.gallery_seed).permutation(len(rows))
    env = dict(perm=priority,allowed=allowed[:,priority])
    full = np.ones_like(allowed)
    view = np.stack([f.images,l.images],axis=1)
    prob = {}
    for i,path in probe_paths.items():
        p = joblib.load(path)  # Local probe package created by validate.py.
        prob[i] = (p.predict_proba(view),p.class_prior)
    lists = {"Final_D":(top_order(score,env)[:,:5],top_order(score,env,mask=False)[:,:5])}
    for name,s in cfgs.items():
        if name.endswith("top5"):
            kwargs = {}
            if "probe" in s:
                p,prior = prob[s["probe"]]
                kwargs = dict(positive_evidence=np.maximum(p[:,:,1]-prior[None,:,1]-0.02,0),
                              finding_weight=s["finding_weight"])
            lists[name] = tuple(diversify(score,mask,f.texts,labels,groups,pool=s["pool"],
                                       diversity_weight=s["diversity_weight"],tie_order=priority,**kwargs)
                                for mask in (allowed,full))
            if not np.array_equal(lists[name][0][:,0],lists["Final_D"][0][:,0]):
                raise ValueError("Reranking the list changed Top-1")
        else:
            corr = (finding_score(*prob[s["probe"]],labels,s["mode"]) if name=="findings"
                    else specificity(score,bg,mode=s["mode"]))
            lists[name] = (top_order(shortlist(score,corr,s["weight"],s["pool"],allowed,priority),env)[:,:5],
                           top_order(shortlist(score,corr,s["weight"],s["pool"],full,priority),env,mask=False)[:,:5])
    pairs,events,points,rg,coverage,errors = {},{},{},{},{},{}
    outcomes = []
    for name,(five,ungated) in lists.items():
        top = five[:,0]
        events[name] = measure_labels(labels,top)
        stats = pair_summary(events[name],top,rows)
        stats.update(top5_metrics(five,labels,groups))
        stats["uid_r5"] = (ungated==np.arange(len(rows))[:,None]).any(1).mean()
        coverage[name] = ((labels==1)&(labels[five]==1).any(1)).sum(1)
        errors[name] = (((labels[:,None,:]==1)&(labels[five]==2))|
                        ((labels[:,None,:]==2)&(labels[five]==1))).sum((1,2))
        points[name] = stats
        picks = rows.iloc[top]
        pairs[name] = pd.DataFrame(dict(query_uid=rows.uid,top1_uid=picks.uid.to_numpy(),
                                     reference_report=rows.report,retrieved_report=picks.report.to_numpy()))
        rg[name] = np.asarray([rg_reward(graphs[o],graphs[r],"all") for o,r in
                              zip(picks.report,rows.report,strict=True)])
        stats.update(dict(zip(GRAPH_FIELDS,rg[name].mean(0),strict=True)))
        outcomes.extend(dict(method=name,query_uid=uid,**{f"rank{i+1}":rows.uid.iloc[k] for i,k in enumerate(ranks)})
                        for uid,ranks in zip(rows.uid,five,strict=True))
    cfg = bert_config()
    bert_dir = RUN/"test_bert"
    b = evaluate_bertscore(cfg,{"split":"test","report_queries":pairs},output_dir=bert_dir).set_index("method")
    expected = load_final_test_table("comparison.csv").set_index(["model","gallery"])
    for key,metric in (("clinical","clinical_score"),("pos_keep","reference_positive_preservation"),
                       ("RadGraph_ER_F1","RadGraph_ER_F1")):
        if not np.isclose(points["Final_D"][key],expected.loc[("Final","different_reports"),metric],atol=1e-8):
            raise ValueError(f"Original D TEST did not reproduce {key}")
    aux = {}
    for name in points:
        points[name]["BERTScore_F1"] = float(b.loc[name,"BERTScore_F1"])
        frame = pd.read_csv(bert_dir/f"{name}_report_scores.csv",dtype={"query_uid":str})
        if frame.query_uid.tolist()!=rows.uid.tolist():
            raise ValueError("BERTScore changed TEST row order")
        aux[name] = dict(RadGraph_ER_F1=rg[name][:,1],BERTScore_F1=frame.BERTScore_F1.to_numpy())
    if not np.isclose(points["Final_D"]["BERTScore_F1"],expected.loc[("Final","different_reports"),"BERTScore_F1"],atol=1e-5):
        raise ValueError("Original D BERTScore differs")
    output = pd.DataFrame.from_dict(points,orient="index").rename_axis("method").reset_index()
    save_table(output,RUN/"test_results.csv")
    save_table(pd.DataFrame(outcomes),RUN/"test_rankings.csv")
    weights = grouped_weights(rows)
    pden = weights @ (labels==1).sum(1)
    aden = 5*(weights @ np.isin(labels,[1,2]).sum(1))
    reported = {}
    for name in cfgs:
        intervals = paired_intervals(events[name],events["Final_D"],aux[name],aux["Final_D"],rows)
        for key,values,den in (("positive_coverage5",coverage,pden),("any_reversal5",errors,aden)):
            delta = (weights @ (values[name]-values["Final_D"]))/den
            intervals[key] = np.quantile(delta,[0.025,0.975]).tolist()
        reported[name] = {"intervals":intervals,"deltas":{
            k:float(points[name][k]-points["Final_D"][k]) for k in points[name]}}
    seal(RUN/"test_paired.json",dict(results=reported,cohort=len(rows),test_used_for_selection=False))
    print(output[["method","clinical","pos_keep","pos_flip","neg_flip","positive_coverage5",
                  "any_reversal5","concentration","RadGraph_ER_F1","BERTScore_F1"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
