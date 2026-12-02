"""Compare locked retrieval variants with the original Final D on historical VAL."""
from dataclasses import replace
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from common import (CFG, RUN, evaluate, file_hash, final_model_info, final_weight, initialize,
                    load_split, read, save_table, seal, setup, similarity, top5_metrics, top_order)
from evaluate import grouped_weights, paired_intervals
from metrics import summarize
from ranking import diversify, specificity
from rerank import gallery_arrays, infer, finding_score, shortlist, allowed_on_original_axis
from retrieval.final_model import load_final_model
from retrieval.radgraph import score_radgraph
from retrieval.report_scoring import evaluate_bertscore

ENDPOINTS = (
    "clinical","pos_keep","neg_keep","pos_flip","neg_flip","concentration","unique",
    "positive_coverage5","any_reversal5","distinct_reports5","uid_r5",
    "RadGraph_ER_F1","RadGraph_complete_F1","BERTScore_F1",
)


def bert_config():
    cfg = replace(CFG,output_dir=CFG.output_dir/"evalcache/find26",bertscore_batch_size=12)
    for name in ("report_metrics","evalcache/f30/report_metrics","evalcache/b22/report_metrics",
                 "evalcache/rg25/report_metrics"):
        for protocol in (CFG.output_dir/name).glob("*/protocol.json"):
            dest = cfg.output_dir/"report_metrics"/protocol.parent.name
            dest.mkdir(parents=True,exist_ok=True)
            for f in ("protocol.json","pairs.json"):
                source = protocol.parent/f
                if source.exists() and not (dest/f).exists():
                    shutil.copyfile(source,dest/f)
    return cfg


def prepare_locks():
    directories = [RUN/"adapt", RUN/"ranking"]
    for d in directories:
        lock = read(d/"selection.json")
        if lock["protocol_sha256"]!=file_hash(d/"protocol.json"):
            raise ValueError("Configuration differs from TRAIN selection")
    manifest = dict(
        selected_adapters=file_hash(directories[0]/"selection.json"),
        selected_rankers=file_hash(directories[1]/"selection.json"),
        cohort="historical VAL", no_test_access=True,
        note="Top-1 clinical/preservation and reversal rates, RadGraph, BERTScore and concentration; "
             "separate positive coverage and polarity errors across five retrieved reports. "
             "Treat all intervals as descriptive paired comparisons.",
        source=file_hash(Path(__file__)),
    )
    seal(RUN/"readout_protocol.json",manifest)


def main():
    initialize()
    prepare_locks()
    _,train = load_split("train")
    rows,val = load_split("val")
    env = setup(rows,val)
    train_arrays = gallery_arrays(train)
    val_arrays = gallery_arrays(val)
    labels,gallery = val_arrays[1:]
    groups = rows.report_group.to_numpy()
    allow = allowed_on_original_axis(env)
    no_filter = np.ones_like(allow)
    w = final_weight()
    base = similarity(w,val,val)
    old_rows,old_scores = load_final_model(device="cuda").score_cached_queries(split="val")
    if not rows.uid.equals(old_rows.uid) or not np.allclose(base,old_scores,atol=1e-6):
        raise ValueError("The original D was not reproduced from its projection")

    summaries,frames,events,aux,coverage = [],{},{},{},{}

    def add(name,family,step,seed,order,uid_order):
        top = order[:,0]
        summary,events[name],teacher = summarize(top,env)
        summary.update(top5_metrics(order,labels,groups))
        summary["uid_r5"] = (uid_order[:,:5]==np.arange(len(rows))[:,None]).any(1).mean()
        aux[name] = {"teacher":teacher}
        coverage[name] = ((labels==1)&(labels[order[:,:5]]==1).any(1)).sum(1)
        frames[name] = pd.DataFrame(dict(query_uid=rows.uid,top1_uid=rows.uid.iloc[top].to_numpy(),
                                        reference_report=rows.report,retrieved_report=rows.report.iloc[top].to_numpy()))
        summaries.append(dict(key=name,family=family,step=step,seed=seed,**summary))

    base_five = top_order(base,env)[:,:5]
    add("Final_D","Final_D",0,42,base_five,top_order(base,env,mask=False)[:,:5])
    if abs(summaries[0]["clinical"]-final_model_info()["validation"]["clinical_score"])>1e-8:
        raise ValueError("Historical D metrics differ")
    selection = read(RUN/"ranking/selection.json")["configs"]
    probe_ids = sorted({s["probe"] for s in selection.values() if "probe" in s})
    fitted = {i:infer(i,train_arrays,val_arrays,slice(None)) for i in probe_ids}
    for key,(_,_,probe) in fitted.items():
        path = RUN/f"finding_probe_{key}.joblib"
        joblib.dump(probe,path)
    background = similarity(w,train,val)
    for name,s in selection.items():
        if name.endswith("top5"):
            kwargs = {}
            if "probe" in s:
                p,prior,_ = fitted[s["probe"]]
                kwargs = dict(positive_evidence=np.maximum(p[:,:,1]-prior[None,:,1]-0.02,0),
                              finding_weight=s["finding_weight"])
            order = diversify(base,allow,gallery,labels,groups,pool=s["pool"],
                              diversity_weight=s["diversity_weight"],tie_order=env["perm"],**kwargs)
            full = diversify(base,no_filter,gallery,labels,groups,pool=s["pool"],
                              diversity_weight=s["diversity_weight"],tie_order=env["perm"],**kwargs)
            if not np.array_equal(order[:,0],base_five[:,0]):
                raise ValueError("List strategy changed the first result")
        else:
            if name=="findings":
                p,prior,_ = fitted[s["probe"]]
                correction = finding_score(p,prior,labels,s["mode"])
            else:
                correction = specificity(base,background,mode=s["mode"])
            order = top_order(shortlist(base,correction,s["weight"],s["pool"],allow,env["perm"]),env)[:,:5]
            full = top_order(shortlist(base,correction,s["weight"],s["pool"],no_filter,env["perm"]),env,
                             mask=False)[:,:5]
        add(name,name,0,42,order,full)
    out = RUN/"adapt"
    complete = read(out/"complete.json")
    if complete["selection_sha256"]!=file_hash(out/"selection.json"):
        raise ValueError("Training artifacts differ from the lock")
    for filename,digest in complete["files"].items():
        path = out/filename
        if file_hash(path)!=digest:
            raise ValueError(f"Unexpected weight file {filename}")
        package = torch.load(path,map_location="cuda",weights_only=True)
        scores = similarity(package["weight"],val,val)
        add(path.stem,package["family"],package["step"],package["seed"],top_order(scores,env)[:,:5],
            top_order(scores,env,mask=False)[:,:5])
    print(f"Scored {len(frames)} locked choices on the same historical VAL",flush=True)
    graph = score_radgraph(CFG,frames)
    bert_dir = RUN/"bert"
    bert = evaluate_bertscore(bert_config(),{"split":"val","report_queries":frames},output_dir=bert_dir)
    graph_means = pd.DataFrame(graph.to_dict("records")).rename(columns={"method":"key"})
    bert_means = bert[["method","BERTScore_F1"]].rename(columns={"method":"key"})
    values = pd.DataFrame(summaries).merge(graph_means,on="key",validate="one_to_one")
    values = values.merge(bert_means,on="key",validate="one_to_one")
    save_table(values,RUN/"val_all.csv")
    group = values.groupby(["family","step"],sort=False)
    means = group.mean(numeric_only=True).drop(columns="seed")
    means["seed_count"] = group.size()
    means["clinical_sd"] = group.clinical.std()
    save_table(means.reset_index(),RUN/"val_means.csv")

    bas = "Final_D"
    count_weight = grouped_weights(rows)
    denominator = count_weight @ events[bas][:,0]
    def content(key):
        report = pd.read_csv(bert_dir/f"{key}_report_scores.csv",dtype={"query_uid":str})
        if report.query_uid.tolist()!=rows.uid.tolist():
            raise ValueError("BERTScore changed row order")
        graph_rows = graph.attrs["per_query"][key]
        return dict(**aux[key],RadGraph_ER_F1=graph_rows.RadGraph_ER_F1.to_numpy(),
                    BERTScore_F1=report.BERTScore_F1.to_numpy())
    baseline = content(bas)
    deltas = {}
    for row in values.loc[values.seed.eq(42)&values.key.ne(bas)].itertuples():
        key = row.key
        intervals = paired_intervals(events[key],events[bas],content(key),baseline,rows)
        diff_coverage = (count_weight @ (coverage[key]-coverage[bas]))/denominator
        intervals["positive_coverage5"] = np.quantile(diff_coverage,[0.025,0.975]).tolist()
        point = values.set_index("key")
        deltas[key] = dict(intervals=intervals,
            deltas={metric:float(point.loc[key,metric]-point.loc[bas,metric]) for metric in ENDPOINTS})
    seal(RUN/"paired.json",dict(comparison="seed 42 versus original D on historical VAL",results=deltas))
    print(means[["clinical","pos_keep","concentration","positive_coverage5","any_reversal5",
                 "RadGraph_ER_F1","BERTScore_F1"]].round(4).to_string(),flush=True)


if __name__=="__main__":
    main()
