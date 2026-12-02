"""Select report-side finding and specificity corrections using TRAIN folds."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common import (CFG, RUN, LABELS, evaluate, file_hash, final_model_info, fold_baseline_ids,
                    fold_weight, initialize, load_split, save_table, seal, setup, similarity, take,
                    top5_metrics, top_order, train_folds)
from probes import fit_probe
from ranking import diversify, specificity

PROBES = (
    dict(method="ridge",feature="concat",regularization=0.25),
    dict(method="ridge",feature="mean",regularization=0.75),
    dict(method="ridge",feature="frontal",regularization=0.35),
    dict(method="logistic",feature="concat",regularization=1.0),
)


def settings():
    result = []
    for p,mode,k,w in product(range(len(PROBES)),("agreement","evidence"),(10,20,50),(0.02,0.045,0.08)):
        result.append(dict(family="findings",probe=p,mode=mode,pool=k,weight=w))
    for mode,k,w in product(("zscore","percentile"),(10,20,50),(0.15,0.35,0.65)):
        result.append(dict(family="specificity",mode=mode,pool=k,weight=w))
    for k,w in product((10,20,50),(0.015,0.04,0.08)):
        result.append(dict(family="varied_top5",pool=k,diversity_weight=w))
    for p,k,w in product(range(len(PROBES)),(20,50),(0.025,0.07)):
        result.append(dict(family="finding_top5",probe=p,pool=k,diversity_weight=0.025,finding_weight=w))
    return [dict(id=i,**s) for i,s in enumerate(result)]


def gallery_arrays(data):
    return data["views"].cpu().numpy(),data["labels"].cpu().numpy(),data["texts"].cpu().numpy()


def infer(probe,training,query,indices):
    fit = fit_probe(training[0],training[1],**PROBES[probe])
    # No query report annotations are needed to obtain these probabilities.
    return fit.predict_proba(query[0][indices]),fit.class_prior,fit


def finding_score(probability,prior,candidate_labels,mode):
    cp,cn = ((candidate_labels==j).astype(np.float32) for j in (1,2))
    pos,neg = probability[:,:,1],probability[:,:,2]
    if mode=="evidence":
        pos = np.maximum(pos-prior[None,:,1]-0.02,0.)
        neg = np.maximum(neg-prior[None,:,2],0.)
    p = pos / (0.25+pos.sum(1,keepdims=True))
    n = neg / (0.50+neg.sum(1,keepdims=True))
    return p @ (cp-1.25*cn).T + 0.30*(n @ (cn-cp).T)


def shortlist(scores,correction,w,k,eligible,priority):
    # Use a stable order when ties straddle the shortlist boundary.
    order = priority[np.argsort(-np.where(eligible[:,priority],scores[:,priority],-np.inf),
                                axis=1,kind="stable")[:,:k]]
    result = scores.copy()
    row = np.arange(len(scores))[:,None]
    result[row,order] += 3.0+w*correction[row,order]
    return result


def allowed_on_original_axis(env):
    allowed = np.empty_like(env["allowed"])
    allowed[:,env["perm"]] = env["allowed"]
    return allowed


def select_configuration(table):
    mean = table.groupby(["id","family"],as_index=False).mean(numeric_only=True)
    anchor = mean.loc[mean.family.eq("anchor")].iloc[0]
    mean["top1_guard"] = (mean.clinical.ge(anchor.clinical-0.012)&
        mean.pos_keep.ge(anchor.pos_keep-0.018)&mean.pos_flip.le(anchor.pos_flip+0.016)&
        mean.neg_flip.le(anchor.neg_flip+0.014)&mean.concentration.le(anchor.concentration+0.036))
    mean["list_guard"] = mean.any_reversal5.le(anchor.any_reversal5+0.009)
    chosen = {}
    for kind in ("findings","specificity","varied_top5","finding_top5"):
        rows = mean.loc[mean.family.eq(kind)]
        if kind.endswith("top5"):
            rank = rows.sort_values(["list_guard","positive_coverage5","distinct_reports5"],
                                    ascending=False,kind="stable")
        else:
            rank = rows.sort_values(["top1_guard","clinical","pos_keep","concentration"],
                                    ascending=[False,False,False,True],kind="stable")
        chosen[kind] = int(rank.iloc[0].id)
    return mean,chosen


def run():
    initialize()
    out = RUN/"ranking"
    out.mkdir(parents=True,exist_ok=True)
    kinds = settings()
    seal(out/"protocol.json",dict(manifest=file_hash(CFG.manifest_path),labels=file_hash(LABELS),
        source={p:file_hash(Path(__file__).with_name(p)) for p in ("rerank.py","ranking.py","probes.py","common.py")},
        fold_weights=fold_baseline_ids(),final_checkpoint=final_model_info()["checkpoint_sha256"],
        options=kinds,probes=list(PROBES),test_access=False,
        rules="Pick best clinical under Top-1 guards, or best positive coverage at five under the list reversal guard. "
              "Eligibility and tie rule match the original project. Train folds closed before VAL."))
    rows,bank = load_split("train")
    folds = train_folds(rows,bank)
    records = []
    for f,(train_idx,valid_idx) in enumerate(folds,1):
        dest = out/f"fold{f}.csv"
        if dest.exists():
            records.append(pd.read_csv(dest))
            continue
        tr,x = take(rows,bank,train_idx)
        vr,y = take(rows,bank,valid_idx)
        env = setup(vr,y)
        allow = allowed_on_original_axis(env)
        a,b = gallery_arrays(x),gallery_arrays(y)
        orig = similarity(fold_weight(f),y,y)
        background = similarity(fold_weight(f),x,y)
        baseline_order = top_order(orig,env)[:,:5]
        groups = vr.report_group.to_numpy()
        baseline = evaluate(orig,env)
        result = [dict(id=-1,family="anchor",fold=f,**baseline,**top5_metrics(baseline_order,b[1],groups))]
        with threadpool_limits(limits=2):
            probs = {i:infer(i,a,b,slice(None)) for i in range(len(PROBES))}
            print(f"TRAIN fold {f}: fitted {len(probs)} image finding probes",flush=True)
            corrections = {(p,mode):finding_score(prob,prior,b[1],mode)
                           for p,(prob,prior,_) in probs.items() for mode in ("agreement","evidence")}
            popularity = {m:specificity(orig,background,mode=m) for m in ("zscore","percentile")}
            for s in kinds:
                family = s["family"]
                if "top5" in family:
                    kwargs = {}
                    if "probe" in s:
                        prob,prior,_ = probs[s["probe"]]
                        kwargs = dict(positive_evidence=np.maximum(prob[:,:,1]-prior[None,:,1]-0.02,0),
                                      finding_weight=s["finding_weight"])
                    order = diversify(orig,allow,b[2],b[1],groups,pool=s["pool"],
                                      diversity_weight=s["diversity_weight"],tie_order=env["perm"],**kwargs)
                    if not np.array_equal(order[:,0],baseline_order[:,0]):
                        raise ValueError("List experiment changed Top-1")
                    stats = baseline
                else:
                    corr = (corrections[s["probe"],s["mode"]] if family=="findings" else popularity[s["mode"]])
                    score = shortlist(orig,corr,s["weight"],s["pool"],allow,env["perm"])
                    order = top_order(score,env)[:,:5]
                    stats = evaluate(score,env)
                result.append(dict(id=s["id"],family=family,fold=f,**stats,**top5_metrics(order,b[1],groups)))
        frame = pd.DataFrame(result)
        save_table(frame,dest)
        print(f"TRAIN fold {f} ranked {len(kinds)} settings",flush=True)
        records.append(frame)
    table = pd.concat(records,ignore_index=True)
    save_table(table,out/"inner_folds.csv")
    mean,chosen = select_configuration(table)
    save_table(mean,out/"inner_means.csv")
    seal(out/"selection.json",dict(protocol_sha256=file_hash(out/"protocol.json"),
        configs={family:kinds[index] for family,index in chosen.items()}))
    print(f"Locked ranking settings: {chosen}",flush=True)


if __name__=="__main__":
    run()
