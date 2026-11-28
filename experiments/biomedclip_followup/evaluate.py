"""One readout of the locked TRAIN choices on historical VAL, including paired uncertainty."""
import json
import shutil
from dataclasses import replace
from pathlib import Path

from prepare import CFG, OUT, write_json
import numpy as np
import pandas as pd
import torch

from design import SEEDS
from metrics import evaluate, event_score, setup
from model import Retriever, eligible, gpu, inputs, score
from refine import EXTRA, TITLES, adjusted, terms
from retrieval.final_model import final_model_info, load_final_model
from retrieval.radgraph import score_radgraph
from retrieval.report_scoring import evaluate_bertscore
from retrieval.utils import file_hash
from search import frozen_weights, get_bank, initialize, save_table


def verify_full_run(directory=OUT):
    lock_path=directory/"selection_lock.json"
    completion=json.loads((directory/"full_fit.json").read_text(encoding="utf8"))
    assert completion["selection_sha256"] == file_hash(lock_path)
    assert all(file_hash(directory/k)==v for k,v in completion["files"].items())
    lock=json.loads(lock_path.read_text(encoding="utf8"))
    assert lock["protocol_sha256"]==file_hash(directory/"protocol.json")
    return lock


def load_checkpoint(family,seed,frozen):
    directory=EXTRA if family in TITLES else OUT
    path=directory/"models"/family
    package=torch.load(path/f"seed{seed}.pt",map_location="cpu",weights_only=True)
    assert package["selection_sha256"]==file_hash(directory/"selection_lock.json")
    model=Retriever(package.get("base",package["spec"]),frozen).cuda()
    model.load_state_dict(package["model"])
    support=torch.load(path/"support.pt",map_location="cuda",weights_only=True)
    return model,support,package


def grouped_weights(rows):
    codes, names=pd.factorize(rows.group_id,sort=True)
    assert (codes>=0).all()
    rng=np.random.default_rng(44712026)
    weights=rng.multinomial(len(names),np.full(len(names),1/len(names)),size=6000)
    return weights[:,codes].astype(np.float64)


def paired_intervals(count_a,count_b,aux_a,aux_b,rows,level=0.95):
    w=grouped_weights(rows)
    total_a,total_b=w@count_a,w@count_b
    def rates(counts):
        p,n,pk,nk,pf,nf=counts.T
        return dict(clinical=event_score(counts),pos_keep=pk/p,neg_keep=nk/n,pos_flip=pf/p,neg_flip=nf/n)
    a,b=rates(total_a),rates(total_b)
    result={}
    for k in a:
        result[k]=np.quantile(a[k]-b[k],[(1-level)/2,(1+level)/2]).tolist()
    for k in aux_a:
        dif=w@(aux_a[k]-aux_b[k])/w.sum(1)
        result[k]=np.quantile(dif,[(1-level)/2,(1+level)/2]).tolist()
    return result


def main():
    initialize()
    lock=verify_full_run()
    extra_lock=verify_full_run(EXTRA)
    frozen=frozen_weights()
    rows,bank=get_bank("val",frozen)
    env=setup(rows,bank)
    stats,frames,events,aux={},{},{},{}
    directory=OUT/"validation"
    directory.mkdir(exist_ok=True)
    def add(name,scores):
        stats[name],frames[name],events[name],teachers=evaluate(scores,env,details=True)
        aux[name]={"teacher":teachers}

    existing_rows,scores=load_final_model(device="cuda").score_cached_queries(split="val")
    assert rows.uid.equals(existing_rows.uid)
    add("deployed",scores)
    old=final_model_info()
    assert abs(stats["deployed"]["clinical"]-old["validation"]["clinical_score"])<1e-8
    for family,config in {**lock["configs"],**extra_lock["configs"]}.items():
        prepared=inputs(bank,config["spec"])
        for seed in SEEDS:
            model,support,pack=load_checkpoint(family,seed,frozen)
            assert pack["step"]==config["step"] and pack["spec"]==config["spec"]
            name=f"{family}__{seed}"
            if family in TITLES:
                original,clinical=terms(model,prepared,support)
                filtered=adjusted(original,clinical,pack["spec"],gpu(eligible(rows,rows)))
                add(name,filtered.cpu().numpy())
                full=adjusted(original,clinical,pack["spec"]).cpu().numpy()
                perm=env["perm"]
                order=perm[np.argsort(-full[:,perm],axis=1,kind="stable")[:,:5]]
                stats[name]["uid_r5"]=(order==np.arange(len(rows))[:,None]).any(1).mean()
            else:
                add(name,score(model,prepared,support).cpu().numpy())
    print(f"VAL: {len(frames)} checkpoint outcomes on {len(rows)} queries; computing report metrics",flush=True)
    rad=score_radgraph(CFG,frames)
    # Treat the existing shared BERTScore cache as read-only. All new evaluations go in this run.
    # Keep the isolated cache path short enough for the native Windows file APIs.
    bcfg=replace(CFG,output_dir=CFG.output_dir/"evalcache/b22",bertscore_batch_size=12)
    source=CFG.output_dir/"report_metrics"
    dest=bcfg.output_dir/"report_metrics"
    for protocol in source.glob("*/protocol.json"):
        target=dest/protocol.parent.name
        target.mkdir(parents=True,exist_ok=True)
        for name in ("protocol.json","pairs.json"):
            if (protocol.parent/name).is_file() and not (target/name).exists():
                shutil.copyfile(protocol.parent/name,target/name)
    bert=evaluate_bertscore(bcfg,{"split":"val","report_queries":frames},output_dir=directory/"bertscore")
    scores_table=pd.DataFrame.from_dict(stats,orient="index").rename_axis("method").reset_index()
    scores_table=scores_table.merge(bert[["method","BERTScore_F1"]],on="method",validate="1:1")
    scores_table=scores_table.merge(pd.DataFrame(rad.to_dict("records")),on="method",validate="1:1")
    scores_table["family"]=[k.split("__")[0] for k in scores_table.method]
    scores_table["seed"]=[int(k.split("__")[-1]) if "__" in k else 42 for k in scores_table.method]
    save_table(scores_table,directory/"all_seeds.csv")
    avg=scores_table.groupby("family",sort=False).mean(numeric_only=True).drop(columns="seed")
    avg["clinical_sd"]=scores_table.groupby("family").clinical.std()
    avg["clinical_delta_vs_matched"]=avg.clinical-avg.loc["control","clinical"]
    save_table(avg.reset_index(),directory/"family_means.csv")
    for key in frames:
        f=pd.read_csv(directory/"bertscore"/f"{key}_report_scores.csv",dtype={"query_uid":str})
        assert f.query_uid.tolist()==rows.uid.tolist()
        rg=rad.attrs["per_query"][key]
        aux[key].update(BERTScore_F1=f.BERTScore_F1.to_numpy(),RadGraph_ER_F1=rg.RadGraph_ER_F1.to_numpy())
    decisions={}
    stratified=[]
    for stage,nominated in (("primary",lock["nominated"]),("refinement",extra_lock["nominated"])):
        if nominated is None:
            decisions[stage]={"nomination":None,"promote":False}
            continue
        decision={"nomination":nominated}
        challenger=f"{nominated}__42"
        table=scores_table.set_index("method")
        a,b=table.loc[challenger],table.loc["deployed"]
        ci=paired_intervals(events[challenger],events["deployed"],aux[challenger],aux["deployed"],rows)
        ci_vs_matched=paired_intervals(events[challenger],events["control__42"],aux[challenger],aux["control__42"],rows)
        simultaneous=paired_intervals(events[challenger],events["deployed"],aux[challenger],aux["deployed"],rows,level=0.975)
        gates=dict(paired_clinical_gain=bool(ci["clinical"][0]>0),
                   repeat_mean_above_control=bool(avg.loc[nominated,"clinical"]>avg.loc["control","clinical"]),
                   radgraph_maintained=bool(a.RadGraph_ER_F1>=b.RadGraph_ER_F1),
                   bertscore_maintained=bool(a.BERTScore_F1>=b.BERTScore_F1),
                   uid_concentration_no_higher=bool(a.concentration<=b.concentration))
        decision.update(promote=all(gates.values()) and simultaneous["clinical"][0]>0,
                        original_gates_pass=all(gates.values()),gates=gates,ci_vs_deployed=ci,
                        clinical_ci_975=simultaneous["clinical"],
                        ci_vs_matched_seed42=ci_vs_matched,
                        paired_seed_deltas=[float(table.loc[f"{nominated}__{s}","clinical"]-
                                                  table.loc[f"control__{s}","clinical"]) for s in SEEDS])
        # A predefined descriptive split: reports with and without any positive reference observation.
        decisions[stage]=decision
        for name in ("deployed","control__42",challenger):
            for tag,mask in (("has_positive",events[name][:,0]>0),("no_positive",events[name][:,0]==0)):
                total=events[name][mask].sum(0)
                stratified.append(dict(method=name,subset=tag,n=int(mask.sum()),
                   pos_keep=float(total[2]/total[0]) if total[0] else None,neg_keep=float(total[3]/total[1]),
                   RadGraph_ER_F1=float(aux[name]["RadGraph_ER_F1"][mask].mean()),
                   BERTScore_F1=float(aux[name]["BERTScore_F1"][mask].mean())))
    save_table(pd.DataFrame(stratified).drop_duplicates(),directory/"subgroups.csv")
    write_json(directory/"decision.json",decisions)
    print(json.dumps({k:(v["nomination"],v["promote"]) for k,v in decisions.items()}),flush=True)


if __name__=="__main__":
    main()
