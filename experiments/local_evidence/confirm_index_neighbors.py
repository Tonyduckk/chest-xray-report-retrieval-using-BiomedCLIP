"""Confirm the locked visual-metric ensemble on the historical TEST cohort."""
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from confirm import GRAPH_FIELDS, baseline_records, load_test_assets, measure_labels, pair_summary, paired_ci
from data import (CFG, ROOT, TRAIN_LABELS, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  read, save_table, score, seal)
from index_supervised_neighbors import AuxiliaryMetric, OUT, RANKING, SEEDS, rank
from neighbor_reports import clinical_reward, unit
from retrieval.final_model import FINAL_PROTOCOL_SHA256, final_model_info


@torch.inference_mode()
def infer(models, a, b, ga, gb, rows, base, policy):
    similarities = []
    for model in models:
        module = AuxiliaryMetric(len(model["vocabulary"]))
        module.load_state_dict(model["state"],strict=True)
        module.eval()
        basis = model["pca"].numpy().T
        mean = model["mean"].numpy() @ basis
        x, y = [module(torch.from_numpy(unit(bank["views"].reshape(len(bank["views"]),-1) @ basis-mean)))
                for bank in (a,b)]
        similarities.append((y @ x.T).numpy())
    n=len(ga)
    expected_graph=graph_rewards(ga+gb)[:n,n:]
    clinic=clinical_reward(a["labels"],b["labels"])
    return rank(np.mean(similarities,axis=0),expected_graph,clinic,base,eligible(rows,rows),policy)


def run():
    torch.set_num_threads(2)
    selection = read(OUT/"selection.json")
    val=pd.read_csv(OUT/"val.csv")
    eligible_models=val[(val.seed==-1)&(val.weight>=0)&(val.clinical>=.50)&(val.radgraph_er>=.35)]
    if selection["protocol_sha256"]!=file_hash(OUT/"protocol.json") or len(eligible_models)!=1:
        raise ValueError("Expected one model to meet both goals on locked VAL")
    accepted=eligible_models.iloc[0]
    i,j=int(accepted.weight),int(accepted.config)
    if selection["settings"][str(i)]!={"step":int(accepted.step),"config":j}:
        raise ValueError("Candidate does not match the TRAIN selection")
    model_paths=[OUT/f"metric_{i}_{seed}.pt" for seed in SEEDS]
    models=[torch.load(p,map_location="cpu",weights_only=True) for p in model_paths]
    tr,full=core("train")
    train_graphs=graph_bank(tr,"train")
    indices=pd.Index(tr.uid).get_indexer(selection["train_uids"])
    if (indices<0).any() or len(set(indices))!=len(indices):
        raise ValueError("Training IDs changed from the saved package")
    a={k:v[indices] for k,v in full.items()}
    ga=[train_graphs[q] for q in indices]
    vr,b=core("val")
    vg=graph_bank(vr,"val")
    weight=base_weight(device="cpu")
    val_base=score(weight,b["views"],b["text"])
    with threadpool_limits(limits=2):
        top=infer(models,a,b,ga,vg,vr,val_base,RANKING[j])
    recorded_path=OUT/f"{accepted.method}_val_pairs.csv"
    recorded=pd.read_csv(recorded_path,dtype=str)
    if recorded.query_uid.tolist()!=vr.uid.tolist() or recorded.top1_uid.tolist()!=vr.uid.iloc[top].tolist():
        raise ValueError("Frozen ensemble did not reproduce its VAL rankings")
    out=OUT/"test"
    out.mkdir(exist_ok=True)
    assets=model_paths+[OUT/"protocol.json",OUT/"selection.json",OUT/"val.csv",recorded_path,
                       CFG.manifest_path,CFG.feature_dir/"train.npz",TRAIN_LABELS,final_model_info()["checkpoint"],
                       CFG.output_dir/"runs/radgraph_guided_20261125/train_graphs.json"]
    assets += [Path(__file__).with_name(p) for p in ("confirm_index_neighbors.py","index_supervised_neighbors.py",
                                                    "neighbor_reports.py","supervised_neighbors.py","data.py","confirm.py")]
    seal(out/"protocol.json",{
        "historical_test_protocol_sha256":FINAL_PROTOCOL_SHA256,
        "selection":"Single TRAIN-selected three-seed ensemble passing both VAL gates. "
                    "Exact replayed VAL rankings before reading historical TEST.",
        "mode":accepted.method,"criterion":{"clinical":.5,"RadGraph_ER_F1":.35},
        "val":{"clinical":float(accepted.clinical),"RadGraph_ER_F1":float(accepted.radgraph_er)},
        "ranking":list(RANKING[j]),"assets":{p.relative_to(ROOT).as_posix():file_hash(p) for p in assets},
    })
    frontal,lateral,labels,tagged,reward,protocol,_=load_test_assets()
    rows=frontal.rows
    test={"views":np.stack([frontal.images,lateral.images],axis=1),"text":frontal.texts,"labels":labels}
    gb=[tagged[s] for s in rows.report]
    base=score(weight,test["views"],test["text"])
    with threadpool_limits(limits=2):
        chosen=infer(models,a,test,ga,gb,rows,base,RANKING[j])
    if not eligible(rows,rows)[np.arange(len(chosen)),chosen].all():
        raise ValueError("A TEST candidate was outside the eligible gallery")
    original,orig_event,orig_graph,_,_=baseline_records(rows,labels)
    events=measure_labels(labels,chosen)
    values=np.asarray([reward(gb[b],gb[a],"all") for a,b in enumerate(chosen)])
    if values.shape!=(len(rows),len(GRAPH_FIELDS)) or not np.isfinite(values).all():
        raise ValueError("Corrupt RadGraph outputs")
    graph=pd.DataFrame(values,columns=GRAPH_FIELDS)
    observations=pd.DataFrame([
        dict(method="Final D",**original["D"],**orig_graph["D"][GRAPH_FIELDS].mean().to_dict()),
        dict(method="three_metric_ensemble",**pair_summary(events,chosen,rows),**graph.mean().to_dict()),
    ])
    ci=paired_ci(rows,orig_event["D"],events,orig_graph["D"].RadGraph_ER_F1.to_numpy(),
                 graph.RadGraph_ER_F1.to_numpy(),protocol["bootstrap"])
    predictions=pd.DataFrame(dict(query_uid=rows.uid,top1_uid=rows.uid.iloc[chosen].to_numpy())).join(graph)
    save_table(observations,out/"comparison.csv")
    save_table(ci,out/"paired_95ci.csv")
    save_table(predictions,out/"top1.csv")
    print(observations.round(6).to_string(index=False),flush=True)
    print(ci.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
