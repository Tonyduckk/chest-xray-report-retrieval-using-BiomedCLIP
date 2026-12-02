"""Confirm the locked regional phrase ranker on the historical IU X-Ray TEST set."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import ROOT, core, eligible, file_hash, graph_bank, save_table, seal, stats, graph_rewards
from localized_phrases import local_cache
from prepare_test_regions import extract_test_regions
from replay_localized_phrases import FAMILY, OUT, load_unscoped
from retrieval.final_model import FINAL_PROTOCOL_SHA256
from confirm import GRAPH_FIELDS, baseline_records, load_test_assets, measure_labels, pair_summary, paired_ci


def run():
    torch.set_num_threads(2)
    val = pd.read_csv(OUT/"val.csv").set_index("method")
    qualifying = val[(val.clinical>=.50)&(val.radgraph_er>=.35)].copy()
    qualifying["margin"]=np.minimum((qualifying.clinical-.50)/.045,(qualifying.radgraph_er-.35)/.04)
    if qualifying.empty or qualifying.sort_values("margin",ascending=False).index[0]!=FAMILY:
        raise ValueError("Frozen unscoped phrase model was not the best qualifying VAL setting")
    ranker=load_unscoped()
    vr,b=core("val")
    vg=graph_bank(vr,"val")
    top=ranker.retrieve(b["views"],local_cache(vr,"val"),vr,vr,b["text"],b["labels"],vg)
    measured,pairs,_,_=stats(top,vr,b["labels"],graph_rewards(vg),b["teacher"])
    source=OUT/f"{FAMILY}_val_pairs.csv"
    recorded=pd.read_csv(source,dtype={"query_uid":str,"top1_uid":str})
    if (not recorded[["query_uid","top1_uid"]].equals(pairs[["query_uid","top1_uid"]])
            or any(not np.isclose(v,val.loc[FAMILY,k],atol=1e-8,rtol=0) for k,v in measured.items())):
        raise ValueError("The locked phrase head did not fully reproduce VAL")
    out=OUT/"test"
    out.mkdir(exist_ok=True)
    files=[OUT/name for name in ("protocol.json","selection.json","phrase_heads.joblib","val.csv")]
    files.append(source)
    files += [Path(__file__).with_name(name) for name in ("confirm_localized_phrases.py",
              "replay_localized_phrases.py","localized_phrases.py","prepare_test_regions.py","data.py",
              "utility_calibration.py","confirm.py")]
    lock=out/"protocol.json"
    seal(lock,{
        "selected_on":"val","eligible_for_test":True,"method":FAMILY,
        "historical_test_protocol_sha256":FINAL_PROTOCOL_SHA256,
        "selection":"Before TEST, reproduce VAL exactly and lock the regional phrase candidate with "
                    "the larger simultaneous standardized VAL margin, with concentration reported.",
        "val":{"clinical":measured["clinical"],"RadGraph_ER_F1":measured["radgraph_er"]},
        "criteria":{"clinical":.50,"RadGraph_ER_F1":.35},
        "assets":{f.relative_to(ROOT).as_posix():file_hash(f) for f in files},
        "package":ranker.provenance,
    })
    region_path=extract_test_regions(lock,file_hash(lock))
    f,l,labels,graphs,reward,protocol,_=load_test_assets()
    rows=f.rows
    with np.load(region_path,allow_pickle=False) as payload:
        if payload["uids"].tolist()!=rows.uid.tolist():
            raise ValueError("Image region order differs from the historical cohort")
        image=np.stack([f.images,l.images],axis=1)
        labels_g=[graphs[text] for text in rows.report]
        top=ranker.retrieve(image,payload["regions"],rows,rows,f.texts,labels,labels_g)
    if not eligible(rows,rows)[np.arange(len(top)),top].all():
        raise ValueError("A prediction is outside the fixed historical gallery")
    original,old_events,old_graph,_,_=baseline_records(rows,labels)
    events=measure_labels(labels,top)
    values=np.asarray([reward(labels_g[j],labels_g[i],"all") for i,j in enumerate(top)])
    if values.shape!=(len(rows),len(GRAPH_FIELDS)) or not np.isfinite(values).all():
        raise ValueError("Historical RadGraph scoring failed")
    result=pd.DataFrame(values,columns=GRAPH_FIELDS)
    summary=pd.DataFrame([
        dict(method="Final D",**original["D"],**old_graph["D"][GRAPH_FIELDS].mean().to_dict()),
        dict(method=FAMILY,**pair_summary(events,top,rows),**result.mean().to_dict()),
    ])
    ci=paired_ci(rows,old_events["D"],events,old_graph["D"].RadGraph_ER_F1.to_numpy(),
                 result.RadGraph_ER_F1.to_numpy(),protocol["bootstrap"])
    estimates=pd.DataFrame(dict(query_uid=rows.uid,top1_uid=rows.uid.iloc[top].to_numpy())).join(result)
    save_table(summary,out/"comparison.csv")
    save_table(ci,out/"paired_95ci.csv")
    save_table(estimates,out/"top1.csv")
    print(summary.round(6).to_string(index=False),flush=True)
    print(ci.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
