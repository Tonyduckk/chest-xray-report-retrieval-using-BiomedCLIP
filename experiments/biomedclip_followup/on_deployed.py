"""Exploratory paired transfer: freeze the actual historical W and reuse TRAIN-locked settings."""
from dataclasses import replace
import json
from pathlib import Path

from prepare import CFG, OUT, write_json
import numpy as np
import pandas as pd
import torch

from evaluate import load_checkpoint, paired_intervals, verify_full_run
from metrics import evaluate, setup
from model import eligible, gpu, inputs, score
from refine import EXTRA, TITLES, adjusted, terms
from retrieval.final_model import final_model_info
from retrieval.radgraph import score_radgraph
from retrieval.report_scoring import evaluate_bertscore
from retrieval.utils import file_hash
from search import frozen_weights, get_bank, initialize, save_table


# These interventions can be applied without changing W or fitting any parameters on VAL.
TRANSFER=("control","view_weight","whole_frame","patch_mean","sections","neighbor","hub_penalty",
          "clinical_axes","gentle_axes","shortlist_axes","bounded_axes")


@torch.inference_mode()
def main():
    initialize()
    original=verify_full_run()
    extra=verify_full_run(EXTRA)
    info=final_model_info()
    out=OUT/"fixed_W"
    out.mkdir(exist_ok=True)
    manifest=dict(role="Exploratory after the prior VAL readout; no new tuning or promotion.",
                  settings={f:{**original["configs"],**extra["configs"]}[f] for f in TRANSFER},
                  deployed=info["checkpoint_sha256"],source=file_hash(Path(__file__)))
    write_json(out/"protocol.json",manifest)
    w=torch.load(info["checkpoint"],map_location="cuda",weights_only=True)["state_dict"]["adapter.projection.weight"]
    frozen=frozen_weights()
    rows,bank=get_bank("val",frozen)
    env=setup(rows,bank)
    mask=gpu(eligible(rows,rows))
    frames,events,aux,summary={},{},{},{}
    for family in TRANSFER:
        model,support,pack=load_checkpoint(family,42,frozen)
        model.w.weight.copy_(w)
        prepared=inputs(bank,pack["spec"])
        if family in TITLES:
            base,clinical=terms(model,prepared,support)
            filtered=adjusted(base,clinical,pack["spec"],mask)
            full=adjusted(base,clinical,pack["spec"])
        else:
            filtered=full=score(model,prepared,support)
        stats,frames[family],events[family],tc=evaluate(filtered.cpu().numpy(),env,details=True)
        perm=env["perm"]
        order=perm[np.argsort(-full.cpu().numpy()[:,perm],axis=1,kind="stable")[:,:5]]
        stats["uid_r5"]=float((order==np.arange(len(rows))[:,None]).any(1).mean())
        summary[family]=stats
        aux[family]={"teacher":tc}
    assert abs(summary["control"]["clinical"]-info["validation"]["clinical_score"])<1e-8
    original_pairs=pd.read_csv(OUT/"validation/bertscore/deployed_report_scores.csv",dtype={"top1_uid":str})
    assert frames["control"].top1_uid.tolist()==original_pairs.top1_uid.tolist()
    rad=score_radgraph(CFG,frames)
    bcfg=replace(CFG,output_dir=CFG.output_dir/"evalcache/b22",bertscore_batch_size=12)
    bert=evaluate_bertscore(bcfg,{"split":"val","report_queries":frames},output_dir=out/"bertscore")
    tab=pd.DataFrame.from_dict(summary,orient="index").rename_axis("method").reset_index()
    tab=tab.merge(bert[["method","BERTScore_F1"]],on="method").merge(pd.DataFrame(rad.to_dict("records")),on="method")
    intervals={}
    for family in TRANSFER:
        frame=pd.read_csv(out/"bertscore"/f"{family}_report_scores.csv")
        aux[family].update(BERTScore_F1=frame.BERTScore_F1.to_numpy(),
                           RadGraph_ER_F1=rad.attrs["per_query"][family].RadGraph_ER_F1.to_numpy())
        intervals[family]=paired_intervals(events[family],events["control"],aux[family],aux["control"],rows)
    tab["delta_clinical"]=tab.clinical-summary["control"]["clinical"]
    tab["ci95_low"]=[intervals[f]["clinical"][0] for f in tab.method]
    tab["ci95_high"]=[intervals[f]["clinical"][1] for f in tab.method]
    save_table(tab,out/"results.csv")
    write_json(out/"paired_intervals.json",intervals)
    print(tab[["method","clinical","delta_clinical","RadGraph_ER_F1","BERTScore_F1","concentration"]].round(4).to_string(index=False))


if __name__=="__main__":
    main()
