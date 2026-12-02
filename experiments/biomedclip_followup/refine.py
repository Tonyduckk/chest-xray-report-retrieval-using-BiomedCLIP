"""TRAIN-only refinement of the clinical/semantic trade-off, locked before the outer readout."""
import json
from pathlib import Path

from prepare import OUT, write_json
import numpy as np
import pandas as pd
import torch

from design import SEEDS
from metrics import evaluate, setup
from model import Retriever, eligible, fit_support, gpu, inputs, select, unit
from retrieval.utils import file_hash
from search import fit, frozen_weights, get_bank, grouped_folds, initialize, save_table


TITLES={"gentle_axes":"Reduced influence of learned clinical projections",
        "shortlist_axes":"Clinical reranking within a semantic shortlist",
        "bounded_axes":"Clipped clinical score adjustment",
        "seed_soup":"Average of three independently trained linear projections"}
EXTRA=OUT/"tradeoff"
SOUP_OFFSETS=(0,100,200)


def variants():
    configs=[]
    for base in ("control","polarity_cost"):
        for strength,shrink in ((0.018,0.1),(0.038,0.18),(0.06,0.10),(0.1,0.35)):
            configs.append(dict(family="gentle_axes",base=base,axes=strength,ridge=shrink))
        for k in (4,12,32):
            for strength in (0.07,0.17):
                configs.append(dict(family="shortlist_axes",base=base,k=k,axes=strength,ridge=0.18))
        for cap in (0.004,0.012,0.025):
            configs.append(dict(family="bounded_axes",base=base,cap=cap,axes=0.16,ridge=0.25))
        configs.append(dict(family="seed_soup",base=base))
    return [dict(id=f"t{i:02}",**s) for i,s in enumerate(configs,1)]


def average_states(states):
    return {name:torch.stack([state[name] for state in states]).mean(0) for name in states[0]}


@torch.no_grad()
def terms(model,prepared,support):
    model.eval()
    original=model.image(prepared,slice(None)) @ prepared["texts"].T
    if not support:
        return original,None
    qx, qy, qw=support["q"]
    rx, ry, rw=support["r"]
    raw=unit(prepared["views"].mean(1))
    clinical=((raw-qx) @ qw+qy) @ ((prepared["texts"]-rx) @ rw+ry).T
    return original,clinical


def adjusted(original,clinical,setting,allowed=None):
    if clinical is None:
        return original
    correction=setting["axes"]*clinical
    if "cap" in setting:
        # Centre the correction at the average over this query's eligible gallery.
        # A per-query constant changes no unbounded rank, but sets the clip centre.
        if allowed is None:
            center=correction.mean(1,keepdim=True)
        else:
            center=(correction*allowed).sum(1,keepdim=True)/allowed.sum(1,keepdim=True)
        correction=(correction-center).clamp(-setting["cap"],setting["cap"])
    if "k" in setting:
        base=original if allowed is None else original.masked_fill(~allowed,-torch.inf)
        cutoff=base.topk(min(setting["k"],base.shape[1]),dim=1).values[:,-1:]
        chosen=base>=cutoff
        if allowed is not None:
            chosen=chosen & allowed
        # Keep the whole original shortlist above the remaining reports for R@5 and output.
        # The within-shortlist ranking equals base cosine + clinical correction.
        # A deterministic row offset preserves both selected and unselected within-group scores.
        shift=2*(original.abs().amax(1,keepdim=True)+correction.abs().amax(1,keepdim=True))+1
        return torch.where(chosen,original+correction+shift,original)
    return original+correction


def run():
    initialize()
    parent_path=OUT/"selection_lock.json"
    parent=json.loads(parent_path.read_text(encoding="utf8"))
    frozen=frozen_weights()
    rows,bank=get_bank("train",frozen)
    folds=grouped_folds(rows,bank["labels"])
    specs=variants()
    EXTRA.mkdir(exist_ok=True)
    protocol=dict(origin="TRAIN folds only. The first search's strongest clinical axes exceeded its semantic guard.",
        parent_lock=file_hash(parent_path),specs=specs,seed_offsets=SOUP_OFFSETS,
        selection="Use the locked step of the relevant base. Global maximum mean TRAIN-fold clinical across "
                  "every configuration satisfying the original positive, teacher, and concentration guards. "
                  "Also show the best eligible config per family; if none is eligible, show its best as descriptive. "
                  "Same gates as original for confirmation; also require a 97.5% paired clinical interval above zero "
                  "to account conservatively for the two nominations before recommending replacement.",
        source=file_hash(Path(__file__)),test_access=False)
    protocol_path=EXTRA/"protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text(encoding="utf8"))==json.loads(json.dumps(protocol))
    else:
        if (OUT/"validation"/"all_seeds.csv").exists():
            raise ValueError("Supplementary protocol must predate VAL readout")
        write_json(protocol_path,protocol)
    records=[]
    for i,(tr,va) in enumerate(folds,1):
        file=EXTRA/f"fold{i}.csv"
        if file.exists():
            records.extend(pd.read_csv(file).to_dict("records"))
            continue
        a,b=select(bank,gpu(tr)),select(bank,gpu(va))
        ar,br=rows.iloc[tr].reset_index(drop=True),rows.iloc[va].reset_index(drop=True)
        prepared=inputs(b,{})
        env=setup(br,b)
        allowed=gpu(eligible(br,br))
        result=[]
        memo={}
        for base in ("control","polarity_cost"):
            config=parent["configs"][base]
            setting,step=config["spec"],config["step"]
            trained=[]
            for offset in SOUP_OFFSETS:
                model,states=fit(setting,42+offset,ar,a,frozen,[step],f"fold{i}",memo)
                trained.append(states[step])
            for s in [s for s in specs if s["base"]==base]:
                model.load_state_dict(average_states(trained) if s["family"]=="seed_soup" else trained[0])
                support=fit_support(a,ar,s)
                original,clinical=terms(model,prepared,support)
                scores=adjusted(original,clinical,s,allowed)
                result.append(dict(fold=i,family=s["family"],id=s["id"],base=base,step=step,
                                   **evaluate(scores.cpu().numpy(),env)))
        save_table(pd.DataFrame(result),file)
        records.extend(result)
        print(f"trade-off fold {i} complete",flush=True)
    means=pd.DataFrame(records).groupby(["family","id","base","step"],sort=False,as_index=False).mean(numeric_only=True)
    base=pd.read_csv(OUT/"inner_selection.csv").query("family=='control'").iloc[0]
    means["guard_pass"]=(means.pos_keep.ge(base.pos_keep-0.02)&means.teacher.ge(base.teacher-0.003)
                         &means.concentration.le(base.concentration+0.03))
    means=means.sort_values(["guard_pass","clinical"],ascending=False,kind="stable")
    save_table(means,EXTRA/"inner_candidates.csv")
    selected=means.drop_duplicates("family")
    save_table(selected,EXTRA/"inner_selection.csv")
    lookup={s["id"]:s for s in specs}
    nominee=means[means.guard_pass].iloc[0].family if means.guard_pass.any() else None
    lock=dict(protocol_sha256=file_hash(protocol_path),nominated=nominee,
        configs={r.family:dict(spec=lookup[r.id],step=int(r.step),base_config=parent["configs"][r.base])
                 for r in selected.itertuples()})
    lock_path=EXTRA/"selection_lock.json"
    if lock_path.exists():
        assert json.loads(lock_path.read_text(encoding="utf8"))==lock
    else:
        write_json(lock_path,lock)
    print(f"Trade-off TRAIN-only lock: {nominee}",flush=True)
    memo={}
    for family,config in lock["configs"].items():
        s=config["spec"]
        base,step=config["base_config"]["spec"],config["step"]
        directory=EXTRA/"models"/family
        directory.mkdir(parents=True,exist_ok=True)
        if not (directory/"support.pt").exists():
            support=fit_support(bank,rows,s)
            torch.save(torch.utils._pytree.tree_map(lambda t:t.cpu(),support),directory/"support.tmp")
            (directory/"support.tmp").replace(directory/"support.pt")
        for seed in SEEDS:
            p=directory/f"seed{seed}.pt"
            if p.exists():
                continue
            standard=torch.load(OUT/"models"/s["base"]/f"seed{seed}.pt",map_location="cpu",weights_only=True)
            assert standard["step"]==step and standard["spec"]==base
            weights=[standard["model"]]
            if family=="seed_soup":
                for offset in SOUP_OFFSETS[1:]:
                    _,states=fit(base,seed+offset,rows,bank,frozen,[step],"full",memo)
                    weights.append(states[step])
            torch.save(dict(model=average_states(weights),spec=s,base=base,step=step,seed=seed,train_n=len(rows),
                            selection_sha256=file_hash(lock_path)),p.with_suffix(".tmp"))
            p.with_suffix(".tmp").replace(p)
    write_json(EXTRA/"full_fit.json",dict(selection_sha256=file_hash(lock_path),
        files={str(p.relative_to(EXTRA)):file_hash(p) for p in sorted((EXTRA/"models").glob("*/*.pt"))}))


if __name__=="__main__":
    run()
