"""Select settings on TRAIN groups, lock them, and fit each on all TRAIN studies."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from prepare import CFG, OUT, ROOT, write_json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold

from design import FAMILIES, FOLDS, RULE, SEEDS, STEPS, candidates
from metrics import evaluate, setup
from model import Retriever, fit_support, gpu, inputs, load_bank, loss_step, score, select, targets
from retrieval.utils import file_hash


def initialize():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def fixed_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def frozen_weights():
    return torch.load(OUT/"features/frozen_tail.pt",map_location="cuda",weights_only=True)


def get_bank(split, frozen):
    rows, bank = load_bank(split)
    bank["text_raw"] = F.linear(bank["text_hidden"],frozen["text_proj"])
    return rows,bank


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()


def save_table(df,path):
    tmp=path.with_suffix(".tmp")
    df.to_csv(tmp,index=False)
    tmp.replace(path)


def grouped_folds(rows, labels):
    # Connected components of study group OR normalized report identity.
    parent = list(range(len(rows)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for col in ("group_id","report_group"):
        for ids in rows.groupby(col,sort=False).indices.values():
            for i in ids[1:]:
                parent[root(int(i))] = root(int(ids[0]))
    groups = np.array([root(i) for i in range(len(rows))])
    strata = (labels.eq(1).any(1).int()*2+labels.eq(2).any(1).int()).cpu().numpy()
    folds = list(StratifiedGroupKFold(n_splits=FOLDS,shuffle=True,random_state=4471)
                 .split(np.zeros(len(rows)),strata,groups))
    for a,b in folds:
        for col in ("group_id","report_group"):
            assert not (set(rows.iloc[a][col]) & set(rows.iloc[b][col]))
    return folds


def shared_training(s):
    return s["family"] in ("control","clinical_axes","hub_penalty","neighbor")


def snapshot(module):
    return {k:v.detach().cpu().clone() for k,v in module.state_dict().items()}


def fit(s, seed, rows, bank, frozen, steps, context, target_memo):
    # Training-only score adjustments share the identical linear trajectory with control.
    shared = shared_training(s)
    cache = OUT/"shared_trajectories"/f"{context}_{seed}.pt"
    fixed_seed(seed)
    model = Retriever(s,frozen).cuda()
    if shared and cache.exists():
        saved = torch.load(cache,map_location="cpu",weights_only=True)
        if all(i in saved for i in steps):
            return model,{i:saved[i] for i in steps}
    if shared:
        steps = sorted(set(steps) | set(STEPS))
    prepared = inputs(bank,s)
    key = tuple((k,s[k]) for k in ("rare","clinical_temp","flip_cost","hard") if k in s)
    if key not in target_memo:
        # The most recent non-default target is enough; preserve the common target.
        for old in list(target_memo):
            if old:
                del target_memo[old]
        target_memo[key] = targets(bank,rows,s)
    data = target_memo[key]
    optimizer = model.optimizer()
    gen = torch.Generator().manual_seed(seed+7301)
    ema = {name:p.detach().clone() for name,p in model.named_parameters()} if "ema" in s else None
    states, epoch_batches, objective = {}, iter(()), None
    model.train()
    for step in range(1,max(steps)+1):
        batch = next(epoch_batches,None)
        if batch is None:
            epoch_batches = iter(torch.randperm(len(rows),generator=gen).split(64))
            batch = next(epoch_batches)
        optimizer.zero_grad(set_to_none=True)
        objective = loss_step(model,prepared,data,batch.cuda())
        objective.backward()
        optimizer.step()
        if ema is not None:
            with torch.no_grad():
                for name,p in model.named_parameters():
                    ema[name].lerp_(p.detach(),1-s["ema"])
        if step in steps:
            if not torch.isfinite(objective).item():
                raise ValueError(f"Nonfinite training loss for {s}")
            states[step] = snapshot(model) if ema is None else {k:v.cpu().clone() for k,v in ema.items()}
    if shared:
        cache.parent.mkdir(exist_ok=True)
        torch.save(states,cache.with_suffix(".tmp"))
        cache.with_suffix(".tmp").replace(cache)
    return model,states


def prospective_protocol(rows, folds):
    files = ("prepare.py","design.py","model.py","metrics.py","search.py")
    return dict(specs=candidates(),steps=STEPS,seeds=SEEDS,rules=RULE,
                source={p:file_hash(Path(__file__).with_name(p)) for p in files},
                manifest=file_hash(CFG.manifest_path), main_sha256=file_hash(ROOT/"Chest_Xray_Retrieval.ipynb"),
                baseline_sha256="aec1a673d37be5ff49f7c4379a03fe95e41492a2de25a481a78e61789e38ae04",
                features={k:file_hash(OUT/"features"/k) for k in ("train.json","val.json","frozen_tail.pt")},
                train_labels=file_hash(ROOT/"history/2026-11-09_before_D_semantic/artifacts/outputs/dual_view_retrieval/runs/adaptation_v4_20261107/train_clinical_labels.npz"),
                folds=[rows.uid.iloc[b].tolist() for a,b in folds])


def run_search():
    frozen=frozen_weights()
    rows,bank=get_bank("train",frozen)
    folds=grouped_folds(rows,bank["labels"])
    protocol=prospective_protocol(rows,folds)
    path=OUT/"protocol.json"
    if path.exists() and json.loads(path.read_text(encoding="utf8")) != protocol:
        raise ValueError("Search inputs changed; start a separate run")
    if not path.exists():
        write_json(path,protocol)
    out=OUT/"folds"
    out.mkdir(exist_ok=True)
    records=[]
    for fold,(tr,va) in enumerate(folds,1):
        training,validation=select(bank,gpu(tr)),select(bank,gpu(va))
        train_rows,valid_rows=rows.iloc[tr].reset_index(drop=True),rows.iloc[va].reset_index(drop=True)
        env=setup(valid_rows,validation)
        memo={}
        for s in protocol["specs"]:
            marker=out/f"{fold}_{s['id']}.json"
            if not marker.exists():
                start=time.monotonic()
                model,states=fit(s,42,train_rows,training,frozen,STEPS,f"fold{fold}",memo)
                support=fit_support(training,train_rows,s)
                prepared=inputs(validation,s)
                values=[]
                for step in STEPS:
                    model.load_state_dict(states[step])
                    scores=score(model,prepared,support).cpu().numpy()
                    values.append(dict(fold=fold, family=s["family"], id=s["id"], step=step,
                                       **evaluate(scores,env)))
                write_json(marker,values)
                print(f"fold {fold}/{FOLDS}: {s['id']} ({time.monotonic()-start:.1f}s)",flush=True)
            records.extend(json.loads(marker.read_text(encoding="utf8")))
        del memo,training,validation
    results=pd.DataFrame(records)
    save_table(results,OUT/"inner_folds.csv")
    mean=results.groupby(["family","id","step"],sort=False,as_index=False).mean(numeric_only=True)
    selected=mean.sort_values("clinical",ascending=False,kind="stable").drop_duplicates("family")
    base=selected.loc[selected.family.eq("control")].iloc[0]
    selected["guard_pass"]=(selected.pos_keep.ge(base.pos_keep-0.02)&selected.teacher.ge(base.teacher-0.003)
                            &selected.concentration.le(base.concentration+0.03))
    challengers=selected.loc[selected.family.ne("control") & selected.guard_pass]
    nominated=None if challengers.empty else challengers.iloc[0].family
    settings={s["id"]:s for s in protocol["specs"]}
    lock=dict(protocol_sha256=file_hash(path), nominated=nominated, inner_winner=(
        selected.loc[selected.guard_pass].iloc[0].family),
        configs={r.family:{"spec":settings[r.id],"step":int(r.step)} for r in selected.itertuples()})
    save_table(selected,OUT/"inner_selection.csv")
    lock_path=OUT/"selection_lock.json"
    if lock_path.exists() and json.loads(lock_path.read_text(encoding="utf8"))!=lock:
        raise ValueError("Existing locked choices disagree")
    if not lock_path.exists():
        write_json(lock_path,lock)
    print(f"TRAIN-only lock: {nominated}",flush=True)


def full_fit():
    lock_path=OUT/"selection_lock.json"
    lock=json.loads(lock_path.read_text(encoding="utf8"))
    assert lock["protocol_sha256"]==file_hash(OUT/"protocol.json")
    frozen=frozen_weights()
    rows,bank=get_bank("train",frozen)
    memo={}
    for family in FAMILIES:
        config=lock["configs"][family]
        s,step=config["spec"],config["step"]
        support=fit_support(bank,rows,s)
        directory=OUT/"models"/family
        directory.mkdir(parents=True,exist_ok=True)
        # Fold and full deployment support statistics are learned only from their respective TRAIN samples.
        if not (directory/"support.pt").exists():
            torch.save(torch.utils._pytree.tree_map(lambda t:t.cpu(),support),directory/"support.tmp")
            (directory/"support.tmp").replace(directory/"support.pt")
        for seed in SEEDS:
            path=directory/f"seed{seed}.pt"
            if path.exists():
                continue
            model,states=fit(s,seed,rows,bank,frozen,[step],"full",memo)
            torch.save(dict(model=states[step],spec=s,step=step,seed=seed,train_n=len(rows),
                            selection_sha256=file_hash(lock_path)),path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        print(f"all TRAIN: {family}, {len(SEEDS)} seeds",flush=True)
    write_json(OUT/"full_fit.json",dict(selection_sha256=file_hash(lock_path),train_n=len(rows),
        files={str(p.relative_to(OUT)):file_hash(p) for p in sorted((OUT/"models").glob("*/*.pt"))}))


if __name__=="__main__":
    initialize()
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("search","fit","both"))
    stage=parser.parse_args().stage
    if stage in ("search","both"):
        run_search()
    if stage in ("fit","both"):
        full_fit()
