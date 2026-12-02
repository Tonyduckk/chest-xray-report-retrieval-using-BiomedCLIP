"""Train one fixed-fusion model per ratio and a separate residual adapter."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/biomedclip_followup"))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from metrics import evaluate, setup
from model import targets
from prepare import write_json
from search import grouped_folds, initialize, save_table
from retrieval.config import Config
from retrieval.features import load_features
from retrieval.final_model import final_model_info, load_final_model
from retrieval.models.biomedclip import ImageAdapter
from retrieval.radgraph import score_radgraph
from retrieval.report_evaluation import _load_labels
from retrieval.report_scoring import evaluate_bertscore
from retrieval.semantic import load_report_features
from retrieval.utils import file_hash

CFG = Config()
PILOT_RUN = CFG.output_dir / "runs/fusion_residual_20261130"
RUN = CFG.output_dir / "runs/fusion_residual_extended_20261130"
TRAIN_LABELS = ROOT / ("history/2026-11-09_before_D_semantic/artifacts/outputs/dual_view_retrieval/"
                       "runs/adaptation_v4_20261107/train_clinical_labels.npz")
CANDIDATES = [f"ratio_{i}" for i in range(10,100,10)] + ["residual"]
SEEDS = (42,43,44,45)
PILOT_STEPS = (350,700,950,1350,1800)
EXTRA_STEPS = (2600,3600,4800)
STEPS = PILOT_STEPS + EXTRA_STEPS
BATCH = 64


class DualProjection(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.alpha = spec["alpha"]
        self.adapter = ImageAdapter()
        self.branch = None
        if spec["width"]:
            width = spec["width"]
            self.branch = nn.Sequential(nn.Linear(512,width,bias=False),nn.GELU(),
                                        nn.Linear(width,512,bias=False))
            nn.init.zeros_(self.branch[-1].weight)

    def project(self, fused):
        z = self.adapter(fused)
        if self.branch is not None:
            z = F.normalize(z + 0.5*self.branch(z),dim=-1)
        return z

    def forward(self, frontal, lateral):
        return self.project(fused_vectors(frontal,lateral,self.alpha))


def fused_vectors(frontal, lateral, alpha):
    return F.normalize(alpha*frontal + (1-alpha)*lateral,dim=-1)


def load_model(package, device="cuda"):
    model = DualProjection(package["spec"])
    model.load_state_dict(package["state_dict"],strict=True)
    return model.to(device).requires_grad_(False).eval()


def gpu(x):
    return torch.as_tensor(x,device="cuda")


def load_split(split):
    if split not in ("train","val"):
        raise ValueError("Training may read only TRAIN and VAL")
    front = load_features(replace(CFG,view="frontal"),split)
    side = load_features(replace(CFG,view="lateral"),split)
    rows = front.rows
    if not rows.uid.equals(side.rows.uid):
        raise ValueError("Mismatched view UID order")
    if split == "train":
        with np.load(TRAIN_LABELS,allow_pickle=False) as archived:
            if archived["uids"].tolist()!=rows.uid.tolist() or archived["reports"].tolist()!=rows.report.tolist():
                raise ValueError("TRAIN clinical labels do not match the report rows")
            labels = archived["labels"]
    else:
        labels = _load_labels(CFG.run_dir/"val/chexbert_pairs.csv",rows)
    bank = dict(front=gpu(front.images),lateral=gpu(side.images),texts=gpu(front.texts),
                teacher=gpu(load_report_features(CFG,split)),labels=gpu(labels[:,:13].astype(np.int64)))
    return rows,bank


def select(bank,idx):
    return {k:v[idx] for k,v in bank.items()}


def specs(info):
    baseline_lr = info["training_spec"]["lr"]
    baseline_decay = info["training_spec"]["weight_decay"]
    rng = np.random.default_rng(4471)
    shared = [(baseline_lr,baseline_decay)]
    for low,high in ((0.25,0.65),(0.75,1.6),(1.9,3.8)):
        multiplier = np.exp(rng.uniform(np.log(low),np.log(high)))
        decay = np.exp(rng.uniform(np.log(1e-6),np.log(3e-3)))
        shared.append((float(baseline_lr*multiplier),float(decay)))
    settings = []
    for method in CANDIDATES:
        alpha = 0.5 if method=="residual" else int(method.split("_")[-1])/100
        for width in ((64,128) if method=="residual" else (0,)):
            for i,(lr,decay) in enumerate(shared):
                settings.append(dict(method=method,id=f"{method}_h{width}_{i}",alpha=alpha,
                                     lr=lr,decay=decay,width=width))
    return settings


def snapshot(module):
    return {k:v.detach().cpu().clone() for k,v in module.state_dict().items()}


@torch.no_grad()
def _ranking(head,bank):
    q = head(bank["front"],bank["lateral"])
    return (q@bank["texts"].T).cpu().numpy()


def loss_inputs(rows,bank):
    unique,allowed,q,_,_ = targets(bank,rows,{})
    return allowed,q,bank["texts"][unique]


def train(spec,bank,loss_data,checkpoints,seed):
    torch.manual_seed(seed)
    head = DualProjection(spec).cuda()
    allowed,q,texts = loss_data
    fused = fused_vectors(bank["front"],bank["lateral"],spec["alpha"])
    optimizer = torch.optim.AdamW(head.parameters(),lr=spec["lr"],weight_decay=spec["decay"],fused=True)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    batches = iter(())
    states,trace = {},[]
    total = torch.zeros((),device="cuda")
    seen = 0
    for step in range(1,max(checkpoints)+1):
        batch = next(batches,None)
        if batch is None:
            batches = iter(torch.randperm(len(fused),generator=generator,device="cuda").split(BATCH))
            batch = next(batches)
        optimizer.zero_grad(set_to_none=True)
        score = head.project(fused[batch])@texts.T / 0.07
        mask = allowed[batch]
        log_p = F.log_softmax(score.masked_fill(~mask,-torch.inf),dim=1).masked_fill(~mask,0)
        loss = -(q[batch]*log_p).sum(1).mean()
        loss.backward()
        optimizer.step()
        total.add_(loss.detach()*len(batch))
        seen += len(batch)
        if step in checkpoints:
            if not bool(torch.isfinite(total)):
                raise FloatingPointError(f"Nonfinite loss in {spec['id']}")
            trace.append(dict(seed=seed,step=step,loss=float(total/seen)))
            total.zero_()
            seen = 0
            states[step] = snapshot(head)
    return head,states,trace


def set_protocol(info,rows,folds):
    return dict(
        original_checkpoint_sha256=info["checkpoint_sha256"], pinned_biomedclip_revision=info["feature_revision"],
        manifest_sha256=file_hash(CFG.manifest_path), training_features_sha256=file_hash(CFG.feature_dir/"train.npz"),
        training_labels_sha256=file_hash(TRAIN_LABELS), implementation_sha256=file_hash(Path(__file__)),
        main_notebook_sha256=file_hash(ROOT/"Chest_Xray_Retrieval.ipynb"),
        train_count=len(rows), batch_size=BATCH, folds=[rows.uid.iloc[v].tolist() for a,v in folds],
        trials=specs(info), steps=list(STEPS), pilot_steps=list(PILOT_STEPS), extra_steps=list(EXTRA_STEPS),
        full_training_seeds=list(SEEDS), test_seed=42,
        learning="AdamW; same semantic/13-finding soft-target cross-entropy as Final D; train W per ratio from identity",
        residual="norm(z+0.5*U(GELU(V(z)))), z=norm(Wx); zero-init U and joint training",
        inner_rule="Highest average clinical score across 3 TRAIN folds; ties by earlier step then protocol order",
        val_rule="Choose highest four-seed mean clinical among 8 alternatives on VAL; tie by RadGraph ER then focal ratio order. "
                 "Compare it and the residual to frozen published D in one retrospective locked TEST with seed42. "
                 "All other TEST rows descriptive. Rank with same gallery masks as published ABCD.",
        replacement_rule="Assess paired TEST clinical gain and trade-offs in positive retention, RadGraph ER, BERTScore, "
                         "explicit polarity flips and rank-1 concentration. Preserve the original model for this study.")


def lock_protocol(rec, path):
    if path.exists() and json.loads(path.read_text(encoding="utf8"))!=rec:
        raise ValueError("Training protocol differs from the earlier run")
    if not path.exists():
        write_json(path,rec)


def cross_validate(rows,bank,folds,trials,steps,directory):
    directory.mkdir(exist_ok=True)
    records = []
    for fold,(tr,va) in enumerate(folds,1):
        tr_rows = rows.iloc[tr].reset_index(drop=True)
        tr_bank,va_bank = select(bank,gpu(tr)),select(bank,gpu(va))
        env = setup(rows.iloc[va].reset_index(drop=True),va_bank)
        data = loss_inputs(tr_rows,tr_bank)
        results = []
        folder = directory/f"inner_fold{fold}"
        folder.mkdir(exist_ok=True)
        for index,s in enumerate(trials,1):
            marker = folder/f"{s['id']}.json"
            if not marker.exists():
                started = perf_counter()
                head,states,trace = train(s,tr_bank,data,steps,42)
                evidence = []
                for log in trace:
                    head.load_state_dict(states[log["step"]])
                    evidence.append(dict(fold=fold,**s,**log,**evaluate(_ranking(head,va_bank),env)))
                write_json(marker,evidence)
                if index%2==0 or index==len(trials):
                    print(f"Inner fold {fold} {index}/{len(trials)}, {s['id']}, last trial "
                          f"{perf_counter()-started:.1f} sec",flush=True)
            results.extend(json.loads(marker.read_text(encoding="utf8")))
        records.extend(results)
    return pd.DataFrame(records)


def fold_means(df):
    group = ["method","id","alpha","lr","decay","width","step"]
    means = df.groupby(group,sort=False,as_index=False).mean(numeric_only=True)
    return means.sort_values(["clinical","step"],ascending=[False,True],kind="stable")


def search():
    RUN.mkdir(parents=True,exist_ok=True)
    info = final_model_info()
    rows,bank = load_split("train")
    folds = grouped_folds(rows,bank["labels"])
    protocol = set_protocol(info,rows,folds)
    pilot_path = PILOT_RUN/"inner_folds.csv"
    if pilot_path.exists():
        pilot_protocol = json.loads((PILOT_RUN/"protocol.json").read_text(encoding="utf8"))
        for name in ("manifest_sha256","training_features_sha256","training_labels_sha256","folds","trials"):
            if pilot_protocol[name]!=protocol[name]:
                raise ValueError(f"Initial TRAIN sweep has mismatched {name}")
        pilot = pd.read_csv(pilot_path)
    else:
        pilot = cross_validate(rows,bank,folds,protocol["trials"],PILOT_STEPS,RUN/"pilot")
        pilot_path = RUN/"pilot_folds.csv"
        save_table(pilot,pilot_path)
    if len(pilot) != len(folds)*len(protocol["trials"])*len(PILOT_STEPS):
        raise ValueError("Incomplete initial sweep")
    ranked = fold_means(pilot).drop_duplicates("id")
    longer = ranked.groupby("method",sort=False).head(2)
    ids = set(longer.id)
    long_trials = [s for s in protocol["trials"] if s["id"] in ids]
    protocol.update(pilot_sha256=file_hash(pilot_path), pilot_selection_stage="TRAIN only",
                    extended_trials=long_trials, extension_reason="Eight of ten methods reached the initial 1800-step cap",
                    extension_rule="Extend the two best distinct configurations for each method based on TRAIN folds only.")
    lock_protocol(protocol,RUN/"protocol.json")
    (RUN/"extension").mkdir(exist_ok=True)
    extension = cross_validate(rows,bank,folds,long_trials,EXTRA_STEPS,RUN/"extension")
    df = pd.concat([pilot,extension],ignore_index=True)
    save_table(df,RUN/"inner_folds.csv")
    means = fold_means(df)
    chosen = means.drop_duplicates("method")
    lookup = {s["id"]:s for s in protocol["trials"]}
    settings = {r.method:dict(spec=lookup[r.id],step=int(r.step)) for r in chosen.itertuples()}
    lock = dict(protocol_sha256=file_hash(RUN/"protocol.json"), settings=settings)
    path = RUN/"selection.json"
    if path.exists() and json.loads(path.read_text(encoding="utf8"))!=lock:
        raise ValueError("Selected settings differ from lock")
    if not path.exists():
        write_json(path,lock)
    save_table(chosen,RUN/"inner_selection.csv")
    print("TRAIN hyperparameters and steps locked.",flush=True)


def read_lock(filename):
    return json.loads((RUN/filename).read_text(encoding="utf8"))


def fit():
    lock = read_lock("selection.json")
    if lock["protocol_sha256"] != file_hash(RUN/"protocol.json"):
        raise ValueError("Protocol changed after inner selection")
    rows,bank = load_split("train")
    data = loss_inputs(rows,bank)
    folder = RUN/"checkpoints"
    folder.mkdir(exist_ok=True)
    losses = []
    for method in CANDIDATES:
        item = lock["settings"][method]
        spec,step = item["spec"],item["step"]
        for seed in SEEDS:
            path = folder/f"{method}_seed{seed}.pt"
            trail = folder/f"{method}_seed{seed}.json"
            if not (path.exists() and trail.exists()):
                _,state,trace = train(spec,bank,data,tuple(s for s in STEPS if s<=step),seed)
                record = dict(method=method,spec=spec,seed=seed,step=step,state_dict=state[step],
                              train_count=len(rows),selection_sha256=file_hash(RUN/"selection.json"))
                torch.save(record,path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
                write_json(trail,trace)
            losses.extend(dict(method=method,**r) for r in json.loads(trail.read_text(encoding="utf8")))
        print(f"Full TRAIN {method}: four separate runs, selected step {step}",flush=True)
    save_table(pd.DataFrame(losses),RUN/"full_fit_losses.csv")
    write_json(RUN/"fit_complete.json",dict(selection_sha256=file_hash(RUN/"selection.json"),
               checkpoint_sha256={p.name:file_hash(p) for p in folder.glob("*.pt")}))


def bert_config():
    cfg = replace(CFG,output_dir=CFG.output_dir/"evalcache/f30",bertscore_batch_size=12)
    for source in (CFG.output_dir/"report_metrics",CFG.output_dir/"evalcache/rg25/report_metrics",
                   CFG.output_dir/"evalcache/b22/report_metrics"):
        for proto in source.glob("*/protocol.json"):
            directory = cfg.output_dir/"report_metrics"/proto.parent.name
            directory.mkdir(parents=True,exist_ok=True)
            for filename in ("protocol.json","pairs.json"):
                if (proto.parent/filename).exists() and not (directory/filename).exists():
                    shutil.copyfile(proto.parent/filename,directory/filename)
    return cfg


def val():
    completed = read_lock("fit_complete.json")
    locked = read_lock("selection.json")
    if completed["selection_sha256"]!=file_hash(RUN/"selection.json"):
        raise ValueError("Full fit and selection disagree")
    rows,bank = load_split("val")
    env = setup(rows,bank)
    db,frames = [],{}
    d_rows,d_scores = load_final_model(device="cuda").score_cached_queries(split="val")
    assert d_rows.uid.equals(rows.uid)
    summary,frames["D"],_,_ = evaluate(d_scores,env,details=True)
    assert abs(summary["clinical"]-final_model_info()["validation"]["clinical_score"])<1e-8
    db.append(dict(key="D",method="D",seed=42,step=950,**summary))
    for method in CANDIDATES:
        for seed in SEEDS:
            key = f"{method}_seed{seed}"
            path = RUN/"checkpoints"/f"{key}.pt"
            if file_hash(path)!=completed["checkpoint_sha256"][path.name]:
                raise ValueError(f"Checkpoint changed: {key}")
            pack = torch.load(path,map_location="cpu",weights_only=True)
            if pack["spec"]!=locked["settings"][method]["spec"] or pack["step"]!=locked["settings"][method]["step"]:
                raise ValueError(f"Unexpected checkpoint metadata: {key}")
            summary,frames[key],_,_ = evaluate(_ranking(load_model(pack),bank),env,details=True)
            db.append(dict(key=key,method=method,seed=seed,step=pack["step"],**summary))
    print(f"VAL scoring {len(frames)} checkpoints on {len(rows)} studies",flush=True)
    rg = pd.DataFrame(score_radgraph(CFG,frames).to_dict("records")).rename(columns={"method":"key"})
    bert = evaluate_bertscore(bert_config(),{"split":"val","report_queries":frames},output_dir=RUN/"val_bert")
    bert = bert[["method","BERTScore_F1"]].rename(columns={"method":"key"})
    df = pd.DataFrame(db).merge(rg,on="key",validate="one_to_one").merge(bert,on="key",validate="one_to_one")
    save_table(df,RUN/"val_all.csv")
    group = df.groupby("method",sort=False)
    means = group.mean(numeric_only=True).drop(columns="seed")
    for m in ("clinical","RadGraph_ER_F1","BERTScore_F1","concentration","pos_keep","pos_flip","neg_flip","uid_r5"):
        means[m+"_sd"] = group[m].std()
    candidates = means.loc[[m for m in CANDIDATES if m not in ("ratio_50","residual")]]
    nominee = candidates.sort_values(["clinical","RadGraph_ER_F1"],ascending=False,kind="stable").index[0]
    save_table(means.reset_index(),RUN/"val_means.csv")
    rec = dict(ratio_nominee=nominee,residual_nominee="residual",
               selection_sha256=file_hash(RUN/"selection.json"), val_table_sha256=file_hash(RUN/"val_all.csv"),
               checkpoint_sha256={m:completed["checkpoint_sha256"][f"{m}_seed42.pt"] for m in CANDIDATES})
    path = RUN/"val_selection.json"
    if path.exists() and json.loads(path.read_text(encoding="utf8"))!=rec:
        raise ValueError("TEST nomination has already been locked")
    if not path.exists():
        write_json(path,rec)
    print(f"Locked TEST nominations: {nominee} and residual",flush=True)


if __name__=="__main__":
    initialize()
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("stage",choices=("search","fit","val","all"))
    stage = arg.parse_args().stage
    if stage in ("search","all"):
        search()
    if stage in ("fit","all"):
        fit()
    if stage in ("val","all"):
        val()
