"""Continue training the final D projection with cached RadGraph targets."""
import argparse
from dataclasses import asdict, dataclass, replace
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from prepare_graphs import ARCHIVE, MANIFEST, ROOT, RUN, file_digest, read_json, text_key, write_json

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/biomedclip_followup"))

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
import torch
from torch.nn import functional as F

from evaluate import paired_intervals
from metrics import evaluate, setup
from model import targets
from search import grouped_folds, initialize, save_table
from retrieval.config import Config
from retrieval.features import load_features
from retrieval.final_model import final_model_info, load_final_model
from retrieval.models.biomedclip import ImageAdapter
from retrieval.radgraph import REWARD_SHA256, score_radgraph
from retrieval.report_evaluation import _load_labels
from retrieval.report_scoring import evaluate_bertscore
from retrieval.semantic import load_report_features

CFG = Config(view="dual", fusion_alpha=0.5)
TRAIN_LABELS = ARCHIVE / "artifacts/outputs/dual_view_retrieval/runs/adaptation_v4_20261107/train_clinical_labels.npz"
TRAIN_GRAPHS = RUN / "train_graphs.json"
GRAPH_MARKER = RUN / "train_graphs.complete.json"
OFFICIAL_REWARD = ROOT / "external/RadGraph_metrics/rewards.py"
SEEDS = (42, 43, 44, 45)
STEPS = (75, 200, 450)
BATCH_SIZE = 64
CONTINUATION_LR = 5e-5
STUDENT_TEMPERATURE = 0.07
GRAPH_TEMPERATURE = 0.10
EXTRA_FLIP_COST = 0.25
MAX_FLIP_INCREASE = 0.010
MAX_CLINICAL_DECLINE = 0.015
CONTROL = "matched_control"


@dataclass(frozen=True)
class Setting:
    family: str
    k: int
    weight: float

    @property
    def name(self):
        return f"{self.family}_k{self.k}_w{round(100*self.weight):02d}"


SETTINGS = [Setting("radgraph", k, weight)
            for k in (12,32,64) for weight in (0.10,0.30,0.70)]
SETTINGS += [Setting("radgraph_with_polarity",32,weight) for weight in (0.10,0.30,0.70)]


def to_gpu(array):
    return torch.as_tensor(array, device="cuda")


def load_split(split):
    if split not in ("train", "val"):
        raise ValueError("This experiment uses TRAIN and VAL")
    features = load_features(CFG,split)
    rows = features.rows
    if split == "train":
        with np.load(TRAIN_LABELS,allow_pickle=False) as labels_file:
            if (labels_file["uids"].tolist() != rows.uid.tolist()
                    or labels_file["reports"].tolist() != rows.report.tolist()):
                raise ValueError("TRAIN labels do not match manifest")
            labels = labels_file["labels"]
    else:
        labels = _load_labels(CFG.run_dir/"val/chexbert_pairs.csv",rows)
    data = dict(images=to_gpu(features.images), texts=to_gpu(features.texts),
                teacher=to_gpu(load_report_features(CFG,split)),
                labels=to_gpu(labels[:, :13].astype(np.int64)))
    return rows,data


def reward_signature(graph):
    # Match official partial (ER): exact mention, assertion label, relation existence.
    return {(e["tokens"], e["label"], True) if e["relations"] else (e["tokens"], e["label"])
            for e in graph["entities"].values()}


def graph_rewards(rows):
    marker = json.loads(read_json(GRAPH_MARKER))
    if (marker["split"] != "train" or marker["annotation_sha256"] != file_digest(TRAIN_GRAPHS)
            or marker["manifest_sha256"] != file_digest(MANIFEST)):
        raise ValueError("TRAIN graph cache does not match its completion marker")
    payload = json.loads(read_json(TRAIN_GRAPHS))
    hashes = [text_key(report) for report in rows.report]
    if (payload["split"] != "train" or payload["report_hashes"] != hashes
            or payload["uids"] != rows.uid.tolist()):
        raise ValueError("TRAIN graph cache is misaligned")
    keys, codes = np.unique(hashes, return_inverse=True)
    graphs = [payload["annotations"][key] for key in keys]
    vocabulary, indices, indptr = {}, [], [0]
    for graph in graphs:
        for item in sorted(reward_signature(graph)):
            indices.append(vocabulary.setdefault(item,len(vocabulary)))
        indptr.append(len(indices))
    signatures = csr_matrix((np.ones(len(indices),dtype=np.float32),indices,indptr),
                            shape=(len(graphs),len(vocabulary)))
    overlap = (signatures@signatures.T).toarray()
    lengths = np.diff(indptr)
    count_sum = lengths[:,None] + lengths
    rewards = np.divide(2*overlap,count_sum,out=np.zeros_like(overlap),where=count_sum>0)
    if file_digest(OFFICIAL_REWARD) != REWARD_SHA256:
        raise ValueError("Official RadGraph reward code changed")
    spec = importlib.util.spec_from_file_location("official_rg_reward",OFFICIAL_REWARD)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(4471)
    pairs = list(zip(*rng.integers(len(graphs), size=(2,2000)))) + [(i,i) for i in range(len(graphs))]
    for a,b in pairs:
        expected = module.compute_reward(graphs[a],graphs[b],"partial")
        if not math.isclose(float(rewards[a,b]),expected,abs_tol=1e-7):
            raise ValueError(f"Batched ER reward differs from official result for pair {(a,b)}")
    write_json(RUN/"graph_reward_audit.json", dict(studies=len(rows), unique_reports=len(keys),
        exact_checks=len(pairs), empty_graphs=int(np.count_nonzero(lengths==0)),
        reward="official RadGraph 0.1.18 compute_reward(partial)"))
    return to_gpu(rewards[codes[:,None], codes[None,:]])


def train_problem(rows, data, rewards):
    unique, eligible, original_targets, _, _ = targets(data,rows,{})
    if eligible.sum(1).min().item() < max(s.k for s in SETTINGS):
        raise ValueError("Not enough eligible training reports for the selected shortlist")
    positive = data["labels"].eq(1).float()
    negative = data["labels"].eq(2).float()
    opposite = (positive@negative[unique].T + negative@positive[unique].T)>0
    return dict(images=data["images"], texts=data["texts"][unique], eligible=eligible, soft=original_targets,
                rewards=rewards[:,unique], opposite=opposite)


def projection(weight):
    head = ImageAdapter().cuda()
    if weight is not None:
        with torch.no_grad():
            head.projection.weight.copy_(weight)
    return head


def auxiliary_loss(logits, batch, problem, setting):
    with torch.no_grad():
        # Changing the top-k set is discrete. Gradients flow through the gathered logits.
        shortlist = logits.detach().topk(setting.k, dim=1).indices
        rewards = problem["rewards"][batch].gather(1,shortlist)
        if setting.family == "radgraph_with_polarity":
            opposite = problem["opposite"][batch].gather(1,shortlist)
            rewards = rewards - EXTRA_FLIP_COST*opposite
        usable = rewards.amax(1)-rewards.amin(1)>1e-6
        graph_target = (rewards/GRAPH_TEMPERATURE).softmax(1)
    prediction = logits.gather(1,shortlist).log_softmax(1)
    per_query = -(graph_target*prediction).sum(1)
    return (per_query*usable).sum()/usable.sum().clamp_min(1), usable.sum()


def fit(problem, start, seed, checkpoints, lr, decay, setting=None):
    head = projection(start)
    optimizer = torch.optim.AdamW(head.parameters(),lr=lr,weight_decay=decay,fused=True)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    batches = iter(())
    saved, traces = {}, []
    sums = torch.zeros(3, device="cuda")
    count = 0
    number = len(problem["images"])
    for step in range(1,max(checkpoints)+1):
        batch = next(batches,None)
        if batch is None:
            batches = iter(torch.randperm(number,generator=generator,device="cuda").split(BATCH_SIZE))
            batch = next(batches)
        optimizer.zero_grad(set_to_none=True)
        scores = head(problem["images"][batch]) @ problem["texts"].T
        allowed = problem["eligible"][batch]
        logits = (scores / STUDENT_TEMPERATURE).masked_fill(~allowed,-torch.inf)
        log_prob = logits.log_softmax(1).masked_fill(~allowed,0)
        original = -(problem["soft"][batch]*log_prob).sum(1).mean()
        loss = original
        sums[0] += original.detach()*len(batch)
        if setting is not None:
            extra, active = auxiliary_loss(logits,batch,problem,setting)
            loss = original + setting.weight*extra
            sums[1] += extra.detach()*active
            sums[2] += active
        loss.backward()
        optimizer.step()
        count += len(batch)
        if step in checkpoints:
            weight = head.projection.weight.detach().clone()
            if not bool(torch.isfinite(weight).all()):
                raise FloatingPointError("Nonfinite W")
            saved[step] = weight
            base_sum, extra_sum, active_sum = sums.tolist()
            traces.append(dict(step=step, old_loss=base_sum/count, graph_loss=extra_sum/max(active_sum,1),
                               informative_query_fraction=active_sum/count, study_draws=count))
            sums.zero_()
            count=0
    return saved,traces


@torch.inference_mode()
def scores_for(weight, data):
    return F.normalize(F.linear(data["images"],weight),dim=-1) @ data["texts"].T


@torch.inference_mode()
def inner_metrics(weight,data,env,rewards):
    scores = scores_for(weight,data).cpu().numpy()
    perm = env["perm"]
    top = perm[np.where(env["allowed"],scores[:,perm],-np.inf).argmax(1)]
    return dict(radgraph=float(rewards[np.arange(len(top)),top].mean()), **evaluate(scores,env))


def partition(data,indices):
    return {key: value[indices] for key,value in data.items()}


def frozen_protocol(folds, rows, info):
    return dict(
        model="Frozen dual-view BiomedCLIP plus bias-free linear W (512x512)",
        base_checkpoint_sha256=info["checkpoint_sha256"], feature_revision=info["feature_revision"],
        manifest_sha256=file_digest(MANIFEST), train_labels_sha256=file_digest(TRAIN_LABELS),
        train_annotation_sha256=file_digest(TRAIN_GRAPHS),
        train_features_sha256=file_digest(CFG.feature_dir/"train.npz"),
        source={name:file_digest(Path(__file__).with_name(name)) for name in ("experiment.py","prepare_graphs.py")},
        main_notebook_sha256=file_digest(ROOT/"Chest_Xray_Retrieval.ipynb"),
        folds=[rows.uid.iloc[validation].tolist() for _,validation in folds],
        lr=CONTINUATION_LR, student_temperature=STUDENT_TEMPERATURE, graph_temperature=GRAPH_TEMPERATURE,
        weight_decay=info["training_spec"]["weight_decay"], batch_size=BATCH_SIZE,
        settings=[asdict(s) for s in SETTINGS], steps=list(STEPS), seeds=list(SEEDS),
        opposite_label_cost=EXTRA_FLIP_COST,
        maximum_inner_flip_increase=MAX_FLIP_INCREASE, maximum_inner_clinical_decline=MAX_CLINICAL_DECLINE,
        selection="Each family maximizes mean inner-fold ER within the clinical/flip constraints relative "
                  "to the initial fold model. Fall back to its best ER if no setting meets them. "
                  "Nominate the highest eligible mean ER across families before VAL; fall back to highest ER.",
        test_access=False)


def search():
    RUN.mkdir(parents=True,exist_ok=True)
    info = final_model_info()
    rows,data = load_split("train")
    folds = grouped_folds(rows,data["labels"])
    protocol = frozen_protocol(folds,rows,info)
    protocol_path = RUN/"protocol.json"
    if protocol_path.exists():
        if json.loads(read_json(protocol_path)) != protocol:
            raise ValueError("Saved protocol differs; use a separate run")
    else:
        write_json(protocol_path,protocol)
    rewards = graph_rewards(rows)
    decay = info["training_spec"]["weight_decay"]
    records = []
    for number,(train_idx,holdout_idx) in enumerate(folds,1):
        path = RUN/f"fold{number}.csv"
        if path.exists():
            records.extend(pd.read_csv(path).to_dict("records"))
            continue
        train_gpu, holdout_gpu = to_gpu(train_idx), to_gpu(holdout_idx)
        train = partition(data,train_gpu)
        heldout = partition(data,holdout_gpu)
        problem = train_problem(rows.iloc[train_idx].reset_index(drop=True),train,
                                rewards[train_gpu[:,None],train_gpu])
        validation_env = setup(rows.iloc[holdout_idx].reset_index(drop=True),heldout)
        heldout_rewards = rewards[holdout_gpu[:,None],holdout_gpu].cpu().numpy()
        # Fit the starting W from scratch inside this fold to match the original epoch budget.
        warm_steps = round(info["best_step"]*math.ceil(len(train_idx)/BATCH_SIZE)/math.ceil(len(rows)/BATCH_SIZE))
        warm,_ = fit(problem,None,42,(warm_steps,),info["training_spec"]["lr"],decay)
        start = warm[warm_steps]
        result = [dict(fold=number, name="initial", family="initial", k=0, weight=0., step=0,
                       **inner_metrics(start,heldout,validation_env,heldout_rewards))]
        for setting in [None,*SETTINGS]:
            weights,_ = fit(problem,start,42,STEPS,CONTINUATION_LR,decay,setting)
            for step,weight in weights.items():
                result.append(dict(fold=number, name=setting.name if setting else CONTROL,
                                   family=setting.family if setting else CONTROL,
                                   k=setting.k if setting else 0, weight=setting.weight if setting else 0., step=step,
                                   **inner_metrics(weight,heldout,validation_env,heldout_rewards)))
        save_table(pd.DataFrame(result),path)
        records.extend(result)
        print(f"TRAIN fold {number}: fitted W and compared {len(SETTINGS)} RadGraph settings.",flush=True)
    full = pd.DataFrame(records)
    save_table(full,RUN/"inner_folds.csv")
    means = full.groupby(["family","name","k","weight","step"],as_index=False,sort=False).mean(numeric_only=True)
    baseline = means.loc[means.name.eq("initial")].iloc[0]
    means["within_limits"] = (means.pos_flip.le(baseline.pos_flip+MAX_FLIP_INCREASE)
                              & means.neg_flip.le(baseline.neg_flip+MAX_FLIP_INCREASE)
                              & means.clinical.ge(baseline.clinical-MAX_CLINICAL_DECLINE))
    means = means.sort_values(["within_limits","radgraph","step"],ascending=[False,False,True],kind="stable")
    choices = means.loc[means.family.isin([s.family for s in SETTINGS])].drop_duplicates("family")
    locked = {"protocol_sha256":file_digest(protocol_path), "nomination":choices.iloc[0].family,
              "settings":{r.family:dict(k=int(r.k),weight=r.weight,step=int(r.step),within_limits=bool(r.within_limits))
                          for r in choices.itertuples()}}
    lock_path = RUN/"selection.json"
    if lock_path.exists() and json.loads(read_json(lock_path)) != locked:
        raise ValueError("TRAIN selection differs from the lock")
    if not lock_path.exists():
        write_json(lock_path,locked)
    save_table(means,RUN/"inner_selection.csv")
    print(f"Locked TRAIN choices: {locked['settings']}",flush=True)


def load_lock():
    path = RUN/"selection.json"
    lock = json.loads(read_json(path))
    if lock["protocol_sha256"] != file_digest(RUN/"protocol.json"):
        raise ValueError("Selection and protocol differ")
    return lock


def full_fit():
    lock = load_lock()
    info = final_model_info()
    rows,data = load_split("train")
    problem = train_problem(rows,data,graph_rewards(rows))
    starting_w = torch.load(info["checkpoint"],map_location="cuda",weights_only=True
                            )["state_dict"]["adapter.projection.weight"]
    lock_sha = file_digest(RUN/"selection.json")
    decay = info["training_spec"]["weight_decay"]
    dirname = RUN/"checkpoints"
    dirname.mkdir(exist_ok=True)
    traces = []
    methods = {key:(Setting(key,p["k"],p["weight"]),(p["step"],)) for key,p in lock["settings"].items()}
    control_steps = tuple(sorted({p["step"] for p in lock["settings"].values()}))
    methods[CONTROL] = (None,control_steps)
    for name,(setting,steps) in methods.items():
        for seed in SEEDS:
            weights,history = fit(problem,starting_w,seed,steps,CONTINUATION_LR,decay,setting)
            for step,weight in weights.items():
                path = dirname/f"{name}_{step}_{seed}.pt"
                package = dict(projection_weight=weight.cpu(),method=name,step=step,seed=seed,
                               train_studies=len(rows),selection_sha256=lock_sha,
                               starting_checkpoint_sha256=info["checkpoint_sha256"])
                temp = path.with_suffix(".tmp")
                torch.save(package,temp)
                temp.replace(path)
            traces.extend(dict(method=name,seed=seed,**record) for record in history)
        print(f"All {len(rows)} TRAIN studies, four seeds: {name}",flush=True)
    save_table(pd.DataFrame(traces),RUN/"training_losses.csv")
    write_json(RUN/"fit.complete.json",dict(selection_sha256=lock_sha,train_studies=len(rows),
        files={path.name:file_digest(path) for path in sorted(dirname.glob("*.pt"))}))


def val():
    lock = load_lock()
    complete = json.loads(read_json(RUN/"fit.complete.json"))
    if complete["selection_sha256"] != file_digest(RUN/"selection.json"):
        raise ValueError("Checkpoints differ from locked selection")
    rows,data = load_split("val")
    env = setup(rows,data)
    names,pairs,events,aux,summaries = {},{},{},{},[]

    def record(name, method, seed, step, similarities):
        stats,pair,counts,teacher = evaluate(similarities,env,details=True)
        names[name] = dict(method=method,seed=seed,step=step)
        pairs[name],events[name],aux[name] = pair,counts,{"teacher":teacher}
        summaries.append(dict(key=name,**names[name],**stats))

    old_rows,old_scores = load_final_model(device="cuda").score_cached_queries(split="val")
    if not old_rows.uid.equals(rows.uid):
        raise ValueError("Original D scores are misaligned")
    record("final_d","final_d",42,0,old_scores)
    if abs(summaries[0]["clinical"] - final_model_info()["validation"]["clinical_score"]) > 1e-8:
        raise ValueError("Could not reproduce Final D on VAL")
    for filename,expected in complete["files"].items():
        path = RUN/"checkpoints"/filename
        if file_digest(path) != expected:
            raise ValueError(f"Unexpected checksum for {filename}")
        package = torch.load(path,map_location="cuda",weights_only=True)
        key = path.stem
        record(key,package["method"],package["seed"],package["step"],
               scores_for(package["projection_weight"],data).cpu().numpy())
    print(f"VAL readout on {len(rows)} studies for {len(pairs)} locked weight sets.",flush=True)
    rad = score_radgraph(CFG,pairs)
    bcfg = replace(CFG,output_dir=CFG.output_dir/"evalcache/rg25",bertscore_batch_size=12)
    for cache in (CFG.output_dir/"report_metrics", CFG.output_dir/"evalcache/b22/report_metrics"):
        for protocol in cache.glob("*/protocol.json"):
            clone = bcfg.output_dir/"report_metrics"/protocol.parent.name
            clone.mkdir(parents=True,exist_ok=True)
            for filename in ("protocol.json","pairs.json"):
                source = protocol.parent/filename
                if source.is_file() and not (clone/filename).exists():
                    shutil.copyfile(source,clone/filename)
    bert_dir = RUN/"bert"
    bert = evaluate_bertscore(bcfg,{"split":"val","report_queries":pairs},output_dir=bert_dir)
    table = pd.DataFrame(summaries)
    metrics = pd.DataFrame(rad.to_dict("records")).rename(columns={"method":"key"})
    metrics = metrics.merge(bert[["method","BERTScore_F1"]].rename(columns={"method":"key"}),on="key")
    table = table.merge(metrics,on="key",validate="one_to_one")
    save_table(table,RUN/"val_all_seeds.csv")
    means = table.groupby(["method","step"],sort=False,as_index=False).mean(numeric_only=True).drop(columns="seed")
    for metric in ("clinical","RadGraph_ER_F1","BERTScore_F1","pos_flip","neg_flip","uid_r5","concentration"):
        means[metric+"_sd"] = table.groupby(["method","step"],sort=False)[metric].std().to_numpy()
    save_table(means,RUN/"val_seed_means.csv")
    for key in pairs:
        bert_scores = pd.read_csv(bert_dir/f"{key}_report_scores.csv",dtype={"query_uid":str})
        if bert_scores.query_uid.tolist() != rows.uid.tolist():
            raise ValueError("BERTScore row order differs")
        scores = rad.attrs["per_query"][key]
        aux[key].update(RadGraph_ER_F1=scores.RadGraph_ER_F1.to_numpy(),
                        RadGraph_complete_F1=scores.RadGraph_complete_F1.to_numpy(),
                        BERTScore_F1=bert_scores.BERTScore_F1.to_numpy())
    index = table.set_index("key")
    intervals = {}
    for method,setting in lock["settings"].items():
        step = setting["step"]
        candidate, matched = f"{method}_{step}_42", f"{CONTROL}_{step}_42"
        intervals[method] = dict(
            vs_final_d=paired_intervals(events[candidate],events["final_d"],aux[candidate],aux["final_d"],rows),
            vs_matched_step42=paired_intervals(events[candidate],events[matched],aux[candidate],aux[matched],rows),
            changed_top1_vs_final_d=float((pairs[candidate].top1_uid!=pairs["final_d"].top1_uid).mean()),
            paired_seed_er_gains=[float(index.loc[f"{method}_{step}_{seed}","RadGraph_ER_F1"] -
                                        index.loc[f"{CONTROL}_{step}_{seed}","RadGraph_ER_F1"]) for seed in SEEDS])
    write_json(RUN/"val_paired_intervals.json",intervals)
    print(means[["method","step","RadGraph_ER_F1","clinical","pos_flip","neg_flip"]].round(5).to_string(index=False))


if __name__ == "__main__":
    initialize()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("search","fit","val","all"))
    stage = parser.parse_args().stage
    if stage in ("search","all"):
        search()
    if stage in ("fit","all"):
        full_fit()
    if stage in ("val","all"):
        val()
