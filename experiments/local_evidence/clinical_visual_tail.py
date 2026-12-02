"""Fine-tune BiomedCLIP image attention against explicit clinical and report-graph supervision."""
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from data import (CFG, RUN, atom_set, base_weight, core, eligible, file_hash, graph_bank,
                  save_table, score, seal, shortlist, stats, train_folds)
from prepare import REVISION, input_identity, load_encoder
from prompt_finding import pair_context, ranking
from utility_calibration import exclude_overlaps


OUT = RUN / "visual_tail_clinical"
STEPS = (120, 300)
SEEDS = (42, 43, 137)
MODES = ("frozen_tail", "attention_lora")
OPTIONS = tuple(product((.35,.62,.85), (0.85,1.15), (.0,.24), (.0,.23)))


class QueryValueLoRA(nn.Module):
    def __init__(self, old, width=8):
        super().__init__()
        self.old = old
        self.down = nn.Linear(old.in_features, width, bias=False)
        self.up = nn.Linear(width, 2*old.in_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden):
        q, v = self.up(self.down(hidden)).chunk(2, dim=-1)
        return self.old(hidden) + torch.cat((q, torch.zeros_like(q), v), dim=-1)


class ClinicalTail(nn.Module):
    def __init__(self, original, mode, prior, graph_count):
        super().__init__()
        self.mode = mode
        if mode == "attention_lora":
            block, norm, projection = original
            self.block = deepcopy(block)
            if self.block.attn.qkv.out_features != 3*self.block.attn.qkv.in_features:
                raise ValueError("Unexpected attention implementation")
            self.block.attn.qkv = QueryValueLoRA(self.block.attn.qkv).cuda()
            self.norm = norm
            self.projection = projection
        self.hidden = nn.Sequential(nn.Linear(1024,160), nn.LayerNorm(160), nn.GELU(), nn.Dropout(.14))
        self.clinical = nn.Linear(160,52)
        self.graph = nn.Linear(160,graph_count)
        nn.init.zeros_(self.clinical.weight)
        nn.init.zeros_(self.clinical.bias)
        self.register_buffer("prior", torch.as_tensor(prior).clamp_min(.002).log())

    def forward(self, global_features, tokens=None):
        views = global_features
        if self.mode == "attention_lora":
            intermediate = self.block(tokens.flatten(0, 1))
            cls = self.norm(intermediate[:, 0])
            views = F.normalize(self.projection(cls).float(),dim=-1).reshape(-1,2,512)
        projection = self.hidden(views.flatten(1)*6)
        logits = self.clinical(projection).reshape(-1,13,4)+self.prior
        return logits, self.graph(projection), views


@torch.inference_mode()
def extract_prelast(path, before, rows):
    bank = np.load(path, mmap_mode="r")
    output = torch.empty(bank.shape, dtype=torch.float16, device="cuda")
    for j in range(0, len(bank), 20):
        values = torch.from_numpy(bank[j:j+20].copy()).cuda().flatten(0,1)
        with torch.autocast("cuda", dtype=torch.float16):
            new = before(values)
        output[j:j+20] = new.reshape(-1,2,197,768)
    if len(output) != len(rows):
        raise ValueError("Different number of intermediate tokens and studies")
    return output


def graph_targets(graphs, k=180):
    atoms = [atom_set(g) for g in graphs]
    count = Counter(a for row in atoms for a in row)
    inventory = sorted(count, key=lambda key:(-count[key],key))[:k]
    return np.asarray([[key in row for key in inventory] for row in atoms], dtype=np.float32)


def fit(mode, original, a, take, tags_graph, seed, stops):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y = torch.as_tensor(a["labels"], dtype=torch.int64, device="cuda")
    views = torch.as_tensor(a["views"], device="cuda")
    graph = torch.as_tensor(tags_graph, device="cuda")
    prior = (np.stack([(a["labels"]==i).mean(0) for i in range(4)],axis=-1)+.002).astype(np.float32)
    weight = torch.as_tensor(prior**(-.40),device="cuda")
    weight = weight/weight.mean(dim=1,keepdims=True)
    model = ClinicalTail(original,mode,prior,graph.shape[-1]).cuda()
    low_rank = [p for name,p in model.named_parameters() if ".qkv.down" in name or ".qkv.up" in name]
    predictor = [p for name,p in model.named_parameters() if not name.startswith("block") and p.requires_grad]
    groups = [{"params":predictor, "lr":.0018}]
    if low_rank:
        groups.append({"params":low_rank, "lr":.00065})
    opt = torch.optim.AdamW(groups,weight_decay=.035,fused=True)
    # Train with deliberate coverage of studies containing at least one labelled positive.
    pos = np.flatnonzero((a["labels"]==1).any(axis=1))
    for step in range(1,max(stops)+1):
        n = 12
        idx = np.concatenate([rng.integers(len(y),size=(3*n)//4),rng.choice(pos,size=n//4,replace=True)])
        before, target = views[idx], y[idx]
        with torch.autocast("cuda", dtype=torch.float16):
            pred, graph_logits, embedded = model(before,None if take is None else take[idx])
        ce = -pred.float().log_softmax(dim=-1).gather(-1,target[...,None]).squeeze(-1)
        ce = (ce*weight[torch.arange(13,device="cuda"),target]).mean()
        reviewed = (target==1) | (target==2)
        flips = F.binary_cross_entropy_with_logits((pred[...,1]-pred[...,2]).float(),
                                                  (target==1).float(),reduction="none")
        graph_loss = F.binary_cross_entropy_with_logits(graph_logits.float(),graph[idx])
        preserve = (1-(embedded*before).sum(-1)).mean()
        objective = ce+.36*(flips*reviewed).sum()/reviewed.sum().clamp_min(1)+.22*graph_loss+.20*preserve
        opt.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(groups[0]["params"]+low_rank,3)
        opt.step()
        if step in stops:
            if not torch.isfinite(objective.detach()):
                raise ValueError("Nonfinite loss in visual supervision")
            yield step, model, weight


@torch.inference_mode()
def predict(model, weight, bank, tokens):
    model.eval()
    images = torch.as_tensor(bank["views"],device="cuda")
    prediction = []
    for i in range(0,len(images),24):
        with torch.autocast("cuda", dtype=torch.float16):
            logits,_,_ = model(images[i:i+24],None if tokens is None else tokens[i:i+24])
        prediction.append((logits.float()-weight.log()).softmax(-1).cpu())
    model.train()
    return torch.cat(prediction).numpy()


def experiment(a,b,ra,rb,ga,gb,token_a,token_b,base,encoder,selected=None):
    with threadpool_limits(limits=2):
        graph, clinical, actual, neighbor = pair_context(a,b,ga,gb,eligible(ra,ra))
    legal = eligible(rb,rb)
    labels = graph_targets(ga)
    incidence = [(a["labels"]==k).sum(axis=1).mean() for k in (1,2)]
    initial = stats(shortlist(base,legal,1)[:,0],rb,b["labels"],actual,b["teacher"])[0]
    rows = [dict(mode="Final_D",step=0,option=-1,seed=-1,**initial)]
    for mode in MODES:
        stops = STEPS if selected is None else (selected[mode]["step"],)
        options = range(len(OPTIONS)) if selected is None else (selected[mode]["option"],)
        source, target = (token_a,token_b) if mode=="attention_lora" else (None,None)
        predictions = []
        for seed in ((42,) if selected is None else SEEDS):
            for step, model, w in fit(mode,encoder,a,source,labels,seed,stops):
                pred = predict(model,w,b,target)
                for ix in options:
                    top = ranking(pred,b["labels"],incidence,(graph,clinical),base,legal,OPTIONS[ix])
                    metric = stats(top,rb,b["labels"],actual,b["teacher"])[0]
                    rows.append(dict(mode=mode,step=step,option=ix,seed=seed,**metric))
                if selected is not None:
                    predictions.append(pred)
                    package = {k:v.cpu() for k,v in model.state_dict().items()
                               if not (k.startswith("block.") or k.startswith("norm.") or k.startswith("projection."))
                               or ".qkv.down" in k or ".qkv.up" in k}
                    torch.save(dict(state=package,weights=w.cpu(),prior=model.prior.cpu(),mode=mode,
                                    incidence=list(map(float,incidence))),OUT/f"{mode}_{seed}.pt")
        if selected is not None:
            pred = np.mean(predictions,axis=0)
            top = ranking(pred,b["labels"],incidence,(graph,clinical),base,legal,OPTIONS[ix])
            metric, pairs, _, _ = stats(top,rb,b["labels"],actual,b["teacher"])
            ap = average_precision_score(b["labels"]==1,pred[...,1],average="micro")
            rows.append(dict(mode=mode,step=step,option=ix,seed=-1,positive_ap=ap,**metric))
            save_table(pairs,OUT/f"{mode}_val_pairs.csv")
            np.save(OUT/f"{mode}_val_probs.npy",pred)
    if selected is not None:
        torch.save(neighbor,OUT/"neighbor_projection.pt")
    return pd.DataFrame(rows)


def run():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    tr, ta = core("train")
    vr, va = core("val")
    g, h = graph_bank(tr,"train"),graph_bank(vr,"val")
    _,_,t1,s1 = input_identity("train")
    _,_,t2,s2 = input_identity("val")
    seal(OUT/"protocol.json",{
        "manifest":file_hash(CFG.manifest_path),"prefixes":[s1,s2],"revision":REVISION,
        "sources":{p:file_hash(Path(__file__).with_name(p)) for p in ("clinical_visual_tail.py","prepare.py",
                  "prompt_finding.py","supervised_neighbors.py","data.py")},
        "steps":list(STEPS),"seeds":list(SEEDS),"settings":[list(x) for x in OPTIONS],
        "selection":"Matched frozen/LoRA parameters chosen only on TRAIN folds. Maximize the weaker "
                    "target margin while penalizing high report concentration and positive omissions.",
        "modification":"Learn rank-8 Q/V updates in final visual attention. Freeze remaining pretrained layers. "
                       "Train on report finding states and frequent typed graph facts; preserve original embedding.",
    })
    base_model, _, _, rev, _ = load_encoder(CFG,revision=REVISION,target_device="cuda")
    if rev!=REVISION:
        raise ValueError("Unexpected image backbone")
    vision = base_model.visual
    input_t = extract_prelast(t1,vision.trunk.blocks[-2],tr)
    input_v = extract_prelast(t2,vision.trunk.blocks[-2],vr)
    encoder = vision.trunk.blocks[-1],vision.trunk.norm,vision.head
    del base_model,vision
    torch.cuda.empty_cache()
    def take(ix):
        return {k:v[ix] for k,v in ta.items()}
    logs = []
    for fold,(a,b) in enumerate(train_folds(tr),1):
        a = a[exclude_overlaps(tr.iloc[a],tr.iloc[b])]
        x,y = take(a),take(b)
        base = score(base_weight(fold,device="cpu"),y["views"],y["text"])
        result = experiment(x,y,tr.iloc[a],tr.iloc[b],[g[i] for i in a],[g[i] for i in b],
                            input_t[a],input_t[b],base,encoder)
        result["fold"]=fold
        logs.append(result)
        save_table(result,OUT/f"fold{fold}.csv")
        print(f"Visual attention TRAIN fold {fold} complete",flush=True)
    mean = pd.concat(logs).groupby(["mode","step","option"],as_index=False).mean(numeric_only=True)
    old = mean[mean["mode"].eq("Final_D")].iloc[0]
    mean["score"] = (np.minimum((mean.clinical-.50)/.045,(mean.radgraph_er-.35)/.04)
                     -.65*np.maximum(mean.concentration-.33,0)-1.3*np.maximum(old.pos_keep-mean.pos_keep,0))
    ordered = mean.sort_values(["score","clinical","radgraph_er"],ascending=False)
    bets = {}
    for mode in MODES:
        row = ordered[ordered["mode"].eq(mode)].iloc[0]
        bets[mode]=dict(step=int(row.step),option=int(row.option))
    keep=exclude_overlaps(tr,vr)
    seal(OUT/"selection.json",dict(settings=bets,train_uids=tr.uid.iloc[keep].tolist(),
                                   protocol_sha256=file_hash(OUT/"protocol.json")))
    save_table(mean,OUT/"inner_means.csv")
    base=score(base_weight(device="cpu"),va["views"],va["text"])
    result=experiment(take(keep),va,tr.iloc[keep],vr,[g[i] for i in keep],h,input_t[keep],
                      input_v,base,encoder,selected=bets)
    save_table(result,OUT/"val.csv")
    print(result.round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
