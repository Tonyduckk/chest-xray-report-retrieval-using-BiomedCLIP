"""BiomedCLIP feature banks, query/gallery transformations and the training objective."""
from dataclasses import replace
import json

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from prepare import ARCHIVE, CFG, OUT, REVISION
from retrieval.features import load_features
from retrieval.report_evaluation import _load_labels
from retrieval.semantic import load_report_features
from retrieval.utils import file_hash
from design import LR, DECAY


def gpu(array):
    return torch.as_tensor(array, device="cuda")


def unit(x):
    return F.normalize(x, dim=-1)


def load_bank(split):
    if split not in ("train", "val"):
        raise ValueError("Follow-up accepts TRAIN and VAL only")
    front = load_features(replace(CFG, view="frontal"), split)
    side = load_features(replace(CFG, view="lateral"), split)
    assert front.rows.uid.equals(side.rows.uid)
    bank = dict(images=gpu(np.stack([front.images, side.images], axis=1)),
                texts=gpu(front.texts), teacher=gpu(load_report_features(CFG, split)))
    path = OUT / "features" / f"{split}.npz"
    marker = json.loads(path.with_suffix(".json").read_text())
    assert marker["sha256"] == file_hash(path) and marker["revision"] == REVISION
    assert marker["manifest_sha256"] == file_hash(CFG.manifest_path)
    with np.load(path, allow_pickle=False) as archive:
        assert archive["uids"].tolist() == front.rows.uid.tolist()
        bank.update({k: gpu(archive[k]) for k in archive.files if k != "uids"})
    if split == "train":
        path = ARCHIVE / "runs/adaptation_v4_20261107/train_clinical_labels.npz"
        with np.load(path, allow_pickle=False) as archive:
            assert archive["uids"].tolist() == front.rows.uid.tolist()
            assert archive["reports"].tolist() == front.rows.report.tolist()
            labels = archive["labels"][:, :13]
    else:
        labels = _load_labels(CFG.run_dir / "val/chexbert_pairs.csv", front.rows)[:, :13]
    assert np.isin(labels, (0,1,2,3)).all()
    bank["labels"] = gpu(labels.astype(np.int64))
    return front.rows, bank


def select(bank, indices):
    return {k: v[indices] for k,v in bank.items()}


def eligible(left, right):
    return ((left.group_id.to_numpy()[:,None] != right.group_id.to_numpy())
            & (left.report_group.to_numpy()[:,None] != right.report_group.to_numpy()))


def inputs(bank, s):
    views = bank["images"]
    if "padded" in s:
        views = unit(torch.lerp(views, bank["padded"], s["padded"]))
    if "patch" in s:
        views = unit(torch.lerp(views, bank["patches"], s["patch"]))
    texts = bank["texts"]
    if "section" in s:
        sections = unit(torch.lerp(bank["findings"], bank["impression"], s["impression_share"]))
        texts = unit(torch.lerp(texts, sections, s["section"]))
    return dict(views=views, texts=texts, **{k: bank[k] for k in ("hidden","cls","text_hidden","text_raw")})


class LowRank(nn.Module):
    def __init__(self, n_in, n_out, rank):
        super().__init__()
        self.down = nn.Linear(n_in, rank, bias=False)
        self.up = nn.Linear(rank, n_out, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(self.down(x))


class Retriever(nn.Module):
    def __init__(self, setting, frozen):
        super().__init__()
        self.s = setting
        self.w = nn.Linear(512,512,bias=False)
        nn.init.eye_(self.w.weight)
        family = setting["family"]
        self.side = nn.Linear(512,512,bias=False) if family == "view_specific" else None
        if self.side is not None:
            nn.init.zeros_(self.side.weight)
        self.visual = LowRank(3072,768,setting["rank"]) if family in ("visual_lora","both_lora") else None
        self.text = LowRank(640,512,setting["rank"]) if family in ("text_lora","both_lora") else None
        self.frozen = frozen

    def image(self, prepared, idx):
        views = prepared["views"][idx]
        if self.visual is not None:
            cls = prepared["cls"][idx] + self.visual(prepared["hidden"][idx])
            norm = F.layer_norm(cls, (768,), self.frozen["norm_w"], self.frozen["norm_b"], self.frozen["norm_eps"])
            views = unit(F.linear(norm, self.frozen["visual_proj"]))
        a = self.s.get("frontal", 0.5)
        if self.training and "drop_view" in self.s:
            draw = torch.rand((len(views),1), device=views.device)
            probability = self.s["drop_view"]
            a = torch.where(draw < probability/2, 0., torch.where(draw < probability, 1., a))
        frontal, lateral = views.unbind(1)
        merged = unit(a*frontal + (1-a)*lateral)
        projected = self.w(merged)
        if self.side is not None:
            projected = projected + self.s["side_reg"]*self.side((frontal-lateral)/2)
        return unit(projected)

    def report(self, prepared, idx):
        if self.text is None:
            return prepared["texts"][idx]
        hidden = prepared["text_hidden"][idx]
        return unit(prepared["text_raw"][idx] + self.text(hidden))

    def optimizer(self):
        tail = [p for m in (self.visual,self.text) if m is not None for p in m.parameters()]
        heads = list(self.w.parameters()) + ([] if self.side is None else list(self.side.parameters()))
        groups = [{"params": heads, "lr": self.s.get("lr",LR)}]
        if tail:
            groups.append({"params":tail, "lr":self.s["tail_lr"]})
        return torch.optim.AdamW(groups, weight_decay=self.s.get("decay",DECAY), fused=True)


def targets(bank, rows, setting):
    unique = np.flatnonzero(~rows.report_group.duplicated().to_numpy())
    allow = gpu(eligible(rows,rows.iloc[unique]))
    assert allow.any(dim=1).all()
    idx = gpu(unique)
    p, n = (bank["labels"].eq(code).float() for code in (1,2))
    cp, cn = p[idx], n[idx]
    cost = setting.get("flip_cost",1.)
    if "rare" in setting:
        freq = p.sum(0).clamp_min(5)
        p = p * (freq.median()/freq).pow(setting["rare"]).clamp(0.25,4.)
    pt, nt = p.sum(1,keepdim=True), n.sum(1,keepdim=True)
    a = p @ (cp-cost*cn).T / pt.clamp_min(1e-6)
    b = n @ (cn-cost*cp).T / nt.clamp_min(1)
    compat = (a+b) / ((pt>0).float()+(nt>0).float()).clamp_min(1)
    teacher = unit(bank["teacher"])
    sem = ((teacher @ teacher[idx].T)/0.06128100156217449).masked_fill(~allow,-torch.inf)
    clinical = sem + compat/setting.get("clinical_temp",0.25)
    soft = torch.lerp(sem.softmax(1), clinical.softmax(1), 0.9052364266)
    bad = ((p @ cn.T + n @ cp.T)>0) & allow if "hard" in setting else None
    good = ((compat>0) & allow & ~bad) if bad is not None else None
    return idx, allow, soft, bad, good


def loss_step(model, prepared, data, batch):
    unique, allowed, target, bad, good = data
    logits = (model.image(prepared,batch) @ model.report(prepared,unique).T)/0.07
    mask = allowed[batch]
    logs = logits.masked_fill(~mask, -torch.inf).log_softmax(1).masked_fill(~mask,0.)
    loss = -(target[batch]*logs).sum(1).mean()
    if bad is not None:
        neg, pos = bad[batch], good[batch]
        active = neg.any(1) & pos.any(1)
        gap = (logits.masked_fill(~neg,-1e4).amax(1) - logits.masked_fill(~pos,-1e4).amax(1))
        loss = loss + model.s["hard"] * (F.softplus(gap+0.5)*active).sum()/active.sum().clamp_min(1)
    return loss


def ridge(x, y, shrink):
    xm, ym = x.mean(0), y.mean(0)
    centered = x-xm
    gram = centered.T @ centered
    gram.diagonal().add_(shrink * (gram.diagonal().mean().item()+1e-6))
    return xm, ym, torch.linalg.solve(gram,centered.T @ (y-ym))


@torch.no_grad()
def fit_support(bank, rows, s):
    unique = gpu(np.flatnonzero(~rows.report_group.duplicated().to_numpy()))
    raw = unit(bank["images"].mean(1))
    if "axes" in s:
        p,n = (bank["labels"].eq(code).float() for code in (1,2))
        # Use TRAIN event totals, matching the cohort-level clinical utility function.
        q = p/p.sum(1).mean().clamp_min(0.1)-n/n.sum(1).mean().clamp_min(0.1)
        r = p-n
        return dict(q=ridge(raw,q,s["ridge"]), r=ridge(bank["texts"][unique],r[unique],s["ridge"]))
    if "neighbor_blend" in s:
        return dict(raw=raw, paired=bank["texts"])
    if "hub" in s:
        return dict(support_views=bank["images"])
    return {}


@torch.no_grad()
def score(model, prepared, support):
    model.eval()
    q = torch.cat([model.image(prepared, sl) for sl in torch.arange(len(prepared["views"]),device="cuda").split(128)])
    r = model.report(prepared,slice(None))
    raw = unit(prepared["views"].mean(1))
    s = model.s
    if "neighbor_blend" in s:
        sim, idx = (raw @ support["raw"].T).topk(s["k"])
        neighbor = unit(((sim/0.05).softmax(1).unsqueeze(-1)*support["paired"][idx]).sum(1))
        q = unit(torch.lerp(q, neighbor, s["neighbor_blend"]))
    scores = q @ r.T
    if "axes" in s:
        def predict(x, result):
            xm, ym, coef = result
            return (x-xm) @ coef + ym
        scores += s["axes"] * (predict(raw,support["q"]) @ predict(r,support["r"]).T)
    if "hub" in s:
        support_q = model.image({"views":support["support_views"]}, slice(None))
        scores -= s["hub"] * (support_q @ r.T).topk(s["k"],dim=0).values.mean(0)[None,:]
    return scores
