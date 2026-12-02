"""Learn evidence for thirteen findings from frozen BiomedCLIP views and local text prompts."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from augment_utility import load_extra
from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards,
                  read, save_table, score, seal, shortlist, stats, train_folds)
from neighbor_reports import clinical_reward, unit
from prepare import REVISION, encode_texts, load_encoder
from retrieval.clinical import CONDITIONS
from supervised_neighbors import neighbor_mass, train_metric
from utility_calibration import exclude_overlaps


OUT = RUN / "prompt_findings"
ART = tuple(CONDITIONS[:13])
PROMPT_PAIRS = (
    ("Widened cardiomediastinal silhouette.", "Normal cardiomediastinal silhouette."),
    ("Enlarged cardiac silhouette.", "Normal heart size."),
    ("There is a focal pulmonary opacity.", "The lungs are clear."),
    ("A pulmonary nodule is present.", "No suspicious pulmonary nodule."),
    ("There is interstitial pulmonary edema.", "Normal pulmonary vascularity."),
    ("There is focal airspace consolidation.", "No focal airspace consolidation."),
    ("Airspace opacity consistent with pneumonia.", "No focal pneumonia."),
    ("There is basilar atelectasis.", "Well expanded lungs without atelectasis."),
    ("A pneumothorax is visible.", "No pneumothorax."),
    ("There is pleural effusion.", "The costophrenic angles are sharp."),
    ("There is pleural thickening.", "No pleural thickening."),
    ("There is a visible rib fracture.", "No acute osseous abnormality."),
    ("A support line or tube is visible.", "No support devices are present."),
)
REGIMES = tuple(product(("global", "prompt"), (.22, .45)))
CHECKPOINTS = (125, 325, 650)
RANKING = tuple(product((.25, .55, .85), (.70, 1.1), (.0, .30), (.0, .27)))
SEEDS = (42, 43, 137)


@torch.inference_mode()
def prototypes():
    path = OUT / "prompts.npz"
    record = OUT / "prompts.json"
    signature = {"revision": REVISION, "class_order": list(ART), "phrases": [list(x) for x in PROMPT_PAIRS]}
    if path.exists():
        seal(record, {**signature, "sha256": file_hash(path)})
        with np.load(path, allow_pickle=False) as data:
            return data["vectors"]
    model, _, tokenizer, revision, _ = load_encoder(CFG, revision=REVISION, target_device="cuda")
    if revision != REVISION:
        raise ValueError("Unexpected BiomedCLIP revision")
    text = []
    for phrase in PROMPT_PAIRS:
        for statement in phrase:
            text.extend([statement, "Chest radiograph. " + statement])
    vectors = unit(encode_texts(text, model, tokenizer).reshape(13, 2, 2, 512).mean(axis=2))
    np.savez(path, vectors=vectors)
    seal(record, {**signature, "sha256": file_hash(path)})
    return vectors


def read_regions(path, rows, views, paired=True):
    with np.load(path, allow_pickle=False) as raw:
        if raw["uids"].tolist() != rows.uid.tolist():
            raise ValueError("Regional features differ from the study manifest")
        expected = (np.linalg.norm(views, axis=-1) > 0) if not paired else np.ones(views.shape[:2], bool)
        baseline = np.sum(views * raw["global_images"], axis=-1)
        if np.min(baseline[expected]) < .9999:
            raise ValueError("Regional features do not match frozen BiomedCLIP")
        return raw["regions"]


class CueHead(nn.Module):
    """Use report prompts to extract per-finding cues from full views and patches."""
    def __init__(self, mode, vectors, prior):
        super().__init__()
        self.mode = mode
        self.visual = nn.Sequential(nn.Linear(512, 104), nn.LayerNorm(104), nn.GELU(), nn.Dropout(.13))
        self.head = nn.Linear(104 * 2, 13 * 4)
        self.register_buffer("prior", torch.as_tensor(prior).clamp_min(.0015).log())
        if mode == "prompt":
            self.register_buffer("patterns", torch.as_tensor(vectors).reshape(26, 512))
            self.down = nn.Linear(512, 32, bias=False)
            self.up = nn.Linear(32, 512, bias=False)
            nn.init.zeros_(self.up.weight)
            self.cues = nn.Parameter(torch.zeros(13, 4, 4))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, views, regions):
        mask = (views != 0).any(dim=-1)
        codes = self.visual(views * 6) * mask[..., None]
        logits = self.head(codes.flatten(1)).reshape(-1, 13, 4) + self.prior
        if self.mode == "prompt":
            prompt = self.patterns.T
            patches = regions.float()
            aligned = F.normalize(patches + .25*self.up(F.gelu(self.down(patches))), dim=-1)
            per_patch = (aligned @ prompt).reshape(len(views), 32, 13, 2)
            flat_mask = mask.repeat_interleave(16, dim=1)
            high = .085*((per_patch/.085).masked_fill(~flat_mask[..., None, None], -1e4).logsumexp(1)
                         - flat_mask.sum(1).log()[:, None, None])
            overall = ((views @ prompt) * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            cue = torch.cat((high, overall.reshape(-1, 13, 2)), dim=2)
            logits = logits + torch.einsum("blc,lck->blk", cue*7, self.cues)
        return logits


def train_head(images, regions, tags, vectors, config, seed, stops):
    mode, balance = config
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    prior = (np.stack([(tags == i).mean(axis=0) for i in range(4)], axis=-1) + .005).astype(np.float32)
    weight = torch.as_tensor(prior**-balance, device="cuda")
    weight = weight / weight.mean(dim=1, keepdim=True)
    head = CueHead(mode, vectors, prior).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=.0017, weight_decay=.025, fused=True)
    x, r, y = (torch.as_tensor(z, device="cuda") for z in (images, regions, tags.astype(np.int64)))
    for step in range(1, max(stops)+1):
        ix = rng.integers(len(x), size=72)
        truth = y[ix]
        pred = head(x[ix], r[ix])
        loss = -(pred.log_softmax(dim=-1).gather(dim=-1, index=truth[..., None]).squeeze(-1)
                 * weight[torch.arange(truth.shape[1], device="cuda"), truth]).mean()
        known_polarity = (truth == 1) | (truth == 2)
        polarity = F.binary_cross_entropy_with_logits(pred[..., 1] - pred[..., 2], (truth == 1).float(),
                                                      reduction="none")
        loss = loss + .40 * (polarity * known_polarity).sum() / known_polarity.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 3)
        opt.step()
        if step in stops:
            if not torch.isfinite(loss.detach()):
                raise ValueError("Nonfinite clinical training loss")
            yield step, head, weight


@torch.inference_mode()
def probabilities(model, weights, images, regions, temperature):
    model.eval()
    x = torch.as_tensor(images, device="cuda")
    r = torch.as_tensor(regions, device="cuda")
    out = torch.cat([((model(a, b) - weights.log()) / temperature).softmax(dim=-1).cpu()
                    for a, b in zip(x.split(128), r.split(128), strict=True)]).numpy()
    model.train()
    return out


def pair_context(a, b, train_graph, reference_graph, allow):
    n = len(a["views"])
    af, bf = [z["views"].reshape(len(z["views"]), -1) for z in (a, b)]
    pca = PCA(n_components=192, svd_solver="randomized", random_state=42).fit(af)
    views = [torch.from_numpy(unit(pca.transform(v))) for v in (af, bf)]
    exact = graph_rewards(train_graph + reference_graph)
    similarity, models, _ = train_metric(*views, exact[:n, :n], a["labels"], allow, 1.4)
    vote = neighbor_mass(similarity[1.4, 90], 115, .085)
    model = dict(mean=torch.from_numpy(pca.mean_), pca=torch.from_numpy(pca.components_), head=models[1.4, 90])
    return (vote @ exact[:n, n:], vote @ clinical_reward(a["labels"], b["labels"]),
            exact[n:, n:], model)


def local_clinical(probs, candidates, positives, negatives, polarity_cost):
    cp, cn = [(candidates == i).astype(np.float32) for i in (1, 2)]
    pos = probs[..., 1] @ (cp - polarity_cost*cn).T / positives
    neg = probs[..., 2] @ (cn - polarity_cost*cp).T / negatives
    return .5 * (pos + neg)


def ranking(probs, labels, incidence, evidence, cosine, mask, settings):
    graph, neighbor = evidence
    blend, cost, cosine_weight, correction = settings
    exp = local_clinical(probs, labels, *incidence, cost)
    if correction:
        exp -= correction*exp.mean(axis=0, keepdims=True)
    value = graph + .26*((1-blend)*neighbor + blend*exp) + cosine_weight*cosine
    return shortlist(value, mask, 1)[:, 0]


def partition(ar, br, a, b, ga, gb, a_regions, b_regions, extra, vectors, cosine, fixed=None):
    erows, eb, er = extra
    x = np.flatnonzero(~(erows.uid.isin(br.uid) | erows.report_group.isin(br.report_group)
                         | erows.image_hash.isin(set(br.frontal_hash) | set(br.lateral_hash))))
    views = np.concatenate([a["views"], eb["views"][x]])
    regions = np.concatenate([a_regions, er[x]])
    tags = np.concatenate([a["labels"], eb["labels"][x]])
    incidence = tuple(float((tags == v).sum(axis=1).mean()) for v in (1, 2))
    with threadpool_limits(limits=2):
        graph, clinical, reference, neighbor_model = pair_context(a, b, ga, gb, eligible(ar, ar))
    allowed = eligible(br, br)
    original = stats(shortlist(cosine, allowed, 1)[:, 0], br, b["labels"], reference, b["teacher"])[0]
    result = [dict(regime=-1, step=0, setting=-1, seed=42, **original)]
    old = shortlist(graph + .26*clinical, allowed, 1)[:, 0]
    result.append(dict(regime=-2, step=0, setting=-1, seed=42, **stats(old, br, b["labels"], reference, b["teacher"])[0]))
    configs = range(len(REGIMES)) if fixed is None else fixed
    for i in configs:
        stops, seeds, settings = (CHECKPOINTS, (42,), range(len(RANKING))) if fixed is None else (
            (fixed[i]["step"],), SEEDS, (fixed[i]["setting"],))
        blend_prob = []
        for seed in seeds:
            for step, model, weight in train_head(views, regions, tags, vectors, REGIMES[i], seed, stops):
                prediction = probabilities(model, weight, b["views"], b_regions, 1.0)
                for j in settings:
                    top = ranking(prediction, b["labels"], incidence, (graph, clinical), cosine, allowed, RANKING[j])
                    metric = stats(top, br, b["labels"], reference, b["teacher"])[0]
                    result.append(dict(regime=i, step=step, setting=j, seed=seed, **metric))
                if fixed is not None:
                    blend_prob.append(prediction)
                    torch.save(dict(state={k:v.cpu() for k,v in model.state_dict().items()}, weights=weight.cpu(),
                                    class_order=list(ART), mode=REGIMES[i][0], incidence=incidence),
                               OUT / f"regime{i}_seed{seed}.pt")
        if fixed is not None:
            averaged = np.mean(blend_prob, axis=0)
            top = ranking(averaged, b["labels"], incidence, (graph, clinical), cosine, allowed, RANKING[j])
            metric, pairs, _, _ = stats(top, br, b["labels"], reference, b["teacher"])
            ap = average_precision_score(b["labels"] == 1, averaged[..., 1], average="micro")
            result.append(dict(regime=i, step=step, setting=j, seed=-1, positive_ap=ap, **metric))
            save_table(pairs, OUT / f"{REGIMES[i][0]}_val_pairs.csv")
            np.save(OUT / f"{REGIMES[i][0]}_val_probs.npy", averaged)
    if fixed is not None:
        torch.save(neighbor_model, OUT / "neighbor_projection.pt")
    return pd.DataFrame(result)


def run():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    vec = prototypes()
    lock_source = ("prompt_finding.py", "supervised_neighbors.py", "prepare.py",
                   "data.py", "augment_utility.py", "neighbor_reports.py")
    seal(OUT / "protocol.json", {
        "manifest": file_hash(CFG.manifest_path), "prompts": file_hash(OUT / "prompts.npz"),
        "extra": file_hash(RUN / "single_view/labels.complete.json"),
        "local_train": file_hash(RUN / "features/train.npz"),
        "sources": {p: file_hash(Path(__file__).with_name(p)) for p in lock_source},
        "regimes": [list(v) for v in REGIMES], "ranking": [list(v) for v in RANKING], "seeds": list(SEEDS),
        "selection": "Maximize the smaller normalized margin to the two absolute goals on three TRAIN folds, "
                     "with concentration and loss of positives penalized. Freeze one matched global and one "
                     "regional configuration. Mean class probabilities from three fixed seeds in validation.",
    })
    tr, train = core("train")
    gt = graph_bank(tr, "train")
    reg = read_regions(RUN / "features/train.npz", tr, train["views"])
    erows, ex, _ = load_extra()
    extra = erows, ex, read_regions(RUN / "single_view/train.npz", erows, ex["views"], paired=False)
    def take(ids):
        return {k: x[ids] for k, x in train.items()}
    tables = []
    for k, (a, b) in enumerate(train_folds(tr), 1):
        path = OUT / f"fold{k}.csv"
        if path.exists():
            tables.append(pd.read_csv(path))
            continue
        a = a[exclude_overlaps(tr.iloc[a], tr.iloc[b])]
        x, y = take(a), take(b)
        base = score(base_weight(k, device="cpu"), y["views"], y["text"])
        result = partition(tr.iloc[a], tr.iloc[b], x, y, [gt[i] for i in a], [gt[i] for i in b],
                           reg[a], reg[b], extra, vec, base)
        result["fold"] = k
        save_table(result, path)
        tables.append(result)
        print(f"Prompt clinical head TRAIN fold {k}: {len(result)-2} ranking evaluations", flush=True)
    combined = pd.concat(tables).groupby(["regime", "step", "setting"], as_index=False).mean(numeric_only=True)
    baseline = combined[combined.regime.eq(-1)].iloc[0]
    combined["goal"] = (np.minimum((combined.clinical-.50)/.045, (combined.radgraph_er-.35)/.04)
                        - .6*np.maximum(combined.concentration-.33, 0)
                        - 1.5*np.maximum(baseline.pos_keep-combined.pos_keep, 0))
    order = combined[combined.regime.ge(0)].sort_values(["goal", "clinical", "radgraph_er"], ascending=False)
    fixed = {}
    for mode in ("global", "prompt"):
        row = next(r for r in order.itertuples(index=False) if REGIMES[r.regime][0] == mode)
        fixed[int(row.regime)] = {"setting": int(row.setting), "step": int(row.step)}
    vr, val = core("val")
    vg = graph_bank(vr, "val")
    keep = exclude_overlaps(tr, vr)
    seal(OUT / "selection.json", {"config": {str(k):v for k,v in fixed.items()}, "train_uids": tr.uid.iloc[keep].tolist(),
                                  "protocol_sha256": file_hash(OUT / "protocol.json")})
    save_table(combined, OUT / "inner_means.csv")
    base = score(base_weight(device="cpu"), val["views"], val["text"])
    val_reg = read_regions(RUN / "features/val.npz", vr, val["views"])
    result = partition(tr.iloc[keep], vr, take(keep), val, [gt[i] for i in keep], vg, reg[keep], val_reg,
                       extra, vec, base, fixed=fixed)
    result["method"] = result.regime.map({-1:"Final_D", -2:"neighbor_baseline",
                                         **{i:reg[0] for i,reg in enumerate(REGIMES)}})
    save_table(result, OUT / "val.csv")
    print(result.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
