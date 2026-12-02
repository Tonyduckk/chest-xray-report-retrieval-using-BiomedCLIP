"""Train typed RadGraph phrase and anatomy evidence in shared BiomedCLIP regions."""
from collections import Counter
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from data import (CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards, read,
                  save_table, score, seal, shortlist, stats, train_folds)
from entity_cache import ATOM_PATH, load_atoms
from utility_calibration import exclude_overlaps, expected_clinical, fit_probe


REGIONS = RUN / "features"
FAMILIES = ("unscoped_phrases", "localized_phrases")
STEPS = (75, 210)
RANK = tuple(product((0.35, 1.0, 1.8), (0.08, 0.16, 0.28)))
SETTINGS = tuple(product(FAMILIES, STEPS, RANK))


def phrase_facts(graph):
    entities = graph["entities"]
    facts = {}
    for obj in entities.values():
        key = (obj["tokens"], obj["label"], bool(obj["relations"]))
        destinations = {entities[end]["tokens"] for relation, end in obj["relations"]
                        if relation == "located_at" and end in entities}
        facts.setdefault(key, set()).update(destinations)
    return facts


def phrase_items(facts, scoped):
    atoms = {(*a, "") for a in facts}
    if scoped:
        atoms.update((*a, location) for a, locations in facts.items() for location in locations)
    return atoms


def local_cache(rows, split):
    filename = REGIONS / f"{split}.npz"
    marker = read(filename.with_suffix(".json"))
    if (marker["sha256"] != file_hash(filename)):
        raise ValueError(f"Unverified regions for {split}")
    with np.load(filename, allow_pickle=False) as source:
        regions = source["regions"]
        if source["uids"].tolist() != rows.uid.to_list() or regions.shape != (len(rows), 2, 16, 512):
            raise ValueError("Misaligned image regions")
    return regions


def reduce_embeddings(train, query, train_vectors, query_vectors, phrase_embeddings, terms):
    rng = np.random.default_rng(104)
    image_samples = train.reshape(-1, 512)
    sample = image_samples[rng.choice(len(image_samples), size=min(10500, len(image_samples)), replace=False)]
    vocabulary = np.stack([phrase_embeddings[t] for t in terms])
    # Learn the same linear coordinate system for the two sides of BiomedCLIP.
    pca = PCA(n_components=96, svd_solver="randomized", random_state=42).fit(
        np.concatenate([sample, vocabulary]).astype(np.float32))

    def image(regions, globals_):
        z = pca.transform(regions.reshape(-1, 512).astype(np.float32)).reshape(len(regions), 32, 96)
        whole = pca.transform(globals_.mean(axis=1))
        return tuple(torch.from_numpy(k) for k in (z, whole))

    return image(train, train_vectors), image(query, query_vectors), pca


class LocalPhraseEvidence(nn.Module):
    def __init__(self, types):
        super().__init__()
        self.image = nn.Linear(96, 64, bias=False)
        self.language = nn.Linear(96, 64, bias=False)
        self.offset = nn.Embedding(types, 64)
        nn.init.normal_(self.offset.weight, std=0.03)
        self.odds_adjustment = nn.Embedding(types, 1)
        nn.init.zeros_(self.odds_adjustment.weight)

    def forward(self, local, whole, terms, anatomy, types, use_location, prior):
        regions = F.normalize(self.image(local), dim=-1)
        full = F.normalize(self.image(whole), dim=-1)
        term = F.normalize(self.language(terms) + self.offset(types), dim=-1)
        position = F.normalize(self.language(anatomy), dim=-1)
        observation = regions @ term.T
        location = (regions @ position.T) * use_location
        # A named anatomical site contributes in the same region as the observation.
        pooling = 0.18 * (torch.logsumexp((observation + 0.45 * location) / 0.18, dim=1)
                          - np.log(regions.shape[1]))
        return prior + self.odds_adjustment(types).ravel() + 4.5 * pooling + 3.0 * (full @ term.T)


def vocabulary_targets(facts, embeddings, pca, scoped):
    rows = [phrase_items(f, scoped) for f in facts]
    counts = Counter(a for r in rows for a in r)
    keys = sorted(k for k, n in counts.items() if n >= 4)
    vocab = {a: i for i, a in enumerate(keys)}
    tags = sorted({(a[1], a[2]) for a in keys})
    positions = {tag: j for j, tag in enumerate(tags)}
    term = pca.transform(np.stack([embeddings[a[0]] for a in keys]))
    pos = pca.transform(np.stack([embeddings[a[3]] if a[3] else pca.mean_ for a in keys]))
    mask = np.array([bool(a[3]) for a in keys], dtype=np.float32)
    types = np.array([positions[(a[1], a[2])] for a in keys], dtype=np.int64)
    presence = np.zeros((len(facts), len(keys)), dtype=np.float32)
    for i, entries in enumerate(rows):
        presence[i, [vocab[a] for a in entries if a in vocab]] = 1
    return keys, presence, (term, pos, types, mask), tags


def fit_evidence(train, query, facts, embeddings, pca, scoped):
    keys, presence, inputs, tags = vocabulary_targets(facts, embeddings, pca, scoped)
    prior = (presence.sum(axis=0) + 0.5) / (len(presence) + 1)
    word = tuple(torch.from_numpy(a) for a in (*inputs, np.log(prior / (1 - prior))))
    presence = torch.from_numpy(presence)
    rarity = torch.from_numpy((0.08 / prior).clip(1, 4.5))
    weights = torch.from_numpy(np.sqrt(prior))
    torch.manual_seed(747)
    rng = torch.Generator().manual_seed(2113)
    head = LocalPhraseEvidence(len(tags))
    opt = torch.optim.AdamW(head.parameters(), lr=0.0015, weight_decay=0.02)
    history, values, states = [], {}, {}
    for step in range(1, max(STEPS) + 1):
        images = torch.randint(len(presence), (56,), generator=rng)
        index = torch.multinomial(weights, min(256, len(keys)), replacement=False, generator=rng)
        output = head(*(a[images] for a in train), *(a[index] for a in word))
        target = presence[images[:, None], index]
        loss = F.binary_cross_entropy_with_logits(output, target, pos_weight=rarity[index])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        history.append(float(loss.detach()))
        if step in STEPS:
            with torch.no_grad():
                # Remove the positive loss weighting from the returned probability scale.
                result = [torch.sigmoid(head(*p, *word) - rarity.log())
                          for p in zip(*(a.split(48) for a in query), strict=True)]
            values[step] = torch.cat(result).numpy()
            states[step] = {k: v.detach().clone() for k, v in head.state_dict().items()}
    return values, dict(keys=keys, tags=tags, word=word, states=states,
                        trace=(float(np.mean(history[:15])), float(np.mean(history[-15:]))))


def graph_utility(prediction, keys, facts, size, scoped):
    vocab = {a: i for i, a in enumerate(keys)}
    n, width = prediction.shape
    candidate = np.empty((n, len(facts)), dtype=np.float32)
    parent = np.zeros((len(facts), width), dtype=np.float32)
    if not scoped:
        for j, graph in enumerate(facts):
            idx = [vocab[(*atom, "")] for atom in graph if (*atom, "") in vocab]
            parent[j, idx] = 1
        candidate[:, :] = (csr_matrix(parent) @ prediction.T).T
    else:
        for j, graph in enumerate(facts):
            evidence = np.zeros(n, dtype=np.float32)
            for atom, positions in graph.items():
                base = vocab.get((*atom, ""))
                if base is None:
                    continue
                linked = [vocab[(*atom, site)] for site in positions if (*atom, site) in vocab]
                likelihood = prediction[:, base]
                if linked:
                    likelihood = 0.58 * likelihood + 0.42 * prediction[:, linked].max(axis=1)
                evidence += likelihood
            candidate[:, j] = evidence
    denominator = size[:, None] + np.array([len(g) for g in facts], dtype=np.float32)
    return 2 * candidate / np.maximum(denominator, 1)


def run_partition(weight, tr, qr, train, query, ga, gb, ra, rb, embeddings, settings):
    train_facts, query_facts = [[phrase_facts(g) for g in bank] for bank in (ga, gb)]
    words = sorted({s for f in train_facts for atom, sites in f.items() for s in (atom[0], *sites)})
    a, b, pca = reduce_embeddings(ra, rb, train["views"], query["views"], embeddings, words)
    baseline = score(weight, query["views"], query["text"])
    target = graph_rewards(gb)
    allowed = eligible(qr, qr)
    top = shortlist(baseline, allowed, 1)[:, 0]
    first = stats(top, qr, query["labels"], target, query["teacher"])
    size = Ridge(alpha=0.15).fit(train["views"].reshape(len(ga), -1), [len(f) for f in train_facts])
    lengths = size.predict(query["views"].reshape(len(gb), -1)).clip(1, max(map(len, train_facts)))
    classifier = fit_probe(train["views"], train["labels"], method="logistic", regularization=1.0)
    counts = [float((train["labels"] == s).sum() / len(ga)) for s in (1, 2)]
    clinical = expected_clinical(classifier.predict_proba(query["views"]), query["labels"], counts)
    result = [(-1, *first[:2])]
    models = {}
    for name in dict.fromkeys(spec[0] for _, spec in settings):
        scoped = name == "localized_phrases"
        evidence, head = fit_evidence(a, b, train_facts, embeddings, pca, scoped)
        graph = {step: graph_utility(matrix, head["keys"], query_facts, lengths, scoped)
                 for step, matrix in evidence.items()}
        models[name] = head
        for i, (family, step, (base_coef, clinical_coef)) in settings:
            if family == name:
                utility = base_coef * baseline + graph[step] + clinical_coef * clinical
                top = shortlist(utility, allowed, 1)[:, 0]
                result.append((i, *stats(top, qr, query["labels"], target, query["teacher"])[:2]))
    return result, dict(models=models, pca=pca, size=size, clinical=classifier, reference_counts=counts)


def run():
    torch.set_num_threads(2)
    out = RUN.parent / "localized_phrases_20261201"
    out.mkdir(exist_ok=True)
    options = list(enumerate(SETTINGS))
    seal(out / "protocol.json", dict(
        manifest=file_hash(CFG.manifest_path), source=file_hash(Path(__file__)), phrase_source=file_hash(ATOM_PATH),
        region_marks={s: file_hash(REGIONS / f"{s}.json") for s in ("train", "val")},
        settings=[[s, i, list(w)] for s, i, w in SETTINGS], clinical_goal=0.50, radgraph_goal=0.35,
        architecture="Multiple-instance learning of typed phrase evidence from paired BiomedCLIP patch representations. "
                     "A named RadGraph located_at target must support the observation in the same region.",
        selection="Maximize weaker normalized clinical/RadGraph improvement in TRAIN folds, penalizing worsening "
                  "positive retention or very concentrated rankings. Select one per family before VAL."))
    embeddings = load_atoms()
    rows, bank = core("train")
    graphs = graph_bank(rows, "train")
    regional = local_cache(rows, "train")
    folds = []
    for fold, (a, b) in enumerate(train_folds(rows), 1):
        path = out / f"fold{fold}.csv"
        if path.exists():
            folds.append(pd.read_csv(path))
            continue
        tr, qr = [rows.iloc[ix].reset_index(drop=True) for ix in (a, b)]
        train, query = ({k: v[ix] for k, v in bank.items()} for ix in (a, b))
        ga, gb = ([graphs[i] for i in ix] for ix in (a, b))
        with threadpool_limits(limits=2):
            data, fit = run_partition(base_weight(fold, device="cpu"), tr, qr, train, query, ga, gb,
                                      regional[a], regional[b], embeddings, options)
        result = pd.DataFrame([dict(id=i, fold=fold, **m) for i, m, _ in data])
        save_table(result, path)
        folds.append(result)
        print(f"Localized phrases TRAIN fold {fold}: {len(options)} settings, losses "
              f"{ {k:v['trace'] for k,v in fit['models'].items()} }", flush=True)
    means = pd.concat(folds).groupby("id").mean(numeric_only=True)
    start = means.loc[-1]
    means["objective"] = (np.minimum((means.clinical - start.clinical) / 0.045,
                                     (means.radgraph_er - start.radgraph_er) / 0.04)
                          - 1.6 * np.maximum(means.concentration - 0.35, 0)
                          - 8.0 * np.maximum(start.pos_keep - means.pos_keep, 0))
    ranking = means.drop(index=-1).sort_values("objective", ascending=False)
    selected = {name: next(int(i) for i in ranking.index if SETTINGS[i][0] == name) for name in FAMILIES}
    seal(out / "selection.json", dict(winners=selected, protocol_sha256=file_hash(out / "protocol.json")))
    save_table(means.reset_index(), out / "inner_means.csv")
    val_rows, val = core("val")
    val_graphs = graph_bank(val_rows, "val")
    a = exclude_overlaps(rows, val_rows)
    fit_rows = rows.iloc[a].reset_index(drop=True)
    train = {k: v[a] for k, v in bank.items()}
    ga = [graphs[i] for i in a]
    with threadpool_limits(limits=2):
        results, package = run_partition(base_weight(device="cpu"), fit_rows, val_rows, train, val, ga, val_graphs,
                                         regional[a], local_cache(val_rows, "val"), embeddings,
                                         [options[i] for i in selected.values()])
    joblib.dump(dict(**package, train_uids=fit_rows.uid.to_list(),
                     settings={name: SETTINGS[i] for name, i in selected.items()}), out / "phrase_heads.joblib")
    vals = []
    for i, m, pairs in results:
        name = "Final_D" if i == -1 else SETTINGS[i][0]
        vals.append(dict(method=name, id=i, **m))
        save_table(pairs, out / f"{name}_val_pairs.csv")
    table = pd.DataFrame(vals)
    save_table(table, out / "val.csv")
    print(table.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
