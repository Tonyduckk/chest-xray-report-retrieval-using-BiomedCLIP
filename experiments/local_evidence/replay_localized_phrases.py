"""Replay the selected unscoped phrase model from its frozen TRAIN artifacts."""
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from data import CFG, RUN, base_weight, core, eligible, file_hash, graph_bank, graph_rewards, read, score, shortlist, stats
from localized_phrases import LocalPhraseEvidence, graph_utility, local_cache, phrase_facts
from retrieval.final_model import final_model_info
from utility_calibration import expected_clinical


OUT = RUN.parent / "localized_phrases_20261201"
FAMILY = "unscoped_phrases"


@dataclass
class UnscopedPhraseRanker:
    pca: object
    size: object
    clinical: object
    reference_counts: tuple
    maximum_graph_size: int
    head: LocalPhraseEvidence
    keys: list
    word: tuple
    correction: torch.Tensor
    final_weight: torch.Tensor
    coefficients: tuple
    provenance: dict

    @torch.inference_mode()
    def score_candidates(self, images, regions, candidate_text, candidate_labels, candidate_graphs):
        """Return one rank score per query image and candidate report."""
        if images.ndim != 3 or images.shape[1:] != (2, 512):
            raise ValueError("Expected frontal and lateral CLS vectors in [queries, 2, 512]")
        if regions.shape != (len(images), 2, 16, 512):
            raise ValueError("Expected 16 patch regions per view in aligned frontal and lateral order")
        if (candidate_text.shape != (len(candidate_graphs), 512)
                or candidate_labels.shape != (len(candidate_graphs), 13)):
            raise ValueError("Missing or misaligned candidate reports, graphs, labels or vectors")
        with threadpool_limits(limits=2):
            # Original CLS means go to the phrase head, Final D's W is only used for its score component.
            reduced = self.pca.transform(regions.reshape(-1, 512).astype(np.float32))
            local = torch.from_numpy(reduced.reshape(len(images), 32, 96))
            whole = torch.from_numpy(self.pca.transform(images.mean(axis=1)))
            probability = torch.cat([
                torch.sigmoid(self.head(a, b, *self.word) - self.correction)
                for a, b in zip(local.split(48), whole.split(48), strict=True)
            ]).numpy()
            sizes = self.size.predict(images.reshape(len(images), -1)).clip(1, self.maximum_graph_size)
            graph = graph_utility(probability, self.keys, [phrase_facts(g) for g in candidate_graphs], sizes, False)
            clinical = expected_clinical(self.clinical.predict_proba(images), candidate_labels, self.reference_counts)
            base = score(self.final_weight, images, candidate_text)
        base_coef, clinical_coef = self.coefficients
        return base_coef * base + graph + clinical_coef * clinical

    def retrieve(self, images, regions, query_rows, candidate_rows, candidate_text, candidate_labels,
                 candidate_graphs):
        """Return eligible Top-1 positions using caller-supplied gallery rows and features."""
        if len(query_rows) != len(images) or len(candidate_rows) != len(candidate_graphs):
            raise ValueError("Image and report rows must align with their inputs")
        mask = eligible(query_rows, candidate_rows)
        if not mask.any(axis=1).all():
            raise ValueError("One or more query images have no distinct eligible report")
        value = self.score_candidates(images, regions, candidate_text, candidate_labels, candidate_graphs)
        return shortlist(value, mask, 1)[:, 0]


def load_unscoped(out=OUT):
    """Load selected weights and recover the TRAIN-only normalization constants."""
    protocol_path, selection_path, package_path = [out / p for p in
                                                  ("protocol.json", "selection.json", "phrase_heads.joblib")]
    protocol, selection = read(protocol_path), read(selection_path)
    if (selection["protocol_sha256"] != file_hash(protocol_path)
            or protocol["manifest"] != file_hash(CFG.manifest_path)
            or protocol["source"] != file_hash(Path(__file__).with_name("localized_phrases.py"))):
        raise ValueError("Phrase model inputs disagree with the sealed experiment")
    package = joblib.load(package_path)
    i = selection["winners"][FAMILY]
    family, step, coefficients = package["settings"][FAMILY]
    if [family, step, list(coefficients)] != protocol["settings"][i] or family != FAMILY:
        raise ValueError("Phrase head is not the selected TRAIN-fold checkpoint")
    model = package["models"][FAMILY]
    head = LocalPhraseEvidence(len(model["tags"]))
    head.load_state_dict(model["states"][step], strict=True)
    head.eval()
    if any(key[3] for key in model["keys"]) or model["word"][3].any():
        raise ValueError("Unscoped checkpoint includes anatomical position keys")
    train_rows, _ = core("train")
    train_uids = package["train_uids"]
    indices = pd.Index(train_rows.uid).get_indexer(train_uids)
    if np.any(indices < 0) or len(train_uids) != len(set(train_uids)) or np.any(np.diff(indices) <= 0):
        raise ValueError("Archived fit studies no longer match the TRAIN source")
    graphs = graph_bank(train_rows, "train")
    max_size = max(len(phrase_facts(graphs[i])) for i in indices)
    # Recover integer presence counts from the originally saved smoothed logits.
    n = len(indices)
    counts = torch.round(model["word"][-1].double().sigmoid() * (n + 1) - 0.5).numpy().astype(np.float32)
    prior = (counts + 0.5) / (n + 1)
    correction = torch.from_numpy((0.08 / prior).clip(1, 4.5)).log()
    fingerprint = dict(
        protocol_sha256=file_hash(protocol_path), selection_sha256=file_hash(selection_path),
        package_sha256=file_hash(package_path), inference_source_sha256=file_hash(Path(__file__)),
        final_d_checkpoint_sha256=final_model_info()["checkpoint_sha256"],
        winner=i, recipe=family, step=step, train_uids=train_uids,
    )
    return UnscopedPhraseRanker(
        package["pca"], package["size"], package["clinical"], tuple(package["reference_counts"]),
        max_size, head, model["keys"], model["word"], correction, base_weight(device="cpu"),
        tuple(coefficients), fingerprint,
    )


def replay_val():
    torch.set_num_threads(2)
    ranker = load_unscoped()
    rows, val = core("val")
    graphs = graph_bank(rows, "val")
    top = ranker.retrieve(val["views"], local_cache(rows, "val"), rows, rows,
                          val["text"], val["labels"], graphs)
    values, pairs, _, _ = stats(top, rows, val["labels"], graph_rewards(graphs), val["teacher"])
    published = pd.read_csv(OUT / "val.csv").set_index("method").loc[FAMILY]
    known = pd.read_csv(OUT / f"{FAMILY}_val_pairs.csv", dtype={"query_uid": str, "top1_uid": str})
    if (not known[["query_uid", "top1_uid"]].equals(pairs[["query_uid", "top1_uid"]])
            or any(not np.isclose(value, published[key], atol=1e-8, rtol=0) for key, value in values.items())):
        raise ValueError("VAL replay differs from the published ranks or metrics")
    print(dict(queries=len(top), exact_top1_replay=True, **values), flush=True)


if __name__ == "__main__":
    replay_val()
