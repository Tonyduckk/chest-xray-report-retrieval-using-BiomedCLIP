"""Synthetic regression checks for the objective used by both notebooks."""

from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from retrieval.evaluate import score_features
from retrieval.report_evaluation import evaluate_reports
from retrieval.training import FitSettings, build_training_targets, fit_projection, save_projection, soft_target_loss


def tiny_features(groups, report_groups, seed):
    rng = torch.Generator().manual_seed(seed)
    rows = pd.DataFrame({
        "uid": [str(i) for i in range(len(groups))],
        "group_id": groups,
        "report_group": report_groups,
        "report": [f"Synthetic text {name}" for name in report_groups],
    })
    images = F.normalize(torch.randn(len(rows), 6, generator=rng), dim=1).numpy()
    texts = F.normalize(torch.randn(len(rows), 6, generator=rng), dim=1).numpy()
    return SimpleNamespace(rows=rows, images=images, texts=texts, signature=f"synthetic-{seed}")


class NotebookObjectiveTests(unittest.TestCase):
    def setUp(self):
        patcher = patch("retrieval.training.device", return_value=torch.device("cpu"))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.train = tiny_features(["a", "a", "b", "c", "d"], ["x", "y", "z", "w", "x"], seed=44)
        self.labels = np.zeros((5, 14), dtype=int)
        self.labels[:, 0] = [1, 1, 2, 1, 1]
        teacher = np.ones((5, 8), dtype=np.float32)
        self.targets = build_training_targets(self.train, teacher, self.labels, 0.06)

    def test_distributions_exclude_groups_and_duplicate_text_and_penalize_reversal(self):
        allowed = self.targets.eligible
        self.assertEqual(allowed.size(), (5, 4))
        self.assertEqual(allowed[0].tolist(), [False, False, True, True])
        for distribution in (self.targets.semantic, self.targets.clinical):
            torch.testing.assert_close(distribution.sum(1), torch.ones(5))
            self.assertFalse(distribution.requires_grad)
            self.assertTrue((distribution[~allowed] == 0).all())
        self.assertEqual(self.targets.semantic[0, 2], self.targets.semantic[0, 3])
        self.assertLess(self.targets.clinical[0, 2], self.targets.clinical[0, 3])

    def test_soft_target_loss_matches_masked_cross_entropy_and_gradient(self):
        projected = torch.from_numpy(self.train.images).requires_grad_(True)
        targets = torch.lerp(self.targets.semantic, self.targets.clinical, 0.8)
        loss = soft_target_loss(projected, self.targets.reports, self.targets.eligible, targets, 0.07)
        values = []
        for index in range(len(projected)):
            mask = self.targets.eligible[index]
            logits = projected[index] @ self.targets.reports[mask].T / 0.07
            values.append(-(targets[index, mask] * logits.log_softmax(dim=0)).sum())
        reference = torch.stack(values).mean()
        torch.testing.assert_close(loss, reference)
        torch.testing.assert_close(torch.autograd.grad(loss, projected, retain_graph=True)[0],
                                   torch.autograd.grad(reference, projected)[0])

    def test_fit_restores_best_validation_projection_and_saves_aligned_weights(self):
        val = tiny_features(["e", "f", "g", "h", "i"], ["a", "b", "c", "d", "e"], seed=14)
        settings = FitSettings(lr=0.01, weight_decay=0.001, clinical_weight=0.9,
                               batch_size=2, max_steps=5, eval_every=2, patience=5)
        result = fit_projection(self.train, val, self.targets, self.labels, settings)
        summary, _ = evaluate_reports(score_features(val, result.projection), val.rows, self.labels)
        self.assertEqual(result.curve.step.tolist(), [0, 2, 4, 5])
        self.assertEqual(result.val_clinical, result.curve.clinical_score.max())
        self.assertEqual(result.val_clinical, summary["clinical_score"])
        self.assertEqual(result.best_step, result.curve.loc[result.curve.clinical_score.idxmax(), "step"])
        self.assertFalse(any(p.requires_grad for p in result.projection.parameters()))

        scratch = Path(__file__).resolve().parents[2] / "tmp" / f"projection_test_{uuid4().hex}"
        scratch.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, scratch)
        path = scratch / "D.pt"
        save_projection(path, self.train, result)
        record = torch.load(path, weights_only=True)
        self.assertEqual(record["feature_signature"], self.train.signature)
        self.assertEqual(record["settings"]["lr"], settings.lr)
        self.assertEqual(record["best_step"], result.best_step)
        torch.testing.assert_close(record["state_dict"]["projection.weight"],
                                   result.projection.projection.weight.cpu())

    def test_content_ranking_excludes_duplicate_and_same_group(self):
        scores = np.eye(len(self.train.rows))
        scores[0, 4] = 0.9  # Same text, another study.
        scores[0, 1] = 0.8  # Same study group, another text.
        scores[0, 3] = 0.7  # Highest eligible candidate.
        summary, pairs = evaluate_reports(scores, self.train.rows, self.labels)
        self.assertEqual(summary["R@1"], 1.0)
        self.assertEqual(pairs.loc[0, "top1_uid"], "3")


if __name__ == "__main__":
    unittest.main()
