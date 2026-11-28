"""Synthetic checks for the visible notebook objective and checkpoint loop.

No project features, reports, encoder, checkpoint or held-out TEST are used.
"""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid
import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from retrieval.evaluate import rank_scores
from retrieval.report_evaluation import score_ranked_labels
from retrieval.utils import file_hash, save_json, seed_everything


PROJECT = Path(__file__).resolve().parents[1]
CELLS = json.loads((PROJECT / 'Chest_Xray_Retrieval.ipynb').read_text(encoding='utf-8'))['cells']


def notebook_definitions():
    namespace = dict(np=np, pd=pd, torch=torch, F=F, nn=nn, json=json,
                     hashlib=__import__('hashlib'), time=__import__('time'), shutil=shutil,
                     rank_scores=rank_scores, score_ranked_labels=score_ranked_labels,
                     file_hash=file_hash, save_json=save_json, seed_everything=seed_everything)
    for cell in CELLS:
        if cell.get('id') not in {'model-definition', 'loss-definition', 'validation-definition', 'training-setup', 'training-loop'}:
            continue
        tree = ast.parse(''.join(cell['source']))
        definitions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
        exec(compile(ast.Module(body=definitions, type_ignores=[]), '<notebook-definitions>', 'exec'), namespace)
    return namespace


class NotebookObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.ns = notebook_definitions()
        self.loss = self.ns['notebook_loss']
        torch.manual_seed(5)

    def test_uid_matches_cross_entropy_value_and_gradient(self):
        image = torch.randn(4, 6, requires_grad=True)
        text = torch.randn(4, 6)
        actual = self.loss(image, text, None, np.arange(4), 'uid', .7, .1, 0.)[0]
        expected = F.cross_entropy(image @ text.T / .7, torch.arange(4))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, image, retain_graph=True)[0],
                                   torch.autograd.grad(expected, image)[0])

    def test_unique_reports_equal_uid_control_with_semantic_loss(self):
        image, text, teacher = torch.randn(4, 6), torch.randn(4, 6), torch.randn(4, 8)
        uid = self.loss(image, text, teacher, np.arange(4), 'uid', .7, .1, .3)
        aware = self.loss(image, text, teacher, np.arange(4), 'report_aware', .7, .1, .3)
        for actual, expected in zip(aware, uid):
            torch.testing.assert_close(actual, expected)

    def test_all_identical_reports_have_zero_multi_positive_pair_loss(self):
        image, text = torch.randn(4, 6, requires_grad=True), torch.randn(4, 6)
        loss = self.loss(image, text, None, ['same'] * 4, 'report_aware', .7, .1, 0.)[0]
        torch.testing.assert_close(loss, torch.zeros_like(loss))
        loss.backward()
        torch.testing.assert_close(image.grad, torch.zeros_like(image))

    def test_batch_permutation_preserves_loss(self):
        image, text, teacher = torch.randn(4, 6), torch.randn(4, 6), torch.randn(4, 8)
        groups, order = np.array(['a', 'a', 'b', 'c']), np.array([2, 0, 3, 1])
        first = self.loss(image, text, teacher, groups, 'report_aware', .7, .1, .3)[0]
        second = self.loss(image[order], text[order], teacher[order], groups[order],
                           'report_aware', .7, .1, .3)[0]
        torch.testing.assert_close(first, second)

    def test_teacher_is_detached_but_projection_receives_gradient(self):
        adapter = self.ns['NotebookAdapter'](6)
        image = torch.randn(4, 6)
        text = F.normalize(torch.randn(4, 6), dim=-1)
        teacher = torch.randn(4, 8, requires_grad=True)
        loss = self.loss(adapter(image), text, teacher, ['a', 'a', 'b', 'c'],
                         'report_aware', .7, .1, .3)[0]
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(torch.isfinite(adapter.projection.weight.grad).all())
        self.assertGreater(float(adapter.projection.weight.grad.norm()), 0.)

    def test_synthetic_training_loop_restores_best_and_detects_changed_artifact(self):
        # Keep these tiny, explicitly synthetic artifacts outside outputs/ and models/.
        fixture_root = PROJECT.parent / 'tmp' / ('notebook_synthetic_' + uuid.uuid4().hex)
        fixture_root.mkdir(parents=True)
        for name in ['manifest.csv', 'train.npz', 'val.npz']:
            (fixture_root / name).write_bytes(b'synthetic fixture identity only')
        n, nv = 17, 12  # n=17 checks merging a singleton tail batch; nv supports P@10.
        train = pd.DataFrame({'uid': [str(i) for i in range(n)],
                              'group_id': [str(i) for i in range(n)],
                              'report_group': [str(i // 2) for i in range(n)]})
        val = pd.DataFrame({'uid': [str(i) for i in range(nv)],
                            'report_group': [str(i) for i in range(nv)]})
        def unit(rows, dim):
            return F.normalize(torch.randn(rows, dim), dim=-1).numpy()
        bank = {split: {'rows': rows, 'frontal': unit(len(rows), 512),
                         'dual': unit(len(rows), 512), 'texts': unit(len(rows), 512)}
                for split, rows in [('train', train), ('val', val)]}
        labels = np.zeros((nv, 14), dtype=int)
        labels[:6, 0] = 1
        labels[6:, 0] = 2
        ns = self.ns
        ns.update(cfg=SimpleNamespace(manifest_path=fixture_root / 'manifest.csv',
                                      feature_dir=fixture_root, semantic_dir=fixture_root,
                                      gallery_seed=2026),
                  train_rows=train, val_rows=val, val_labels=labels,
                  feature_bank=bank, teacher_bank={'train': unit(n, 8), 'val': unit(nv, 8)},
                  TARGET_DEVICE=torch.device('cpu'), EXPERIMENT_ROOT=fixture_root / 'runs',
                  learning_source_sha256='synthetic-unit-test', SELECTION_METRIC='teacher_cosine_top1',
                  HP_BEST={m: {'hyperparameters': {'lr': 1e-4, 'weight_decay': 1e-4, 'semantic_weight': .3}}
                           for m in ['B', 'D']},
                  MODEL_CONFIGS={'B': {'view': 'frontal', 'semantic_weight': .3},
                                 'D': {'view': 'dual', 'semantic_weight': .3}},
                  COMMON={'subset_seed': 42, 'lr': 1e-4, 'weight_decay': 1e-4,
                          'batch_size': 4, 'max_steps': 5, 'eval_every': 2, 'patience': 9,
                          'temperature': .07, 'semantic_temperature': .1})
        for method in ['B', 'D']:
            with self.subTest(method=method):
                trial_hp = {'lr': .002, 'weight_decay': .004, 'semantic_weight': .6}
                original_optimizer, original_loss = torch.optim.AdamW, ns['notebook_loss']
                optimizer_calls, loss_weights = [], []
                def optimizer_spy(*args, **kwargs):
                    optimizer_calls.append(kwargs)
                    return original_optimizer(*args, **kwargs)
                def loss_spy(*args, **kwargs):
                    loss_weights.append(args[-1])
                    return original_loss(*args, **kwargs)
                with patch('torch.optim.AdamW', side_effect=optimizer_spy), patch.dict(ns, notebook_loss=loss_spy):
                    record = ns['fit_adapter'](method, 'report_aware', 42, hp=trial_hp)
                self.assertEqual(optimizer_calls[0]['lr'], trial_hp['lr'])
                self.assertEqual(optimizer_calls[0]['weight_decay'], trial_hp['weight_decay'])
                self.assertEqual(loss_weights, [trial_hp['semantic_weight']] * 5)
                self.assertEqual(record['updates'], 5)
                directory = ns['run_location'](method, 'report_aware', 42, hp=trial_hp)
                uids = pd.read_csv(directory / 'training_uids.csv', dtype=str).uid
                self.assertEqual(set(uids), set(train.uid))
                checkpoint = torch.load(directory / 'best.pt', weights_only=True)
                adapter = ns['NotebookAdapter']()
                adapter.load_state_dict(checkpoint['state_dict'])
                with torch.inference_mode():
                    scores = adapter(torch.from_numpy(bank['val'][ns['MODEL_CONFIGS'][method]['view']])).numpy() @ bank['val']['texts'].T
                metrics, _ = ns['validation_metrics'](scores, val, labels, ns['teacher_bank']['val'])
                self.assertAlmostEqual(metrics['teacher_cosine_top1'], record['best_selection_score'])
                # Undefined metrics legitimately contain NaN; compare their serialization.
                self.assertEqual(json.dumps(ns['read_completed_run'](method, 'report_aware', 42, hp=trial_hp), sort_keys=True),
                                 json.dumps(record, sort_keys=True))
                (directory / 'history.csv').write_text('changed synthetic history', encoding='utf-8')
                with self.assertRaises(AssertionError):
                    ns['read_completed_run'](method, 'report_aware', 42, hp=trial_hp)

    def test_hyperparameters_change_optimizer_loss_and_run_identity(self):
        ns = self.ns
        ns.update(COMMON={'lr': 1e-4, 'weight_decay': 1e-4, 'semantic_weight': .3},
                  HP_BEST={'B': {'hyperparameters': {'lr': .002, 'weight_decay': .004, 'semantic_weight': .6}}},
                  EXPERIMENT_ROOT=Path('synthetic_runs'))
        selected = ns['active_optimization']('B')
        self.assertEqual(selected['lr'], .002)
        self.assertEqual(selected['weight_decay'], .004)
        self.assertEqual(selected['semantic_weight'], .6)
        direct = ns['active_optimization']('B', {'lr': .005, 'weight_decay': 0., 'semantic_weight': .1})
        self.assertEqual(direct['semantic_weight'], .1)
        first = ns['run_location']('B', 'report_aware', 42)
        second = ns['run_location']('B', 'report_aware', 42, {'lr': .005, 'weight_decay': 0., 'semantic_weight': .1})
        self.assertNotEqual(first, second)
        self.assertEqual(ns['COMMON']['lr'], 1e-4, 'A trial must not mutate shared defaults')

    def test_explicit_hp_loop_saves_all_trials_and_best_so_far(self):
        ns = self.ns
        fixture = PROJECT.parent / 'tmp' / ('notebook_hp_loop_' + uuid.uuid4().hex)
        fixture.mkdir(parents=True)
        known_scores = [.2, .8, .3, .6, .5, .4, .7, .1]
        records, saved_best = {}, []
        ns.update(PROJECT=fixture, EXPERIMENT_ROOT=fixture / 'runs',
                  COMMON={}, HP_BEST={}, HP_SEARCH_COMPLETE={},
                  learning_rates=np.array([1e-4, 2e-4]),
                  regularization_strengths=np.array([1e-5, 2e-5]),
                  semantic_weights=np.array([.1, .4]), N_HP_TRIALS=8,
                  HP_SEARCH_PLAN={'synthetic': True}, RUN_TRAINING_B=True,
                  SEARCH_POSITIVE_MODE='report_aware', SEARCH_TRAIN_SEED=1,
                  SELECTION_METRIC='clinical_agreement', display=lambda value: None)
        def fake_fit(method, mode, seed, hp, stage, trial_id):
            directory = ns['run_location'](method, mode, seed, hp, stage, trial_id)
            directory.mkdir(parents=True)
            (directory / 'best.pt').write_bytes(f'synthetic checkpoint {trial_id}'.encode())
            metrics = {'clinical_agreement': known_scores[trial_id], 'finding_P@5': .25,
                       'reference_positive_preservation': .3, 'positive_to_negative': .1,
                       'negative_to_positive': .05}
            record = {'best_validation_metrics': metrics, 'best_selection_score': known_scores[trial_id],
                      'best_step': trial_id}
            records[trial_id] = record
            return record
        original_save = ns['save_search_progress']
        def tracked_save(method, rows, best):
            original_save(method, rows, best)
            saved_best.append(json.loads((fixture / 'runs/hp_search/B/best.json').read_text())['validation_score'])
        ns.update(fit_adapter=fake_fit, load_search_winner=lambda method: 'synthetic best model',
                  save_search_progress=tracked_save)
        cell = next(c for c in CELLS if c.get('id') == 'b-training')
        exec(compile(''.join(cell['source']), '<synthetic-hp-loop>', 'exec'), ns)
        self.assertEqual(len(ns['results_B']), 8)
        self.assertEqual(ns['best_ijk_B'], (0, 0, 1))
        self.assertAlmostEqual(ns['best_val_B'], .8)
        np.testing.assert_allclose(saved_best, np.maximum.accumulate(known_scores))
        table = pd.read_csv(fixture / 'runs/hp_search/B/results.csv')
        self.assertEqual(len(table), 8)
        self.assertTrue(table.status.eq('complete').all())
        best = json.loads((fixture / 'runs/hp_search/B/best.json').read_text())
        self.assertTrue(best['search_complete'])
        self.assertEqual(best['ijk'], [0, 0, 1])
        self.assertEqual((fixture / 'runs/hp_search/B/best_model.pt').read_bytes(), b'synthetic checkpoint 1')
        # Read-only reopening reconstructs the same winner and must not call training.
        ns['RUN_TRAINING_B'] = False
        ns['read_completed_run'] = lambda method, mode, seed, hp, stage, trial_id: records[trial_id]
        ns['fit_adapter'] = lambda *args, **kwargs: self.fail('Read-only search attempted training')
        exec(compile(''.join(cell['source']), '<reopen-synthetic-hp-loop>', 'exec'), ns)
        self.assertAlmostEqual(ns['best_val_B'], .8)

    def test_clinical_selection_balances_polarities_and_does_not_reward_unknown(self):
        ns = self.ns
        ns['cfg'] = SimpleNamespace(gallery_seed=2026)
        labels = np.zeros((12, 14), dtype=int)
        labels[0, 0], labels[1, 0] = 1, 2
        rows = pd.DataFrame({'report_group': [str(i) for i in range(12)]})
        identity, _ = ns['validation_metrics'](np.eye(12), rows, labels)
        self.assertEqual(identity['clinical_agreement'], 1.)
        always_positive = np.zeros((12, 12))
        always_positive[:, 0] = 1.
        positive, _ = ns['validation_metrics'](always_positive, rows, labels)
        self.assertEqual(positive['clinical_agreement'], .5)
        always_unknown = np.zeros((12, 12))
        always_unknown[:, 2] = 1.
        unknown, _ = ns['validation_metrics'](always_unknown, rows, labels)
        self.assertEqual(unknown['reference_negative_preservation'], 0.)
        self.assertEqual(unknown['clinical_agreement'], 0.)

    def test_random_grid_is_reproducible_in_range_and_namespaces_changed_seed(self):
        ns = self.ns
        ns.update(cfg=SimpleNamespace(output_dir=Path('synthetic_output')),
                  COMMON={'lr': 1e-4, 'weight_decay': 1e-4, 'semantic_weight': .3},
                  SELECTION_METRIC='clinical_agreement', REPEAT_SEEDS=[42, 43, 44],
                  POSITIVE_MODES=['uid', 'report_aware'], EXPERIMENT_ID='synthetic_grid')
        cell = next(c for c in CELLS if c.get('id') == 'hp-controls')
        source = ''.join(cell['source'])
        exec(compile(source, '<synthetic-hp-grid>', 'exec'), ns)
        first = {key: ns[key].copy() for key in ['learning_rates', 'regularization_strengths', 'semantic_weights']}
        first_id = ns['HP_PLAN_ID']
        self.assertEqual(ns['N_HP_TRIALS'], 8)
        for key, bounds in [('learning_rates', 'LR_RANGE'), ('regularization_strengths', 'WEIGHT_DECAY_RANGE'),
                            ('semantic_weights', 'SEMANTIC_WEIGHT_RANGE')]:
            self.assertTrue(((ns[key] >= ns[bounds][0]) & (ns[key] <= ns[bounds][1])).all())
        exec(compile(source, '<same-synthetic-hp-grid>', 'exec'), ns)
        self.assertEqual(ns['HP_PLAN_ID'], first_id)
        for key, values in first.items():
            np.testing.assert_array_equal(ns[key], values)
        source = source.replace('HP_RANDOM_SEED = 1', 'HP_RANDOM_SEED = 2')
        exec(compile(source, '<changed-synthetic-hp-grid>', 'exec'), ns)
        self.assertNotEqual(ns['HP_PLAN_ID'], first_id)


if __name__ == '__main__':
    unittest.main()
