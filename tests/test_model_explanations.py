"""Exercise dataset routing, real ShapBPT/Kernel SHAP, reports, and resume."""
import contextlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/scripts/explanations'))
import experiment_common as common
import results_layout
from model_adapters import detection_scores, read_class_names


class SmallAdapter:
    class_names = ['object', 'other']
    def predict_batch(self, images):
        values = np.asarray([image[:, :, 0].mean() / 255 for image in images])
        return np.column_stack([values, 1-values])
    def detections(self, image):
        return []


class ModelExplanationTest(unittest.TestCase):
    def fixture(self, root, dataset):
        images = root / 'images'
        images.mkdir()
        image_id = {'MS_COCO': '000000000139', 'ImageNet': 'ILSVRC2012_val_00000001',
                    'CAMO': 'camourflage_00001'}[dataset]
        image = np.zeros((16, 20, 3), dtype=np.uint8)
        image[:, :, 0] = np.arange(20)[None, :] * 12
        image[:, :, 1] = 80
        image[:, :, 2] = 120
        extension = '.JPEG' if dataset == 'ImageNet' else '.jpg'
        Image.fromarray(image).save(images / f'{image_id}{extension}')
        partition_dir = root / 'partitions' / f'{dataset}_sam2_tiny_62_refined_50'
        partition_dir.mkdir(parents=True)
        labels = np.zeros((16, 20), dtype=np.uint16)
        labels[:8, 10:] = 1
        labels[8:, :10] = 2
        labels[8:, 10:] = 3
        np.save(partition_dir / f'{image_id}_compact.npy', labels)
        (partition_dir / f'{image_id}_results.json').write_text(json.dumps({
            'saved_partitions': {'compact': str(partition_dir / f'{image_id}_compact.npy')}}))
        data = {'name': dataset, 'image_dir': str(images), 'mask_dir_final': partition_dir.name}
        if dataset == 'MS_COCO':
            annotation_file = root / 'annotations.json'
            annotation_file.write_text(json.dumps({'images': [{'id': 139, 'file_name': f'{image_id}{extension}',
                                                               'height': 16, 'width': 20}],
                                                    'annotations': [], 'categories': []}))
            data['annotation_file'] = str(annotation_file)
        else:
            data['input_format'] = 'directory'
        path = root / 'config.yaml'
        path.write_text(yaml.safe_dump({'data': data, 'device': 'cpu',
                                      'output': {'partitions': str(root / 'partitions'),
                                                 'explanations': str(root / 'explanations'),
                                                 'evaluations': str(root / 'evaluations')}}))
        return path, image_id

    def test_entrypoint_defaults(self):
        for kind, config in common.DEFAULT_CONFIGS.items():
            with patch.object(sys, 'argv', [kind + '.py']):
                self.assertEqual(importlib.import_module(kind).parse_args().config, config)
                defaults = importlib.import_module(kind).parse_args()
                self.assertFalse(defaults.save_heatmaps)  # Separate heatmap and GT PNGs are opt-in.
                self.assertFalse(defaults.save_gt_png)
            with patch.object(sys, 'argv', [kind + '.py', '--heatmaps', '--gt-png']):
                options = importlib.import_module(kind).parse_args()
                self.assertTrue(options.save_heatmaps and options.save_gt_png)
            with patch.object(sys, 'argv', [kind + '.py', '--no-heatmaps']):
                self.assertFalse(importlib.import_module(kind).parse_args().save_heatmaps)

    def test_no_heatmaps_keeps_grid_numeric_outputs_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, image_id = self.fixture(root, 'CAMO')
            args = common.create_parser('COD_ViT').parse_args([
                '--config', str(config), '--max-evals', '8', '--kernel-shap-samples', '10',
                '--target-class', '0', '--no-auc', '--no-heatmaps', '--torch-threads', '2'])
            result = common.run('COD_ViT', args, adapter=SmallAdapter())
            folder = result['run_dir'] / image_id
            self.assertTrue((folder / f'{image_id}_xai_results.png').is_file())
            self.assertTrue((folder / f'{image_id}_attributions.npz').is_file())
            manifest = json.loads((folder / f'{image_id}_complete.json').read_text())
            for method in common.METHODS:
                name = f'{method}_{image_id}.png'
                self.assertFalse((folder / name).exists())
                self.assertNotIn(name, manifest['artifacts'])
            with patch.object(common, 'load_adapter', side_effect=AssertionError('Model loaded during resume')):
                resumed = common.run('COD_ViT', args)
            self.assertEqual(resumed['completed'], 1)

    def test_first_run_saves_road_columns_and_resume_keeps_them(self):
        import csv
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, image_id = self.fixture(root, 'CAMO')
            argv = ['--config', str(config), '--max-evals', '8', '--kernel-shap-samples', '10',
                    '--target-class', '0', '--no-auc', '--no-plots', '--road-short-side', '0']
            result = common.run('COD_ViT', common.create_parser('COD_ViT').parse_args(argv), adapter=SmallAdapter())
            road_columns = ['road_morf', 'road_lerf', 'road_gap', 'road_morf_rel', 'road_lerf_rel', 'road_gap_rel']
            for folder in [result['run_dir'], result['evaluation_dir']]:
                table = list(csv.DictReader((folder / 'auc_results_all_images_current_run.csv').open()))
                self.assertEqual([row['method'] for row in table], common.METHODS)
                for row in table:
                    self.assertTrue(set(road_columns) <= set(row))
                    self.assertAlmostEqual(float(row['road_gap']), float(row['road_lerf']) - float(row['road_morf']))
            self.assertTrue((result['run_dir'] / image_id / f'{image_id}_road.json').is_file())
            with patch.object(common, 'load_adapter', side_effect=AssertionError('Model loaded during resume')):
                resumed = common.run('COD_ViT', common.create_parser('COD_ViT').parse_args(argv))
            self.assertEqual([row['road_gap'] for row in resumed['rows']], [row['road_gap'] for row in result['rows']])
            road = result['run_dir'] / image_id / f'{image_id}_road.json'
            saved = json.loads(road.read_text())
            saved['methods']['BPT']['morf'] = 99.0  # Stale score from earlier maps.
            road.write_text(json.dumps(saved))
            fresh = common.run('COD_ViT', common.create_parser('COD_ViT').parse_args([*argv, '--no-resume']),
                               adapter=SmallAdapter())
            self.assertNotEqual(next(row for row in fresh['rows'] if row['method'] == 'BPT')['road_morf'], 99.0)

    def test_road_options_do_not_invalidate_finished_explanations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, image_id = self.fixture(root, 'CAMO')
            argv = ['--config', str(config), '--max-evals', '8', '--kernel-shap-samples', '10',
                    '--target-class', '0', '--no-auc', '--no-plots']
            result = common.run('COD_ViT', common.create_parser('COD_ViT').parse_args([*argv, '--no-road']),
                                adapter=SmallAdapter())
            self.assertNotIn('road_gap', result['rows'][0])
            self.assertFalse((result['run_dir'] / image_id / f'{image_id}_road.json').exists())
            # Turning ROAD on later resumes the finished image; evaluate_road.py adds its scores.
            with patch.object(common, 'load_adapter', side_effect=AssertionError('Model loaded during resume')):
                resumed = common.run('COD_ViT', common.create_parser('COD_ViT').parse_args(argv))
            self.assertEqual(resumed['timing']['skipped_images'], 1)

    def test_preflight_routes_datasets_without_loading_models(self):
        for kind, dataset in [('OD_DETR', 'MS_COCO'), ('OC_ResNet', 'ImageNet'),
                              ('OC_ViT', 'ImageNet'), ('COD_ViT', 'CAMO')]:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config, image_id = self.fixture(root, dataset)
                args = common.create_parser(kind).parse_args(['--config', str(config), '--dry-run'])
                with patch.object(common, 'load_runtime') as runtime, contextlib.redirect_stdout(None):
                    result = common.run(kind, args)
                runtime.assert_not_called()
                self.assertEqual(result['records'][0]['image_id'], image_id)
                self.assertEqual(result['methods'], ['BPT', 'SAM_c', 'SAM_c_kernelshap'])
                dataset_folder, model_folder = results_layout.RESULT_FOLDERS[kind]
                self.assertEqual(result['run_dir'].parents[2].name, dataset_folder)
                self.assertEqual(result['run_dir'].parents[1].name, model_folder)
                self.assertFalse((root / 'explanations').exists())

    def test_mask_background_averaging(self):
        image = np.full((4, 5, 3), 255, dtype=np.uint8)
        predict = common.make_masked_predictor(SmallAdapter(), image,
                                              [np.zeros_like(image), np.full_like(image, 127)], 2)
        masks = np.stack([np.ones((4, 5), dtype=bool), np.zeros((4, 5), dtype=bool)])
        scores = predict(masks)
        self.assertAlmostEqual(scores[0, 0], 1)
        self.assertAlmostEqual(scores[1, 0], 127/510)
        self.assertEqual(predict(np.empty((0, 4, 5), dtype=bool)).shape, (0, 2))

    def test_detr_sum_max_with_sparse_coco_labels(self):
        import torch
        result = {'labels': torch.tensor([62, 62, 1]), 'scores': torch.tensor([.3, .8, .5])}
        summed = detection_scores(result, 91, 'sum')
        maximum = detection_scores(result, 91, 'max')
        self.assertAlmostEqual(summed[62], 1.1, places=6)
        self.assertAlmostEqual(maximum[62], .8, places=6)
        self.assertEqual(summed.shape, (91,))
        self.assertEqual(read_class_names({'0': 'background', '1': 'camouflage'}),
                         ['background', 'camouflage'])

    def test_custom_classifier_checkpoint_labels(self):
        import torch
        from unittest.mock import Mock
        from model_adapters import ClassifierAdapter
        args = common.create_parser('COD_ViT').parse_args(['--checkpoint', '/fixture/model.pt', '--weights', 'none'])
        checkpoint = {'state_dict': {'module.heads.head.weight': torch.zeros(2, 768)},
                      'class_names': ['background', 'camouflage']}
        model = Mock()
        with patch('torch.load', return_value=checkpoint), patch('torchvision.models.vit_b_16', return_value=model) as build:
            adapter = ClassifierAdapter(args, torch.device('cpu'), 'vit_b_16')
        self.assertEqual(adapter.class_names, ['background', 'camouflage'])
        build.assert_called_once_with(weights=None, num_classes=2)
        model.load_state_dict.assert_called_once()

    def test_real_explanations_metrics_reports_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, image_id = self.fixture(root, 'ImageNet')
            args = common.create_parser('OC_ResNet').parse_args([
                '--config', str(config), '--bg-type', 'black', '--max-evals', '8',
                '--kernel-shap-samples', '10', '--auc-num-samples', '5',
                '--target-class', '0', '--torch-threads', '2', '--verbose-level', 'low'])
            result = common.run('OC_ResNet', args, adapter=SmallAdapter())
            self.assertEqual(result['completed'], 1)
            self.assertEqual([row['method'] for row in result['rows']], common.METHODS)
            timing = result['timing']
            self.assertEqual(timing['computed_images'], 1)
            self.assertEqual(timing['images'][0]['image_id'], image_id)
            self.assertGreater(timing['images'][0]['evaluation_time_sec'], 0)
            self.assertGreaterEqual(timing['images'][0]['total_time_sec'],
                                    timing['images'][0]['explanation_time_sec'] + timing['images'][0]['evaluation_time_sec'])
            self.assertEqual(json.loads((result['run_dir'] / 'timing_summary.json').read_text()), timing)
            for row in result['rows']:
                self.assertTrue(np.isfinite(row['auc_ins']))
                self.assertTrue(np.isfinite(row['auc_del']))
            folder = result['run_dir'] / image_id
            self.assertTrue((folder / f'{image_id}_xai_results.png').is_file())
            values = np.load(folder / f'{image_id}_attributions.npz')
            self.assertEqual(set(values.files), set(common.METHODS))
            for method in common.METHODS:
                self.assertEqual(values[method].shape, (1, 16, 20))
            timing_file = json.loads((folder / f'{image_id}_timing.json').read_text())
            steps = {step['step']: step for step in timing_file['steps']}
            self.assertIn('method:BPT', steps)
            self.assertIn('method:BPT/model.predict_batch (incl. preprocessing)', steps)
            self.assertIn('method:BPT/compose_masked_images', steps)
            self.assertAlmostEqual(sum(timing_file['by_kind_seconds'].values()), timing_file['total_seconds'], delta=.05)
            self.assertGreater(timing_file['counters']['model_images'], 0)
            self.assertEqual(timing_file['runner'], 'OC_ResNet')
            self.assertTrue((result['evaluation_dir'] / 'method_summary.csv').is_file())
            for name in ['winner.md', 'leaderboard.csv', 'metric_winners.csv', 'method_boxplots.png', 'method_ranks.png']:
                self.assertTrue((result['evaluation_dir'] / name).is_file(), name)
            report = result['evaluation_dir'] / 'xai_results_report.html'
            self.assertIn(image_id, report.read_text())
            with patch.object(common, 'load_adapter', side_effect=AssertionError('Model loaded during resume')):
                resumed = common.run('OC_ResNet', args)
            self.assertEqual(resumed['completed'], 1)
            self.assertEqual(len(resumed['rows']), 3)
            self.assertEqual(resumed['timing']['computed_images'], 0)
            self.assertEqual(resumed['timing']['skipped_images'], 1)
            args.target_class = 1
            with self.assertRaisesRegex(ValueError, 'settings/inputs changed'):
                common.run('OC_ResNet', args)

    def test_missing_compact_and_wrong_dataset_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, image_id = self.fixture(root, 'CAMO')
            args = common.create_parser('OC_ViT').parse_args(['--config', str(config)])
            with self.assertRaisesRegex(ValueError, 'imagenet'):
                common.prepare_inputs('OC_ViT', args)
            args = common.create_parser('COD_ViT').parse_args(['--config', str(config)])
            next((root / 'partitions').rglob('*_compact.npy')).unlink()
            with self.assertRaisesRegex(ValueError, 'No completed SAM_c'):
                common.prepare_inputs('COD_ViT', args)

    def test_single_region_kernel_shap_is_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, image_id = self.fixture(root, 'CAMO')
            np.save(next((root / 'partitions').rglob('*_compact.npy')), np.zeros((16, 20), dtype=np.uint16))
            args = common.create_parser('COD_ViT').parse_args([
                '--config', str(config), '--bg-type', 'black', '--max-evals', '8',
                '--target-class', '0', '--no-auc', '--no-plots', '--no-html', '--torch-threads', '2'])
            result = common.run('COD_ViT', args, adapter=SmallAdapter())
            with np.load(result['run_dir'] / image_id / f'{image_id}_attributions.npz') as values:
                delta = result['rows'][0]['f_S'] - result['rows'][0]['f_0']
                np.testing.assert_allclose(values['SAM_c_kernelshap'], delta)

    def test_progress_checker_recognizes_filename_stems_and_manifests(self):
        import check_experiment_progress as progress
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_id = 'camourflage_00001'
            folder = root / image_id
            folder.mkdir()
            (folder / f'{image_id}_predictions.json').write_text('{}')
            (folder / f'{image_id}_complete.json').write_text(json.dumps({
                'artifacts': [f'{image_id}_predictions.json']}))
            self.assertEqual(progress.output_status_for_image(root, image_id, common.METHODS, False), (True, []))
            (root / 'run_info.json').write_text(json.dumps({'image_ids': [image_id]}))
            self.assertEqual(progress.expected_image_ids_for_experiment(root, {'unrelated'}), {image_id})

    def test_gt_only_filters_before_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, first = self.fixture(root, 'ImageNet')
            second = 'ILSVRC2012_val_00000002'
            import shutil
            shutil.copy(root / 'images' / f'{first}.JPEG', root / 'images' / f'{second}.JPEG')
            folder = next((root / 'partitions').iterdir())
            shutil.copy(folder / f'{first}_compact.npy', folder / f'{second}_compact.npy')
            shutil.copy(folder / f'{first}_results.json', folder / f'{second}_results.json')
            masks = root / 'gt/ImageNetS50/validation-segmentation/n00000001'
            masks.mkdir(parents=True)
            Image.fromarray(np.ones((16, 20), dtype=np.uint8)).save(masks / f'{second}.png')
            settings = yaml.safe_load(config.read_text())
            settings['data']['ground_truth'] = {'format': 'imagenets', 'root': str(root / 'gt'), 'variant': 50}
            config.write_text(yaml.safe_dump(settings))
            args = common.create_parser('OC_ResNet').parse_args([
                '--config', str(config), '--show-gt', '--gt-only', '--limit', '1'])
            inputs = common.prepare_inputs('OC_ResNet', args)
            self.assertEqual([r['image_id'] for r in inputs['records']], [second])

    def test_explain_all_artifacts_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            config, image_id = self.fixture(Path(directory), 'ImageNet')
            args = common.create_parser('OC_ResNet').parse_args([
                '--config', str(config), '--explain_all', '--gradient_based', '--bpt-budgets', '8', '--lime-budgets', '8', '--aa-budget', '8',
                '--gradient-samples', '2', '--idg-steps', '4', '--max-evals', '8',
                '--no-auc', '--no-heatmaps', '--no-html', '--torch-threads', '2'])
            result = common.run('OC_ResNet', args, adapter=SmallAdapter())
            folder = result['run_dir'] / image_id
            status = json.loads((folder / f'{image_id}_method_status.json').read_text())
            self.assertEqual(status['LIME-8']['status'], 'complete')
            self.assertEqual(status['LRP']['status'], 'unsupported')
            values = np.load(folder / f'{image_id}_attributions.npz')
            self.assertIn('BPT-8', values.files)
            self.assertIn('Shap-AA-8', values.files)
            self.assertIn('BPT+SAM_c-8', values.files)
            self.assertIn('SAM_c+KernelSHAP-8', values.files)
            self.assertNotIn('BPT', values.files)
            self.assertEqual(status['LIME-8']['requested_regions'], 100)
            self.assertNotIn('LRP', values.files)
            self.assertTrue((folder / f'{image_id}_all_methods.png').is_file())
            self.assertFalse((folder / f'LIME-8_{image_id}.png').exists())
            resumed = common.run('OC_ResNet', args, adapter=SmallAdapter())
            self.assertEqual(len(resumed['rows']), len(result['rows']))
            # Without --gradient_based the finished image is reused and its gradient rows are left out.
            args.gradient_based = False
            reduced = common.run('OC_ResNet', args, adapter=SmallAdapter())
            methods = {row['method'] for row in reduced['rows']}
            self.assertFalse(methods & set(allx_gradients()))
            self.assertIn('BPT-8', methods)

    def test_two_row_layout_and_bpt_cut(self):
        from types import SimpleNamespace
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        tree = SimpleNamespace(N=7, U=4, cl_left=np.array([0, 2, 4]),
                               cl_right=np.array([1, 3, 5]), leaf_idx=np.arange(4),
                               cl_start=np.array([0, 2, 0]), cl_end=np.array([2, 4, 4]),
                               pixels=np.arange(4))
        labels = common.bpt_partition_labels(tree, 2, (2, 2))
        self.assertEqual(len(np.unique(labels)), 2)
        self.assertEqual(labels[0, 0], labels[0, 1])
        maps = {method: np.ones((1, 2, 2)) for method in common.METHODS}
        curve = {'xs': [0, 1], 'y_clipr': [0, 1], 'auc_clipr': .5}
        auc = [{'label': method, 'auc_ins': curve, 'auc_del': curve} for method in common.METHODS]
        captured = []
        def capture(fig, *args, **kwargs):
            captured.extend(fig.axes[:9])
        with patch.object(Figure, 'savefig', capture):
            common.explanation_grid(SimpleNamespace(plt=plt), image, labels, maps,
                                    {'explained_class': 'object'}, 'unused.png',
                                    bpt_partition=labels, auc_results=auc,
                                    ground_truth={'mask': np.array([[0, 1], [0, 0]], dtype=bool), 'status': 'matched'})
        self.assertEqual([ax.get_title() for ax in captured[:6]],
                         ['Input', 'BPT: 2 regions', 'SAM_c: 2 regions',
                          *[f'Attributions-{method}' for method in common.METHODS]])
        self.assertEqual(len(captured), 9)  # Six image panels plus three colorbars.
        for ax in captured[3:6]:
            self.assertEqual(len(ax.images), 2)  # Notebook GT boundary overlay on every attribution.
            self.assertTrue(ax.axison)
            self.assertEqual(len(ax.get_xticks()), 0)
            self.assertEqual(len(ax.get_yticks()), 0)
            self.assertTrue(all(spine.get_visible() for spine in ax.spines.values()))

    def test_camo_gt_in_explanation_grid_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, image_id = self.fixture(root, 'CAMO')
            gt_dir = root / 'GT/Train'
            gt_dir.mkdir(parents=True)
            mask = np.zeros((16, 20), dtype=np.uint8)
            mask[:8, :10] = 255
            Image.fromarray(mask).save(gt_dir / f'{image_id}.png')
            settings = yaml.safe_load(config.read_text())
            settings['data']['ground_truth'] = {'format': 'binary', 'root': str(gt_dir.parent), 'split': 'Train'}
            config.write_text(yaml.safe_dump(settings))
            args = common.create_parser('COD_ViT').parse_args([
                '--config', str(config), '--max-evals', '8', '--kernel-shap-samples', '10',
                '--show_gt', '--no-auc', '--no-heatmaps', '--torch-threads', '2'])
            result = common.run('COD_ViT', args, adapter=SmallAdapter())
            folder = result['run_dir'] / image_id
            self.assertTrue((folder / f'{image_id}_xai_results.png').is_file())
            ground_truth = json.loads((folder / f'{image_id}_gt.json').read_text())
            self.assertEqual(ground_truth['class_name'], 'Camouflaged object')
            self.assertEqual(ground_truth['scope'], 'dataset_foreground')
            self.assertEqual(ground_truth['foreground_pixels'], 80)
            manifest = json.loads((folder / f'{image_id}_complete.json').read_text())
            self.assertIn(f'{image_id}_gt_labels.npz', manifest['artifacts'])


if __name__ == '__main__':
    unittest.main()


def allx_gradients():
    from all_methods import GRADIENT_METHODS
    return GRADIENT_METHODS


def test_old_runs_with_and_without_heatmaps_resume_under_the_new_defaults():
    parser = common.create_parser('OC_ResNet')
    new = parser.parse_args([])
    assert not new.save_heatmaps
    old_default = parser.parse_args([]); old_default.save_heatmaps = True
    del old_default.save_gt_png  # A namespace from before --gt-png existed.
    assert common.run_signature('OC_ResNet', new) == common.run_signature('OC_ResNet', old_default)
    assert common.run_signature('OC_ResNet', parser.parse_args(['--heatmaps', '--gt-png'])) == \
        common.run_signature('OC_ResNet', new)
    # Runs made with --no-heatmaps before the change are matched by the legacy variant.
    assert common.run_signature('OC_ResNet', new, legacy_no_heatmaps=True) != common.run_signature('OC_ResNet', new)


def test_gt_figure_is_optional():
    from ground_truth import save_ground_truth
    import tempfile as _tempfile
    gt = {'mask': np.ones((4, 4), dtype=bool), 'label_map': np.ones((4, 4), dtype=int), 'class_name': 'x',
          'status': 'matched', 'foreground_pixels': 16}
    with _tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        metadata = save_ground_truth(gt, np.zeros((4, 4, 3), dtype=np.uint8), folder, 'a', preview=False)
        assert metadata['preview_path'] is None and not (folder / 'a_gt.png').exists()
        assert (folder / 'a_gt.npy').is_file() and (folder / 'a_gt_labels.npz').is_file() and (folder / 'a_gt.json').is_file()
