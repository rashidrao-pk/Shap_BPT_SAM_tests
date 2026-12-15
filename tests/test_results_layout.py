import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src/scripts/explanations'), str(ROOT / 'src/scripts')]

import results_layout as layout  # noqa: E402


def test_every_runner_has_a_dataset_and_model_folder():
    import experiment_common
    runners = set(experiment_common.DEFAULT_CONFIGS) | {'OD_yolo'}
    assert runners == set(layout.RESULT_FOLDERS)
    for kind, model in experiment_common.MODEL_NAMES.items():
        assert layout.DEFAULT_MODELS[kind] == model
        assert layout.folders(kind, model) == layout.RESULT_FOLDERS[kind]


def test_folders_by_dataset_then_model(tmp_path):
    assert layout.model_root(tmp_path, 'OD_yolo') == tmp_path / 'MSCOCO' / 'YOLO'
    assert layout.model_root(tmp_path, 'OD_DETR', 'facebook/detr-resnet-50') == tmp_path / 'MSCOCO' / 'DETR'
    assert layout.model_root(tmp_path, 'OC_VGG', 'vgg16') == tmp_path / 'ImageNet' / 'VGG16'
    # Other detector weights do not share a folder with the default model.
    assert layout.folders('OD_yolo', 'yolo11m') == ('MSCOCO', 'yolo11m')
    assert layout.folders('OD_yolo', '/w/yolo_26.pt') == ('MSCOCO', 'yolo_26')
    assert layout.folders('OD_DETR', 'facebook/detr-resnet-101') == ('MSCOCO', 'detr-resnet-101')


def test_old_runner_folder_moves_with_its_evaluations(tmp_path):
    explanations, evaluations = tmp_path / 'x', tmp_path / 'e'
    for root in (explanations, evaluations):
        (root / 'OD_yolo' / 'MSCOCO_p_split' / 'bg_full_B1000' / '1').mkdir(parents=True)
    assert layout.move_run_label(explanations, evaluations, 'OD_yolo', 'MSCOCO_p_split', 'yolo11s', dry_run=True)
    assert (explanations / 'OD_yolo').is_dir()  # A dry run changes nothing.
    layout.move_run_label(explanations, evaluations, 'OD_yolo', 'MSCOCO_p_split', 'yolo11s')
    for root in (explanations, evaluations):
        assert (root / 'MSCOCO' / 'YOLO' / 'MSCOCO_p_split' / 'bg_full_B1000' / '1').is_dir()
        assert not (root / 'OD_yolo').exists()
    assert layout.move_run_label(explanations, evaluations, 'OD_yolo', 'MSCOCO_p_split') == []


def test_existing_new_folder_is_never_overwritten(tmp_path):
    (tmp_path / 'OC_ResNet' / 'ImageNet_p' / 'old').mkdir(parents=True)
    (tmp_path / 'ImageNet' / 'ResNet50' / 'ImageNet_p' / 'new').mkdir(parents=True)
    message = layout.move_legacy(tmp_path / 'OC_ResNet' / 'ImageNet_p', tmp_path / 'ImageNet' / 'ResNet50' / 'ImageNet_p')
    assert 'left as it is' in message
    assert (tmp_path / 'OC_ResNet' / 'ImageNet_p' / 'old').is_dir()
    assert not (tmp_path / 'ImageNet' / 'ResNet50' / 'ImageNet_p' / 'old').exists()


def test_move_all(tmp_path):
    for kind, label in [('OC_ResNet', 'ImageNet_a'), ('OC_VGG', 'ImageNet_a'), ('COD_ViT', 'CAMO_b')]:
        (tmp_path / 'x' / kind / label / 'bg_black_B1000').mkdir(parents=True)
    (tmp_path / 'x' / 'xai_leaderboard').mkdir()
    layout.main(['--explanations-root', str(tmp_path / 'x'), '--evaluations-root', str(tmp_path / 'e')])
    assert sorted(p.relative_to(tmp_path / 'x').as_posix() for p in (tmp_path / 'x').glob('*/*/*')) == [
        'CAMO/ViT-B16/CAMO_b', 'ImageNet/ResNet50/ImageNet_a', 'ImageNet/VGG16/ImageNet_a']
    assert (tmp_path / 'x' / 'xai_leaderboard').is_dir()


def test_leaderboard_finds_both_layouts(tmp_path):
    import xai_leaderboard as board
    new = tmp_path / 'MSCOCO' / 'YOLO' / 'MSCOCO_sam2_p' / 'bg_full_B1000'
    old = tmp_path / 'OC_ResNet' / 'ImageNet_sam1_p' / 'bg_full_B1000'
    for folder in (new, old):
        folder.mkdir(parents=True)
        (folder / board.TABLE).write_text('')
    runs = {run['dataset']: run for run in board.find_runs(tmp_path)}
    assert runs['MSCOCO']['runner'] == 'YOLO' and runs['MSCOCO']['partitions'] == 'MSCOCO_sam2_p'
    assert runs['ImageNet']['runner'] == 'OC_ResNet'


def test_other_weights_do_not_take_the_old_default_results(tmp_path):
    (tmp_path / 'OD_yolo' / 'MSCOCO_p').mkdir(parents=True)
    assert layout.move_run_label(tmp_path, None, 'OD_yolo', 'MSCOCO_p', 'yolo11m') == []
    assert (tmp_path / 'OD_yolo' / 'MSCOCO_p').is_dir()


def test_runner_is_known_from_either_layout():
    assert layout.runner_of('r/explanations/MSCOCO/YOLO/p/bg_full_B1000') == 'OD_yolo'
    assert layout.runner_of('r/explanations/OD_yolo/p/bg_full_B1000') == 'OD_yolo'
    assert layout.runner_of('r/explanations/CelebAHQ/CelebA-CNN/p/Smiling/bg_full_B1000') == 'OC_CelebA'
    assert layout.runner_of('r/other/p') is None
