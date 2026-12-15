"""Where explanation results are saved: one folder per dataset, one folder per explained model inside it.

    results/explanations/<dataset>/<model>/<partitions>/<run>/<image>/
    e.g. results/explanations/MSCOCO/YOLO/MSCOCO_sam2_large_254_compact-sam_200_split/bg_full_B1000/<image>/

The evaluation tree mirrors it (results/evaluations/<dataset>/<model>/...). Runs written before this layout sit under
the runner's name (results/explanations/OD_yolo/<partitions>/...): a runner moves its own old folder to the new
place when it starts, and `python src/scripts/explanations/results_layout.py --config X` moves all of them at once.
"""
from __future__ import annotations

import argparse
from pathlib import Path

# Runner -> (dataset folder, model folder). Dataset names are the ones of budget_steps and the leaderboard.
RESULT_FOLDERS = {
    'OC_ResNet': ('ImageNet', 'ResNet50'),
    'OC_VGG': ('ImageNet', 'VGG16'),
    'OC_ViT': ('ImageNet', 'ViT-B16'),
    'OD_yolo': ('MSCOCO', 'YOLO'),
    'OD_DETR': ('MSCOCO', 'DETR'),
    'COD_ViT': ('CAMO', 'ViT-B16'),
    'OC_CelebA': ('CelebAHQ', 'CelebA-CNN'),
    'OC_BUSI': ('BUSI', 'SigLIP'),
    'OC_PartImageNet': ('PartImageNet', 'ResNet50'),
    'OC_FunnyBirds': ('FunnyBirds', 'ResNet50'),
    'OC_PACO': ('PACO', 'ResNet50'),
    'OC_KvasirSEG': ('KvasirSEG', 'ViT'),
    'OC_ISIC2018': ('ISIC2018', 'EfficientNet-B0'),
    'OD_DOTA': ('DOTA', 'YOLO-OBB'),
    'VL_RefCOCO': ('RefCOCO', 'CLIP'),
}
# The model each runner explains by default (experiment_common.MODEL_NAMES, plus OD_yolo's own default).
DEFAULT_MODELS = {
    'OC_ResNet': 'resnet50', 'OC_VGG': 'vgg16', 'OC_ViT': 'vit_b_16', 'OD_yolo': 'yolo11s',
    'OD_DETR': 'facebook/detr-resnet-50', 'COD_ViT': 'vit_b_16', 'OC_CelebA': 'celeba_cnn',
    'OC_BUSI': 'ghostsas001/busi-breast-ultrasound-siglip', 'OC_PartImageNet': 'resnet50',
    'OC_FunnyBirds': 'resnet50', 'OC_PACO': 'resnet50', 'OC_KvasirSEG': 'mmuratarat/kvasir-v2-classifier',
    'OC_ISIC2018': 'adeIaide/skin-lesion-7class-efficientnet', 'OD_DOTA': 'yolo11s-obb',
    'VL_RefCOCO': 'openai/clip-vit-base-patch32',
}


def folders(kind, model=None):
    """(dataset, model) folder names of a runner. Other detector weights (--model yolo11m) get their own folder."""
    if kind not in RESULT_FOLDERS:
        raise ValueError(f'No results folder for runner {kind!r}; add it to RESULT_FOLDERS')
    dataset, name = RESULT_FOLDERS[kind]
    if model is not None and str(model) != DEFAULT_MODELS[kind]:
        name = Path(str(model)).name.removesuffix('.pt') or name  # 'facebook/detr-resnet-101' -> 'detr-resnet-101'
    return dataset, name


def runner_of(run_dir):
    """Runner name of a run folder in either layout, from its parent folders; None if unknown."""
    names = [part.name for part in Path(run_dir).parents]
    for name in names:
        if name in RESULT_FOLDERS:
            return name
    pairs = set(zip(names[1:], names))  # (dataset, model)
    return next((kind for kind, pair in RESULT_FOLDERS.items() if pair in pairs), None)


def model_root(root, kind, model=None):
    """<root>/<dataset>/<model>: the folder that holds one partitions folder per run label."""
    dataset, name = folders(kind, model)
    return Path(root) / dataset / name


def move_legacy(old, new, dry_run=False):
    """Move one old-layout folder (<root>/<runner>/<partitions>) to its new place. Returns a message, or None."""
    old, new = Path(old), Path(new)
    if not old.is_dir():
        return None
    if new.exists():
        return f'[results layout] both {old} and {new} exist: the old folder is left as it is (merge or delete it)'
    if dry_run:
        return f'[results layout] would move {old} -> {new}'
    new.parent.mkdir(parents=True, exist_ok=True)
    try:
        old.rename(new)
    except FileNotFoundError:
        if new.exists():  # Another job of the same run moved it first.
            return None
        raise
    try:
        old.parent.rmdir()  # The runner folder, once its last partitions folder has moved.
    except OSError:
        pass
    return f'[results layout] moved {old} -> {new}'


def move_run_label(explanations_root, evaluations_root, kind, label, model=None, dry_run=False):
    """Move one runner's partitions folder (results and evaluations) to the new layout; prints what it did.

    Only for the runner's default model: an old folder does not say which other weights it was made with."""
    messages = []
    if model is not None and str(model) != DEFAULT_MODELS[kind]:
        return messages
    for root in dict.fromkeys(Path(path) for path in (explanations_root, evaluations_root) if path is not None):
        message = move_legacy(root / kind / label, model_root(root, kind, model) / label, dry_run)
        if message:
            print(message, flush=True)
            messages.append(message)
    return messages


def move_all(explanations_root, evaluations_root=None, dry_run=False):
    """Move every old-layout runner folder found under the roots (default model folders)."""
    messages = []
    for root in dict.fromkeys(Path(path) for path in (explanations_root, evaluations_root) if path is not None):
        for kind in RESULT_FOLDERS:
            folder = root / kind
            if not folder.is_dir():
                continue
            for label in sorted(path.name for path in folder.iterdir() if path.is_dir()):
                message = move_legacy(folder / label, model_root(root, kind) / label, dry_run)
                if message:
                    print(message, flush=True)
                    messages.append(message)
    return messages


def main(argv=None):
    parser = argparse.ArgumentParser(description='Move explanation results from <runner>/ to <dataset>/<model>/')
    parser.add_argument('--config', default='MSCOCO_epito', help='Any config: only its output.* roots are used')
    parser.add_argument('--explanations-root', type=Path, help='Default: the config output.explanations')
    parser.add_argument('--evaluations-root', type=Path, help='Default: the config output.evaluations')
    parser.add_argument('--dry-run', action='store_true', help='Only print what would move')
    args = parser.parse_args(argv)
    explanations, evaluations = args.explanations_root, args.evaluations_root
    if explanations is None or evaluations is None:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from config_paths import load_path_config, output_path
        config = load_path_config(args.config)
        explanations = explanations or output_path(config, 'explanations')
        evaluations = evaluations or output_path(config, 'evaluations')
    messages = move_all(explanations, evaluations, args.dry_run)
    if not messages:
        print(f'[results layout] nothing to move under {explanations} and {evaluations}')
    return messages


if __name__ == '__main__':
    main()
