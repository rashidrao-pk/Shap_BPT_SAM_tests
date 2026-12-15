#!/usr/bin/env python
"""Run YOLO object-detection explanations from saved MS-COCO partitions.

Copied from src/scripts/run_yolo_full_all.py, with saved-partition method
selection and input validation for generated MS-COCO partition datasets.
It computes explanations, AUC metrics, timing summaries, plots, and a
single HTML report from saved per-image results.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote

PROJECT_ROOT_HINT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT_HINT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_HINT))

EXPLANATIONS_DIR = Path(__file__).resolve().parent
if str(EXPLANATIONS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPLANATIONS_DIR))

SCRIPTS_DIR = PROJECT_ROOT_HINT / 'src/scripts'
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import yaml
from config_paths import output_path, partition_path, evaluation_path
from yolo_io import YOLO_INPUT_VERSION, ultralytics_input  # Ultralytics expects BGR arrays
import guide_options
import xai_timing


def load_runtime_dependencies():
    global cv2, matplotlib, plt, np, pd, shap_bpt, torch, COCO, gaussian_filter, gaussian, transforms, tqdm, YOLO, attempt_download_asset, safe_download
    import cv2
    import matplotlib
    
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import shap_bpt
    import torch
    from pycocotools.coco import COCO
    from scipy.ndimage import gaussian_filter
    from skimage.filters import gaussian
    from torchvision import transforms
    from tqdm.auto import tqdm
    from ultralytics import YOLO
    from ultralytics.utils.downloads import attempt_download_asset, safe_download


# This experiment compares only these three explanation methods.
METHOD_ORDER = ["BPT", "SAM_c", "SAM_c_kernelshap"]
SUPPORTED_METHODS = list(METHOD_ORDER)
METHOD_LABELS = {"BPT": "BPT", "SAM_c": "BPT+SAM_c",
                 "SAM_c_kernelshap": "SAM_c+Kernel SHAP"}


def partition_type_for_method(method):
    if method == "BPT":
        return None
    if method in {"SAM_c", "SAM_c_kernelshap"}:
        return "compact"
    raise ValueError(f"Unsupported explanation method: {method}")

PARTITION_TIME_BY_METHOD = {
    "BPT": None,
    "sam": "time_sam",
    "coverage": "time_coverage",
    "SAM_c": "time_compact",
    "filled": "time_filler",
    "refined": "time_refined",
    "refined_filled": "time_refined_filled",
    "SAM_c_kernelshap": "time_compact",
}
FAITHFULNESS_METRIC_COLUMNS = [
    "sensitivity_n_corr",
    "stability_top10_jaccard",
]
BACKGROUND_REPLACEMENT_DETAILS = {
    "noise": "Gaussian random background, blurred with sigma=2",
    "blurred": "Input image blurred with Gaussian sigma=8",
    "black": "All pixels set to 0",
    "gray": "All pixels set to 127",
    "white": "All pixels set to 255",
    "full": "Average over black, gray, white, blurred, and noise backgrounds",
}
BACKGROUND_EXP_INDEX = {
    "noise": 1,
    "blurred": 2,
    "black": 3,
    "white": 4,
    "full": 5,
    "gray": 6,
}
BUDGET_EXP_INDEX = {
    50: 1,
    100: 2,
    250: 3,
    500: 4,
    1000: 5,
}
BUDGET_EXP_DETAILS = {
    50: "Very low explanation budget",
    100: "Low explanation budget",
    250: "Medium-low explanation budget",
    500: "Default explanation budget",
    1000: "High explanation budget",
}
MODEL_EXP_PREFIX = {
    "yolo": ("E1", "yolov11"),
    "yolov11": ("E1", "yolov11"),
    "resnet": ("E2", "ResNet-50"),
    "resnet50": ("E2", "ResNet-50"),
    "vit": ("E3", "ViT-B/16"),
    "vit_b_16": ("E3", "ViT-B/16"),
    "detr": ("E4", "DETR"),
}


def experiment_mapping_rows() -> list[dict]:
    rows = []
    for prefix, model_name in [
        ("E1", "yolov11"),
        ("E2", "ResNet-50"),
        ("E3", "ViT-B/16"),
        ("E4", "DETR"),
    ]:
        for bg_type, index in BACKGROUND_EXP_INDEX.items():
            rows.append(
                {
                    "Exp No": f"{prefix}_{index}",
                    "Model": model_name,
                    "Background Replacement Values": bg_type,
                    "Budget": "-",
                    "Details": BACKGROUND_REPLACEMENT_DETAILS.get(bg_type, "-"),
                }
            )
    for bg_type, bg_index in BACKGROUND_EXP_INDEX.items():
        for budget, budget_index in BUDGET_EXP_INDEX.items():
            rows.append(
                {
                    "Exp No": f"E1_{bg_index}_{budget_index}",
                    "Model": "yolov11",
                    "Background Replacement Values": bg_type,
                    "Budget": budget,
                    "Details": f"{BACKGROUND_REPLACEMENT_DETAILS.get(bg_type, '-')}; {BUDGET_EXP_DETAILS.get(budget, '-')}",
                }
            )
    return rows


def budget_exp_suffix(max_evals: int) -> str:
    if max_evals in BUDGET_EXP_INDEX:
        return str(BUDGET_EXP_INDEX[max_evals])
    return f"custom{max_evals}"


def budget_exp_index(max_evals: int) -> int | None:
    return BUDGET_EXP_INDEX.get(max_evals)


def infer_experiment_no(
    model_group: str,
    bg_type: str,
    explicit_exp_no: str | None = None,
    max_evals: int | None = None,
    include_budget: bool = False,
) -> str:
    if explicit_exp_no:
        return explicit_exp_no
    key = model_group.lower().replace("-", "").replace("/", "_")
    prefix = MODEL_EXP_PREFIX.get(key, ("E1", model_group))[0]
    exp_no = f"{prefix}_{BACKGROUND_EXP_INDEX.get(bg_type, 0)}"
    if include_budget and max_evals is not None:
        exp_no = f"{exp_no}_{budget_exp_suffix(int(max_evals))}"
    return exp_no


def add_exp_suffix(results_name: str, exp_no: str | None) -> str:
    if not exp_no:
        return results_name
    return results_name if results_name.endswith(f"_{exp_no}") else f"{results_name}_{exp_no}"


def save_run_info(path_results: Path, run_info: dict) -> None:
    path_results.mkdir(parents=True, exist_ok=True)
    mapping_rows = experiment_mapping_rows()
    mapping_df = pd.DataFrame(mapping_rows)
    mapping_csv = path_results / "experiment_mapping.csv"
    mapping_json = path_results / "experiment_mapping.json"
    run_info_path = path_results / "run_info.json"

    mapping_df.to_csv(mapping_csv, index=False)
    mapping_json.write_text(json.dumps(mapping_rows, indent=2), encoding="utf-8")
    run_info_path.write_text(
        json.dumps(
            {
                **run_info,
                "saved_at": datetime.now().isoformat(timespec="seconds"),
                "experiment_mapping_csv": str(mapping_csv),
                "experiment_mapping_json": str(mapping_json),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Run info saved to: {run_info_path}")
    print(f"Experiment mapping saved to: {mapping_csv}")


def find_project_root(start: Path | None = None) -> Path:
    start = PROJECT_ROOT_HINT if start is None else Path(start).resolve()
    for path in (start, *start.parents):
        if (path / "pyproject.toml").exists() and (path / "shap_bpt").is_dir():
            return path
    raise FileNotFoundError("Could not find the project root.")


def load_config(project_root: Path, config_name_or_path: str) -> dict:
    config_path = Path(config_name_or_path)
    if not config_path.suffix:
        config_path = project_root / "src" / "configs" / f"{config_name_or_path}.yaml"
    if not config_path.is_absolute():
        config_path = project_root / config_path
    with config_path.open("r") as f:
        return yaml.safe_load(f)


def resolve_checkpoint_dir(project_root: Path, checkpoint_dir: str | None = None) -> Path:
    path = Path(checkpoint_dir).expanduser() if checkpoint_dir else project_root / "src" / "notebooks" / "checkpoints"
    if not path.is_absolute():
        path = project_root / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def checkpoint_search_dirs(project_root: Path, primary: Path) -> list[Path]:
    dirs = [
        primary,
        project_root / "src" / "notebooks" / "checkpoints",
        project_root / "src" / "checkpoints",
        project_root / "checkpoints",
    ]
    unique_dirs = []
    for path in dirs:
        path = path.resolve()
        if path not in unique_dirs:
            unique_dirs.append(path)
    return unique_dirs


def resolve_yolo_source(project_root: Path, model_name: str, weights: str | None = None, checkpoint_dir: str | None = None) -> str:
    checkpoint_path = resolve_checkpoint_dir(project_root, checkpoint_dir)
    search_dirs = checkpoint_search_dirs(project_root, checkpoint_path)
    if weights:
        weights_text = str(weights)
        if weights_text.lower().startswith(("https://", "http://")):
            target = checkpoint_path / Path(unquote(weights_text.split("?")[0])).name
            if not target.exists():
                safe_download(url=weights_text, file=target, unzip=False)
            return str(target)

        weights_path = Path(weights_text).expanduser()
        if not weights_path.is_absolute():
            weights_path = project_root / weights_path
        return str(weights_path)

    model_text = str(model_name)
    model_path = Path(model_text).expanduser()
    if model_path.suffix or "/" in model_text:
        if not model_path.is_absolute():
            model_path = project_root / model_path
        return str(model_path)

    candidates = []
    for stem in (model_text, model_text.replace("_", "")):
        for search_dir in search_dirs:
            candidates.append(search_dir / f"{stem}.pt")
            candidates.append(search_dir / stem)
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    attempted = []
    for stem in (model_text, model_text.replace("_", "")):
        asset_name = stem if stem.endswith(".pt") else f"{stem}.pt"
        target = checkpoint_path / asset_name
        attempted.append(str(target))
        try:
            downloaded = Path(attempt_download_asset(target, release="latest"))
            if downloaded.exists():
                return str(downloaded)
        except Exception:
            pass

    raise FileNotFoundError(
        "Could not find or download YOLO checkpoint. "
        f"Looked in: {[str(path) for path in search_dirs]}. Attempted downloads: {attempted}. "
        f"For a custom model, place it at {checkpoint_path / (model_text + '.pt')} "
        "or pass --weights /path/to/model.pt or --weights https://.../model.pt."
    )


def select_device(name: str = "auto") -> torch.device:
    if name == "cuda":
        return torch.device("cuda")
    if name == "mps":
        return torch.device("mps")
    if name == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {seconds:.0f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes)}m"


def bytes_to_gib(value: int | float | None) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) / (1024 ** 3):.2f} GiB"


def cuda_device_index(device: torch.device) -> int:
    if device.type == "cuda" and device.index is not None:
        return device.index
    return torch.cuda.current_device()


def cuda_memory_snapshot(device: torch.device) -> dict:
    if device.type != "cuda" or not torch.cuda.is_available():
        return {}
    try:
        index = cuda_device_index(device)
        free_mem, total_mem = torch.cuda.mem_get_info(index)
        allocated = torch.cuda.memory_allocated(index)
        reserved = torch.cuda.memory_reserved(index)
        peak_allocated = torch.cuda.max_memory_allocated(index)
        peak_reserved = torch.cuda.max_memory_reserved(index)
        return {
            "free": free_mem,
            "total": total_mem,
            "allocated": allocated,
            "reserved": reserved,
            "peak_allocated": peak_allocated,
            "peak_reserved": peak_reserved,
            "peak_allocated_pct": (peak_allocated / total_mem * 100) if total_mem else None,
            "peak_reserved_pct": (peak_reserved / total_mem * 100) if total_mem else None,
        }
    except Exception:
        return {}


def describe_compute_resources(device: torch.device) -> None:
    print("Compute resources:")
    print(f"  Selected device: {device}")
    print(f"  CPU cores: {os.cpu_count() or 'unknown'}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    print(f"  MPS available: {hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()}")

    if torch.cuda.is_available():
        index = cuda_device_index(device) if device.type == "cuda" else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        snapshot = cuda_memory_snapshot(torch.device(f"cuda:{index}"))
        print(f"  CUDA devices: {torch.cuda.device_count()}")
        print(f"  GPU name: {torch.cuda.get_device_name(index)}")
        print(f"  GPU total memory: {bytes_to_gib(props.total_memory)}")
        if snapshot:
            print(f"  GPU free memory now: {bytes_to_gib(snapshot['free'])}")
            print(f"  GPU reserved by PyTorch now: {bytes_to_gib(snapshot['reserved'])}")
    elif device.type == "mps":
        print("  GPU name: Apple Metal Performance Shaders")
        print("  GPU memory detail: not exposed by PyTorch MPS like CUDA.")
    else:
        print("  GPU name: n/a")
        print("  GPU memory detail: n/a")


def reset_iteration_resource_counters(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.synchronize(cuda_device_index(device))
            torch.cuda.reset_peak_memory_stats(cuda_device_index(device))
        except Exception:
            pass


def iteration_resource_summary(device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.synchronize(cuda_device_index(device))
        except Exception:
            pass
        snapshot = cuda_memory_snapshot(device)
        if snapshot:
            return (
                f", peak_gpu_mem={bytes_to_gib(snapshot['peak_allocated'])}"
                f" ({snapshot['peak_allocated_pct']:.1f}% allocated),"
                f" peak_reserved={bytes_to_gib(snapshot['peak_reserved'])}"
                f" ({snapshot['peak_reserved_pct']:.1f}% reserved)"
            )
        return ", peak_gpu_mem=n/a"

    if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
        try:
            return f", mps_allocated={bytes_to_gib(torch.mps.current_allocated_memory())}"
        except Exception:
            return ", mps_allocated=n/a"

    return ""


def normalize_image_id(value) -> str:
    text = str(value)
    if text.endswith(".0"):
        text = text[:-2]
    return text.zfill(12)


def load_image(fname: str | Path, device: torch.device, bg_type: str = "full", im_size=None):
    img_bgr = cv2.imread(str(fname))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {fname}")
    image_to_explain = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if im_size is not None:
        image_to_explain = cv2.resize(image_to_explain, im_size)

    np.random.seed(0)
    bkgnd0 = np.full_like(image_to_explain, 0)
    bkgnd1 = np.full_like(image_to_explain, 127)
    bkgnd2 = np.full_like(image_to_explain, 255)
    bkgnd3 = gaussian(image_to_explain, 8, channel_axis=-1) * 255
    bkgnd4 = np.clip(np.random.normal(128, 128, size=image_to_explain.shape), 0, 255).astype(np.uint8)
    bkgnd4 = (gaussian(bkgnd4, 2.0, channel_axis=-1) * 255).astype(np.uint8)

    if bg_type == "black":
        background_image_set = np.array([bkgnd0])
    elif bg_type == "gray":
        background_image_set = np.array([bkgnd1])
    elif bg_type == "white":
        background_image_set = np.array([bkgnd2])
    elif bg_type == "blurred":
        background_image_set = np.array([bkgnd3])
    elif bg_type == "noise":
        background_image_set = np.array([bkgnd4])
    elif bg_type == "full":
        background_image_set = np.array([bkgnd0, bkgnd1, bkgnd2, bkgnd3, bkgnd4])
    else:
        raise ValueError(f"Unknown bg_type: {bg_type}")

    model_preprocess = transforms.Compose([transforms.ToTensor()])
    background_tensors = torch.cat(
        [torch.unsqueeze(model_preprocess(bkgnd.astype(np.float32) / 255.0), dim=0) for bkgnd in background_image_set]
    ).to(device)
    return image_to_explain, image_to_explain.copy(), background_image_set, background_tensors


def yolo_class_count(model: YOLO) -> int:
    names = getattr(model, "names", {})
    return len(names) if names is not None else 80


def yolo_result_to_scores(result, num_classes: int, aggregate: str = "sum"):
    p = np.zeros(num_classes)
    for cls, prob in zip(result.boxes.cls.cpu().numpy(), result.boxes.conf.cpu().numpy()):
        cls = int(cls)
        if cls >= num_classes:
            continue
        if aggregate == "max":
            p[cls] = max(p[cls], float(prob))
        else:
            p[cls] += float(prob)
    return p


def predict_yolo(model: YOLO, x, num_classes: int | None = None, verbose: bool = False, aggregate: str = "sum"):
    num_classes = yolo_class_count(model) if num_classes is None else num_classes
    with xai_timing.current().step("yolo.predict", "mixed"):
        result = model.predict(source=ultralytics_input(x), verbose=verbose)[0]  # RGB arrays -> BGR
        record_yolo_speed([result])
    return yolo_result_to_scores(result, num_classes=num_classes, aggregate=aggregate)


def record_yolo_speed(results):
    """Ultralytics' own per-image times (ms): letterbox/to-tensor, network forward, NMS."""
    timer = xai_timing.current()
    timer.count("model_images", len(results))
    timer.count("model_calls")
    for part, kind, label in [("preprocess", "cpu", "preprocess (CPU)"), ("inference", "gpu", "inference (GPU)"),
                              ("postprocess", "cpu", "postprocess NMS (CPU)")]:
        timer.add(label, sum((getattr(r, "speed", None) or {}).get(part) or 0.0 for r in results) / 1000, kind)


def predict_yolo_batch(model: YOLO, images, num_classes: int | None = None, verbose: bool = False, aggregate: str = "sum"):
    num_classes = yolo_class_count(model) if num_classes is None else num_classes
    images = list(images)
    if not images:
        return np.empty((0, num_classes))
    timer = xai_timing.current()
    with timer.step("yolo.predict", "mixed"):
        results = model.predict(source=ultralytics_input(images), verbose=verbose, batch=len(images))  # RGB -> BGR
        record_yolo_speed(results)
    with timer.step("yolo.scores", "cpu"):
        return np.stack(
            [yolo_result_to_scores(result, num_classes=num_classes, aggregate=aggregate) for result in results],
            axis=0,
        )


def make_predict_yolo_masked(model: YOLO, image_to_explain, background_image_set, aggregate: str = "sum"):
    num_classes = yolo_class_count(model)

    def predict_yolo_masked(masks, verbose: bool = False):
        timer = xai_timing.current()
        timer.begin("compose_masked_images", "cpu")
        timer.count("coalitions", len(masks))
        masked_images = []
        mask_indexes = []
        for mask_index, mask in enumerate(masks):
            if len(mask.shape) == 2:
                mask3 = np.stack([mask, mask, mask], axis=2)
            else:
                mask3 = mask.copy()
            for repl in background_image_set:
                masked_image = np.where(mask3, image_to_explain, repl)
                masked_images.append(masked_image)
                mask_indexes.append(mask_index)
        timer.end()

        batch_preds = predict_yolo_batch(model, masked_images, num_classes=num_classes, verbose=verbose, aggregate=aggregate)
        preds = np.zeros((len(masks), batch_preds.shape[1]))
        counts = np.zeros(len(masks))
        for mask_index, pred in zip(mask_indexes, batch_preds):
            preds[mask_index] += pred
            counts[mask_index] += 1
        return preds / counts[:, None]

    return predict_yolo_masked


def load_image_to_explain(image_id: str, image_dir: str, model: YOLO, class_names, device, bg_type: str, aggregate: str):
    image_path = Path(image_dir) / f"{image_id}.jpg"
    image, image_tensor, background_image_set, background_tensors = load_image(image_path, device=device, bg_type=bg_type)
    num_classes = yolo_class_count(model)
    predicted_fS = predict_yolo(model, image, num_classes=num_classes, aggregate=aggregate)
    sorted_classes = np.flip(np.argsort(predicted_fS))
    sorted_probs = predicted_fS[sorted_classes]
    predicted_cls = int(sorted_classes[0])
    predicted_f0 = predict_yolo_batch(model, background_image_set, num_classes=num_classes, aggregate=aggregate)
    predicted_f0 = np.mean(predicted_f0, axis=0)
    return {
        "fname": image_id,
        "image_to_explain": image,
        "image_to_explain_tensor": image_tensor,
        "background_image_set": background_image_set,
        "background_tensors": background_tensors,
        "predicted_fS": predicted_fS,
        "sorted_classes": sorted_classes,
        "sorted_probs": sorted_probs,
        "predicted_cls": predicted_cls,
        "fixed_category": class_names[predicted_cls],
        "f_S": float(predicted_fS[predicted_cls]),
        "predicted_f0": predicted_f0,
        "f_0": float(predicted_f0[predicted_cls]),
    }


def image_has_segmentation(coco: COCO, image_no: int) -> bool:
    image_info = coco.loadImgs(image_no)[0]
    ann_ids = coco.getAnnIds(imgIds=image_info["id"])
    annotations = coco.loadAnns(ann_ids)
    return any("segmentation" in ann for ann in annotations)


def load_class_ground_truth(coco, image_no, class_name, image_shape):
    """Match by category name: YOLO class indices are not COCO category IDs."""
    import numpy as np
    normalize = lambda name: " ".join(str(name).lower().replace("_", " ").split())
    aliases = {"sofa": "couch", "tvmonitor": "tv", "diningtable": "dining table",
               "pottedplant": "potted plant", "motorbike": "motorcycle", "aeroplane": "airplane"}
    name = aliases.get(normalize(class_name), normalize(class_name))
    category_ids = [int(category['id']) for category in coco.loadCats(coco.getCatIds())
                    if normalize(category['name']) == name]
    mask = np.zeros(image_shape[:2], dtype=bool)
    annotation_ids = []
    if category_ids:
        annotations = coco.loadAnns(coco.getAnnIds(imgIds=[int(image_no)], catIds=category_ids))
        for annotation in annotations:
            if not annotation.get('segmentation'):
                continue
            instance = np.asarray(coco.annToMask(annotation), dtype=bool)
            if instance.shape != mask.shape:
                raise ValueError(f'Ground-truth shape {instance.shape} differs from image {mask.shape}')
            mask |= instance
            annotation_ids.append(int(annotation['id']))
    return {'class_name': str(class_name), 'category_ids': category_ids,
            'annotation_ids': annotation_ids, 'instance_count': len(annotation_ids),
            'foreground_pixels': int(mask.sum()),
            'status': ('matched' if annotation_ids else 'no matching segmentation')
                      if category_ids else 'class not in COCO categories', 'mask': mask}


def save_ground_truth(ground_truth, image, folder, image_no, preview=True):
    import numpy as np
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    mask_path = folder / f'{image_no}_gt.npy'
    preview_path = folder / f'{image_no}_gt.png' if preview else None
    np.save(mask_path, ground_truth['mask'], allow_pickle=False)
    if preview:
        save_ground_truth_figure(ground_truth, image, preview_path)
    summary = {key: value for key, value in ground_truth.items() if key != 'mask'}
    summary.update(mask_path=str(mask_path), preview_path=str(preview_path) if preview_path else None)
    (folder / f'{image_no}_gt.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def save_ground_truth_figure(ground_truth, image, preview_path):
    import numpy as np
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    try:
        axes[0].imshow(ground_truth['mask'], cmap='gray', vmin=0, vmax=1)
        axes[0].set_title(f"GT: {ground_truth['class_name']}")
        axes[1].imshow(image)
        overlay = np.zeros((*ground_truth['mask'].shape, 4))
        overlay[ground_truth['mask']] = [0, 1, 0, .45]
        axes[1].imshow(overlay)
        axes[1].set_title(f"{ground_truth['instance_count']} instances; {ground_truth['status']}")
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(preview_path, dpi=140)
    finally:
        plt.close(fig)


def collect_image_ids(masks_base_path: Path) -> list[str]:
    image_ids = []
    for path in masks_base_path.glob("*"):
        if path.suffix not in {".npy", ".json"}:
            continue
        image_id = path.name.split("_", 1)[0]
        if image_id.isdigit():
            image_ids.append(image_id)
    return sorted(set(normalize_image_id(image_id) for image_id in image_ids))


def build_partition_summary(image_ids, masks_base_path: Path, path_results: Path, uts2):
    rows = []
    for image_id in image_ids:
        partition_results = uts2.load_json_partitions(str(masks_base_path), image_id, verbose=False)
        if not partition_results:
            continue
        rows.append(
            {
                "image_id": normalize_image_id(partition_results.get("name", image_id).split(".")[0]),
                "n_sam_masks": partition_results.get("n_sam_masks", partition_results.get("n_masks", 0)),
                "n_coverage_masks": partition_results.get("n_coverage_masks", 0),
                "n_refined_instances": partition_results.get("n_refined_instances", 0),
                "n_unique_filler": partition_results.get("n_unique_filler", 0),
                "total_time_sec": partition_results.get("total_time_sec", 0.0),
                "time_sam": partition_results.get("time_sam", 0.0),
                "time_coverage": partition_results.get("time_coverage", 0.0),
                "time_SAM_c": partition_results.get("time_compact", 0.0),
                "time_filler": partition_results.get("time_filler", 0.0),
                "time_refined": partition_results.get("time_refined", 0.0),
                "steps": partition_results.get("steps", 0),
                "non_zero_px": partition_results.get("non_zero_px", 0),
                "total_px": partition_results.get("total_px", 0),
                "coverage": partition_results.get("coverage", 0.0),
            }
        )
    df = pd.DataFrame(rows)
    out_path = path_results / "partition_summary.csv"
    df.to_csv(out_path, index=False)
    print(f"Partition summary saved to: {out_path}")
    return df


def save_current_auc_table(auc_table_rows: list[dict], path_results: Path) -> tuple[Path, pd.DataFrame]:
    auc_all_df = pd.DataFrame(auc_table_rows)
    current_run_path = path_results / "auc_results_all_images_current_run.csv"
    tmp_path = current_run_path.with_name(current_run_path.name + ".tmp")
    auc_all_df.to_csv(tmp_path, index=False)
    tmp_path.replace(current_run_path)
    return current_run_path, auc_all_df


def latest_matching_file(folder: Path, pattern: str) -> Path | None:
    matches = list(folder.glob(pattern))
    if not matches:
        return None
    return max(matches, key=lambda path: path.stat().st_mtime)


def retire_old_yolo_results(*folders: Path) -> int:
    """Stop results made with swapped YOLO channels from being resumed.

    A folder is current when its yolo_input.json holds YOLO_INPUT_VERSION. Otherwise its AUC tables are
    renamed to *.v1_swapped_channels.csv (kept for reference, never read again), so every image is
    recomputed, and the marker is written. Renaming comes first, so an interruption cannot resurrect them.
    """
    retired = 0
    for folder in folders:
        marker = folder / "yolo_input.json"
        try:
            if json.loads(marker.read_text()).get("yolo_input_version") == YOLO_INPUT_VERSION:
                continue
        except (OSError, ValueError, AttributeError):
            pass
        if folder.is_dir():
            for table in folder.glob("auc_results_all_images_*.csv"):
                table.replace(table.with_name(table.stem + ".v1_swapped_channels.csv"))
                retired += 1
        folder.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"yolo_input_version": YOLO_INPUT_VERSION,
                                      "meaning": "RGB arrays converted to BGR before Ultralytics"}, indent=2) + "\n")
    if retired:
        print(f"YOLO: {retired} result table(s) made with swapped colour channels were set aside "
              "(*.v1_swapped_channels.csv); all images will be recomputed.", flush=True)
    return retired


def load_existing_auc_rows(path_results: Path) -> list[dict]:
    current_path = path_results / "auc_results_all_images_current_run.csv"
    final_path = latest_matching_file(path_results, "auc_results_all_images_*.csv")
    csv_path = current_path if current_path.exists() else final_path
    if csv_path is None or not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    if df.empty:
        return []
    print(f"Loaded existing AUC rows from: {csv_path}")
    return df.to_dict("records")


def image_rows_are_complete(auc_table_rows: list[dict], image_no: int, methods: list[str]) -> bool:
    if not auc_table_rows:
        return False
    rows = [row for row in auc_table_rows if int(row.get("image_no", -1)) == int(image_no)]
    if not rows:
        return False
    methods_present = {str(row.get("method")) for row in rows}
    required = set(methods)
    return required.issubset(methods_present)


def image_outputs_are_complete(path_results_img: Path, image_no: int, methods: list[str], args) -> bool:
    if not (path_results_img / f"{image_no}_predictions.json").exists():
        return False
    if getattr(args, 'explain_all', False):
        from all_methods import comparison_signature, with_gradients
        marker = path_results_img / f'{image_no}_all_complete.json'
        if not marker.is_file():
            return False
        # A marker written with the gradient methods also covers a run without them.
        variants = [args, *([] if getattr(args, 'gradient_based', False) else [with_gradients(args)])]
        accepted = {comparison_signature(variant, legacy) for variant in variants for legacy in (False, True)}
        try:
            saved = json.loads(marker.read_text())
            if saved.get('signature') not in accepted:
                return False
            if not all((path_results_img / name).is_file() for name in saved['artifacts']):
                return False
        except (ValueError, KeyError, TypeError):
            return False

    if getattr(args, 'show_gt', False) and not all(
            (path_results_img / f'{image_no}_gt{suffix}').is_file()
            for suffix in ['.npy', '.json', *(['.png'] if getattr(args, 'save_gt_png', False) else [])]):
        return False
    if not args.save_plots:
        return True
    if args.save_heatmaps:
        for method in methods:
            if not (path_results_img / f"{method}_{image_no}.png").exists():
                return False
    if args.heatmaps_only:
        return True
    expected_plots = [
        path_results_img / f"{image_no}_xai_results.png",
        path_results_img / f"auc_results_{image_no}.png",
        path_results_img / f"faithfulness_curves_{image_no}.png",
    ]
    return all(path.exists() for path in expected_plots)


def should_skip_image(path_results: Path, auc_table_rows: list[dict], image_no: int, methods: list[str], args) -> bool:
    if not args.resume:
        return False
    path_results_img = path_results / str(image_no)
    if getattr(args, 'explain_all', False):
        from all_methods import method_names
        methods = [name for name in method_names(args)
                   if name.startswith(('BPT-', 'BPT+SAM_c-', 'BPT+SAM_c@', 'SAM_c+KernelSHAP-', 'LIME-', 'Shap-AA-'))]
    return image_rows_are_complete(auc_table_rows, image_no, methods) and image_outputs_are_complete(path_results_img, image_no, methods, args)


def drop_image_auc_rows(auc_table_rows: list[dict], image_no: int) -> list[dict]:
    return [row for row in auc_table_rows if int(row.get("image_no", -1)) != int(image_no)]


def cumulative_partition_time_frame(partition_summary_df: pd.DataFrame) -> pd.DataFrame:
    if partition_summary_df.empty:
        return pd.DataFrame()

    df = partition_summary_df.copy()
    for col in ["time_sam", "time_coverage", "time_SAM_c", "time_filler", "time_refined", "time_refined_filled"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["partition_time_BPT"] = 0.0
    df["partition_time_sam"] = df["time_sam"]
    df["partition_time_coverage"] = df["time_sam"] + df["time_coverage"]
    df["partition_time_SAM_c"] = df["time_sam"] + df["time_SAM_c"]
    df["partition_time_SAM_c_kernelshap"] = df["partition_time_SAM_c"]
    df["partition_time_filled"] = df["time_sam"] + df["time_filler"]
    df["partition_time_refined"] = df["time_sam"] + df["time_refined"]
    df["partition_time_refined_filled"] = df["time_sam"] + df["time_refined_filled"]
    if "image_id" in df.columns:
        df["image_id_str"] = df["image_id"].apply(normalize_image_id)
    return df


def partition_time_values_by_method(partition_summary_df: pd.DataFrame, methods: list[str]) -> tuple[list[np.ndarray], list[str]]:
    df = cumulative_partition_time_frame(partition_summary_df)
    if df.empty:
        return [], []

    values, labels = [], []
    for method in methods:
        col = f"partition_time_{method}"
        if col in df.columns:
            values.append(df[col].dropna().astype(float).values)
            labels.append(method)
    return values, labels


def total_time_values_by_method(auc_all: pd.DataFrame, partition_summary_df: pd.DataFrame, methods: list[str]) -> tuple[list[np.ndarray], list[str]]:
    auc_df = auc_all.copy()
    if "image_id" not in auc_df.columns or "time_exp" not in auc_df.columns:
        return [], []

    auc_df["image_id_str"] = auc_df["image_id"].apply(normalize_image_id)
    partition_df = cumulative_partition_time_frame(partition_summary_df)
    if partition_df.empty or "image_id_str" not in partition_df.columns:
        partition_df = pd.DataFrame({"image_id_str": auc_df["image_id_str"].dropna().unique()})

    values, labels = [], []
    for method in methods:
        method_df = auc_df[auc_df["method"].astype(str) == method].copy()
        if method_df.empty:
            continue
        partition_col = f"partition_time_{method}"
        method_df["partition_time_sec"] = 0.0
        if partition_col in partition_df.columns:
            method_df = method_df.merge(partition_df[["image_id_str", partition_col]], on="image_id_str", how="left")
            method_df["partition_time_sec"] = pd.to_numeric(method_df[partition_col], errors="coerce").fillna(0.0)
        method_df["explanation_time_sec"] = pd.to_numeric(method_df["time_exp"], errors="coerce").fillna(0.0)
        values.append((method_df["partition_time_sec"] + method_df["explanation_time_sec"]).values)
        labels.append(method)
    return values, labels


def save_faithfulness_metric_boxplots(auc_all: pd.DataFrame, path_results: Path, max_evals: int, no_images: int) -> Path | None:
    methods = [method for method in METHOD_ORDER if method in set(auc_all["method"].dropna().astype(str))]
    if not methods:
        return None

    metric_groups = [
        ("Deletion / Drop", [("drop_at_10", True), ("drop_at_20", True), ("drop_at_30", True)]),
        ("Insertion", [("insert_at_10", True), ("insert_at_20", True), ("insert_at_30", True)]),
        ("Sufficiency", [("sufficiency_at_10", True), ("sufficiency_at_20", True), ("sufficiency_gap_at_10", False), ("sufficiency_gap_at_20", False)]),
        ("Comprehensiveness", [("comprehensiveness_at_10", True), ("comprehensiveness_at_20", True)]),
        ("Sensitivity / Stability", [("sensitivity_n_corr", True), ("stability_top10_jaccard", True)]),
    ]
    metric_titles = {
        "drop_at_10": "Drop@10%",
        "drop_at_20": "Drop@20%",
        "drop_at_30": "Drop@30%",
        "insert_at_10": "Insert@10%",
        "insert_at_20": "Insert@20%",
        "insert_at_30": "Insert@30%",
        "sufficiency_at_10": "Suff@10%",
        "sufficiency_at_20": "Suff@20%",
        "sufficiency_gap_at_10": "Suff gap@10%",
        "sufficiency_gap_at_20": "Suff gap@20%",
        "comprehensiveness_at_10": "Comp@10%",
        "comprehensiveness_at_20": "Comp@20%",
        "sensitivity_n_corr": "Sensitivity-n corr",
        "stability_top10_jaccard": "Top-10 stability",
    }
    available_groups = [
        (group_title, [(metric, higher) for metric, higher in metrics if metric in auc_all.columns])
        for group_title, metrics in metric_groups
    ]
    available_groups = [(title, metrics) for title, metrics in available_groups if metrics]
    if not available_groups:
        return None

    n_rows = len(available_groups)
    n_cols = max(len(metrics) for _, metrics in available_groups)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.8 * n_cols, 3.35 * n_rows), squeeze=False)

    for row_idx, (group_title, metrics) in enumerate(available_groups):
        for col_idx in range(n_cols):
            ax = axes[row_idx, col_idx]
            if col_idx >= len(metrics):
                ax.set_visible(False)
                continue
            metric, higher_is_better = metrics[col_idx]

            values, labels = [], []
            for method in methods:
                method_values = pd.to_numeric(
                    auc_all.loc[auc_all["method"].astype(str) == method, metric],
                    errors="coerce",
                ).dropna().values
                if len(method_values) > 0:
                    values.append(method_values)
                    labels.append(method)

            if values:
                medians = np.array([np.nanmedian(v) for v in values], dtype=float)
                best_idx = int(np.nanargmax(medians) if higher_is_better else np.nanargmin(medians))
                worst_idx = int(np.nanargmin(medians) if higher_is_better else np.nanargmax(medians))
                box = ax.boxplot(values, tick_labels=labels, showmeans=True, patch_artist=True)
                for idx, patch in enumerate(box["boxes"]):
                    if idx == best_idx:
                        patch.set_facecolor("#b7e4c7")
                        patch.set_edgecolor("#0b6b38")
                        patch.set_linewidth(2.4)
                    elif idx == worst_idx:
                        patch.set_facecolor("#ffc9c9")
                        patch.set_edgecolor("#9d0208")
                        patch.set_linewidth(2.4)
                    else:
                        patch.set_facecolor("#d7e8ff")
                        patch.set_edgecolor("#4a6fa5")
                        patch.set_alpha(0.8)
                ax.tick_params(axis="x", rotation=25)
                direction = "higher better" if higher_is_better else "lower better"
                ax.text(
                    0.02,
                    0.98,
                    f"Best: {labels[best_idx]}\nWorst: {labels[worst_idx]}",
                    ha="left",
                    va="top",
                    transform=ax.transAxes,
                    fontsize=8,
                    bbox=dict(facecolor="white", edgecolor="lightgrey", alpha=0.9),
                )
            else:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([])
                direction = ""
            ax.set_title(f"{metric_titles.get(metric, metric)}\n{direction}")
            ax.grid(axis="y", alpha=0.25)
            if col_idx == 0:
                ax.set_ylabel(group_title, fontsize=11, fontweight="bold")

    plt.suptitle(f"No-Ground-Truth Faithfulness Metrics Across {no_images} Images & Budget: {max_evals}", fontsize=16)
    plt.tight_layout()
    out_path = path_results / f"faithfulness_metric_boxplots_{max_evals}_{no_images}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved faithfulness metric box plots: {out_path}")
    return out_path


def aggregate_auc_outputs(auc_all_df: pd.DataFrame, partition_summary_df: pd.DataFrame, path_results: Path, max_evals: int):
    no_images = len(auc_all_df["image_no"].unique())
    auc_all = auc_all_df.copy()
    auc_all["method"] = pd.Categorical(auc_all["method"], categories=METHOD_ORDER, ordered=True)
    auc_all = auc_all.sort_values(["method", "image_no"]).reset_index(drop=True)
    agg_spec = {
        "images": ("image_no", "nunique"),
        "auc_ins_mean": ("auc_ins", "mean"),
        "auc_ins_std": ("auc_ins", "std"),
        "auc_ins_median": ("auc_ins", "median"),
        "auc_del_mean": ("auc_del", "mean"),
        "auc_del_std": ("auc_del", "std"),
        "auc_del_median": ("auc_del", "median"),
    }
    for metric in FAITHFULNESS_METRIC_COLUMNS:
        if metric in auc_all.columns:
            agg_spec[f"{metric}_mean"] = (metric, "mean")
            agg_spec[f"{metric}_std"] = (metric, "std")
            agg_spec[f"{metric}_median"] = (metric, "median")

    summary = (
        auc_all.groupby("method", observed=True)
        .agg(**agg_spec)
        .reset_index()
    )

    auc_all_path = path_results / f"auc_results_all_images_{max_evals}_{no_images}.csv"
    auc_summary_path = path_results / f"auc_results_summary_{max_evals}_{no_images}.csv"
    box_plot_path = path_results / f"auc_results_boxplots_{max_evals}_{no_images}.png"
    auc_all.to_csv(auc_all_path, index=False)
    summary.to_csv(auc_summary_path, index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=False)
    methods = [m for m in METHOD_ORDER if m in set(auc_all["method"].dropna().astype(str))]
    for ax, metric, title, ylabel in [
        (axes[0], "auc_ins", "$\\mathit{AUC}^{+}$ across images", "Higher is better"),
        (axes[1], "auc_del", "$\\mathit{AUC}^{-}$ across images", "Lower is better"),
    ]:
        values = [auc_all.loc[auc_all["method"].astype(str) == method, metric].dropna().values for method in methods]
        ax.boxplot(values, tick_labels=methods, showmeans=True, patch_artist=True)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", rotation=25)

    total_time_values, total_time_labels = total_time_values_by_method(auc_all, partition_summary_df, methods)
    if total_time_values:
        axes[2].boxplot(total_time_values, tick_labels=total_time_labels, showmeans=True, patch_artist=True)
    else:
        axes[2].text(0.5, 0.5, "No total time data", ha="center", va="center", transform=axes[2].transAxes)
        axes[2].set_xticks([])
    axes[2].set_title("Partition + explanation time")
    axes[2].set_ylabel("Seconds (lower is better)")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].tick_params(axis="x", rotation=25)

    plt.suptitle(f"Aggregate AUC and Total Time Across {no_images} Images & Budget: {max_evals}", fontsize=16)
    plt.tight_layout()
    plt.savefig(box_plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved aggregate AUC table: {auc_all_path}")
    print(f"Saved aggregate summary: {auc_summary_path}")
    print(f"Saved box plot: {box_plot_path}")
    save_faithfulness_metric_boxplots(auc_all, path_results, max_evals, no_images)
    return auc_all, summary


def save_time_comparison_outputs(auc_all_df: pd.DataFrame, partition_summary_df: pd.DataFrame, path_results: Path, max_evals: int):
    no_images = len(auc_all_df["image_no"].unique())
    time_plot_path = path_results / f"time_comparison_partition_explanation_{max_evals}_{no_images}.png"
    time_summary_path = path_results / f"time_comparison_summary_{max_evals}_{no_images}.csv"
    time_auc_df = auc_all_df.copy()
    time_auc_df["method"] = pd.Categorical(time_auc_df["method"], categories=METHOD_ORDER, ordered=True)
    time_auc_df = time_auc_df.sort_values(["method", "image_no"]).reset_index(drop=True)
    methods = [method for method in METHOD_ORDER if method in set(time_auc_df["method"].dropna().astype(str))]

    partition_values, partition_labels = partition_time_values_by_method(partition_summary_df, methods)
    exp_values = [
        time_auc_df.loc[time_auc_df["method"].astype(str) == method, "time_exp"].dropna().astype(float).values
        for method in methods
    ]
    eval_values = [
        time_auc_df.loc[time_auc_df["method"].astype(str) == method, "time_eval"].dropna().astype(float).values
        for method in methods
    ]

    partition_time_summary = pd.DataFrame(
        [
            {
                "time_name": label,
                "count": len(values),
                "mean": float(np.mean(values)) if len(values) else np.nan,
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
                "median": float(np.median(values)) if len(values) else np.nan,
                "min": float(np.min(values)) if len(values) else np.nan,
                "max": float(np.max(values)) if len(values) else np.nan,
            }
            for values, label in zip(partition_values, partition_labels)
        ]
    )
    partition_time_summary["group"] = "partition"
    explanation_time_summary = (
        time_auc_df.groupby("method", observed=True)
        .agg(
            images=("image_no", "nunique"),
            time_exp_mean=("time_exp", "mean"),
            time_exp_std=("time_exp", "std"),
            time_exp_median=("time_exp", "median"),
            time_eval_mean=("time_eval", "mean"),
            time_eval_std=("time_eval", "std"),
            time_eval_median=("time_eval", "median"),
        )
        .reset_index()
    )
    partition_time_summary.to_csv(time_summary_path.with_name(time_summary_path.stem + "_partition.csv"), index=False)
    explanation_time_summary.to_csv(time_summary_path.with_name(time_summary_path.stem + "_explanation.csv"), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4), sharey=False)
    if partition_values:
        axes[0].boxplot(partition_values, tick_labels=partition_labels, showmeans=True, patch_artist=True)
    else:
        axes[0].text(0.5, 0.5, "No partition time data", ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_xticks([])
    axes[0].set_title("Partition time including SAM base")
    axes[1].boxplot(exp_values, tick_labels=methods, showmeans=True, patch_artist=True)
    axes[1].set_title("Explanation compute time")
    axes[2].boxplot(eval_values, tick_labels=methods, showmeans=True, patch_artist=True)
    axes[2].set_title("AUC evaluation time")
    for ax in axes:
        ax.set_ylabel("Seconds (lower is better)")
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", rotation=25)
    plt.suptitle(f"Time Comparison Across {no_images} Images & Budget: {max_evals}", fontsize=16)
    plt.tight_layout()
    plt.savefig(time_plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved time comparison plot: {time_plot_path}")


def save_total_time_outputs(auc_all_df: pd.DataFrame, partition_summary_df: pd.DataFrame, path_results: Path, max_evals: int):
    no_images = len(auc_all_df["image_no"].unique())
    table_path = path_results / f"total_time_by_method_{max_evals}_{no_images}.csv"
    plot_path = path_results / f"total_time_by_method_{max_evals}_{no_images}.png"
    auc_df = auc_all_df.copy()
    auc_df["image_id_str"] = auc_df["image_id"].apply(normalize_image_id)
    partition_summary_df = cumulative_partition_time_frame(partition_summary_df)
    if "image_id_str" not in partition_summary_df.columns:
        partition_summary_df["image_id_str"] = []
    auc_df["method"] = pd.Categorical(auc_df["method"], categories=METHOD_ORDER, ordered=True)

    rows = []
    for method in METHOD_ORDER:
        method_df = auc_df[auc_df["method"].astype(str) == method].copy()
        if method_df.empty:
            continue
        partition_col = f"partition_time_{method}"
        method_df["partition_time_sec"] = 0.0
        if partition_col is not None and partition_col in partition_summary_df.columns:
            method_df = method_df.merge(partition_summary_df[["image_id_str", partition_col]], on="image_id_str", how="left")
            method_df["partition_time_sec"] = method_df[partition_col].fillna(0).astype(float)
        method_df["explanation_time_sec"] = method_df["time_exp"].fillna(0).astype(float)
        method_df["total_time_sec"] = method_df["partition_time_sec"] + method_df["explanation_time_sec"]
        rows.append(
            {
                "method": method,
                "images": method_df["image_id_str"].nunique(),
                "partition_time_mean": method_df["partition_time_sec"].mean(),
                "partition_time_sum": method_df["partition_time_sec"].sum(),
                "explanation_time_mean": method_df["explanation_time_sec"].mean(),
                "explanation_time_sum": method_df["explanation_time_sec"].sum(),
                "total_time_mean": method_df["total_time_sec"].mean(),
                "total_time_sum": method_df["total_time_sec"].sum(),
                "total_time_median": method_df["total_time_sec"].median(),
            }
        )

    total_time = pd.DataFrame(rows)
    total_time.to_csv(table_path, index=False)
    x = np.arange(len(total_time))
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    ax.bar(x, total_time["partition_time_sum"], label="Partition generation", color="dodgerblue", alpha=0.85)
    ax.bar(
        x,
        total_time["explanation_time_sum"],
        bottom=total_time["partition_time_sum"],
        label="Explanation",
        color="coral",
        alpha=0.85,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(total_time["method"].astype(str), rotation=25)
    ax.set_ylabel("Total seconds across images")
    ax.set_title("Total time by method: partition generation + explanation")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved total time table: {table_path}")
    print(f"Saved total time plot: {plot_path}")


def build_xai_results_webpage(xai_results_root: Path, evaluation_dir: Path | None = None):
    evaluation_dir = Path(evaluation_dir) if evaluation_dir is not None else xai_results_root
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    def escape(value):
        return html.escape(str(value))

    def fmt_float(value, digits=4):
        if value is None:
            return ""
        try:
            return f"{float(value):.{digits}f}"
        except (TypeError, ValueError):
            return escape(value)

    def rel_path(path):
        return escape(os.path.relpath(path, evaluation_dir).replace(os.sep, "/"))

    def image_tag(path, label):
        if path is not None and path.exists():
            return f'<img src="{rel_path(path)}" alt="{escape(label)}" loading="lazy">'
        missing = path.name if path is not None else "not found"
        return f'<div class="missing">Missing image<br>{escape(missing)}</div>'

    def latest_matching_file(folder, pattern):
        matches = sorted(folder.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
        return matches[0] if matches else None

    def fmt_table_value(value, column=None):
        if value is None or pd.isna(value):
            return ""
        if column in {"auc_ins", "auc_del", "f_S", "f_0"} or column in FAITHFULNESS_METRIC_COLUMNS:
            return fmt_float(value, 4)
        if column in {"time_exp", "time_eval"}:
            return fmt_float(value, 2)
        if column in {"image_no", "image_id"}:
            try:
                return str(int(value))
            except (TypeError, ValueError):
                return escape(value)
        return escape(value)

    def dataframe_to_html_table(df, columns=None):
        if df is None or df.empty:
            return '<p class="muted">No rows available.</p>'
        view = df.copy()
        if columns is not None:
            view = view[[col for col in columns if col in view.columns]]
        header = "".join(f"<th>{escape(col)}</th>" for col in view.columns)
        rows = []
        for _, row in view.iterrows():
            rows.append("<tr>" + "".join(f"<td>{fmt_table_value(row[col], col)}</td>" for col in view.columns) + "</tr>")
        return f'<table><thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table>'

    auc_all_path = latest_matching_file(evaluation_dir, "auc_results_all_images_*.csv")
    auc_summary_path = latest_matching_file(evaluation_dir, "auc_results_summary_*.csv")
    auc_boxplot_path = latest_matching_file(evaluation_dir, "auc_results_boxplots_*.png")
    faithfulness_boxplot_path = latest_matching_file(evaluation_dir, "faithfulness_metric_boxplots_*.png")
    auc_all_df = pd.read_csv(auc_all_path) if auc_all_path is not None else pd.DataFrame()
    auc_summary_df = pd.read_csv(auc_summary_path) if auc_summary_path is not None else pd.DataFrame()
    if not auc_all_df.empty:
        auc_all_df["image_id_str"] = auc_all_df["image_id"].apply(normalize_image_id)

    def auc_results_table(image_id):
        if auc_all_df.empty:
            return '<p class="muted">No aggregate AUC table found.</p>'
        sub = auc_all_df.loc[auc_all_df["image_id_str"] == image_id].copy()
        if sub.empty:
            return '<p class="muted">No AUC rows found for this image.</p>'
        sub["method"] = pd.Categorical(sub["method"], categories=METHOD_ORDER, ordered=True)
        sub = sub.sort_values("method")
        metric_columns = [col for col in FAITHFULNESS_METRIC_COLUMNS if col in sub.columns]
        return dataframe_to_html_table(sub, ["method", "auc_ins", "auc_del", *metric_columns, "time_exp", "time_eval"])

    def top_classes_table(top_classes):
        if not top_classes:
            return '<p class="muted">No top-k classes saved.</p>'
        rows = []
        for rank, item in enumerate(top_classes, start=1):
            rows.append(
                "<tr>"
                f"<td>{rank}</td>"
                f"<td>{escape(item.get('class_id', ''))}</td>"
                f"<td>{escape(item.get('class_name', ''))}</td>"
                f"<td>{fmt_float(item.get('confidence'), 4)}</td>"
                "</tr>"
            )
        return '<table><thead><tr><th>Rank</th><th>Class ID</th><th>Class</th><th>Confidence</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>"

    def speed_table(speed):
        if not isinstance(speed, dict) or not speed:
            return '<p class="muted">No speed values saved.</p>'
        rows = "".join(f"<tr><td>{escape(k)}</td><td>{fmt_float(v, 3)}</td></tr>" for k, v in speed.items())
        return "<table><thead><tr><th>Stage</th><th>ms</th></tr></thead><tbody>" + rows + "</tbody></table>"

    pred_paths = sorted(xai_results_root.glob("*/*_predictions.json"))
    if not pred_paths:
        fallback_root = xai_results_root.parent / "xai_results"
        image_dirs = sorted({path.parent for path in xai_results_root.glob("*/*_xai_results.png")})
        for image_dir in image_dirs:
            fallback_pred = next(iter(sorted((fallback_root / image_dir.name).glob("*_predictions.json"))), None)
            if fallback_pred is not None:
                pred_paths.append(fallback_pred)

    items = []
    for pred_path in pred_paths:
        image_dir = pred_path.parent
        pred = json.loads(pred_path.read_text())
        folder_id = image_dir.name
        image_id = normalize_image_id(pred.get("image_id", folder_id))
        result_image_dir = xai_results_root / folder_id
        if result_image_dir.exists():
            image_dir = result_image_dir
        xai_path = next(iter(sorted(image_dir.glob("*_xai_results.png"))), image_dir / f"{image_id}_xai_results.png")
        auc_path = next(iter(sorted(image_dir.glob("auc_results_*.png"))), image_dir / f"auc_results_{folder_id}.png")
        faithfulness_curves_path = next(iter(sorted(image_dir.glob("faithfulness_curves_*.png"))), image_dir / f"faithfulness_curves_{folder_id}.png")
        top_classes = pred.get("top_k_classes", []) or []
        top_class = top_classes[0] if top_classes else {}
        items.append(
            {
                "folder_id": folder_id,
                "image_id": image_id,
                "pred": pred,
                "xai_path": xai_path,
                "auc_path": auc_path,
                "faithfulness_curves_path": faithfulness_curves_path,
                "summary": {
                    "image_id": image_id,
                    "fixed_category": pred.get("fixed_category", ""),
                    "explained_class": pred.get("explained_class", ""),
                    "top_class": top_class.get("class_name", ""),
                    "top_confidence": top_class.get("confidence", None),
                    "f_S": pred.get("f_S", None),
                    "f_0": pred.get("f_0", None),
                    "has_segmentation": pred.get("has_segmentation", ""),
                },
            }
        )
    if not items:
        image_dirs = sorted({path.parent for path in xai_results_root.glob("*/*_xai_results.png")})
        for image_dir in image_dirs:
            folder_id = image_dir.name
            image_id = normalize_image_id(folder_id)
            items.append(
                {
                    "folder_id": folder_id,
                    "image_id": image_id,
                    "pred": {"image_id": image_id, "top_k_classes": []},
                    "xai_path": next(iter(sorted(image_dir.glob("*_xai_results.png"))), image_dir / f"{image_id}_xai_results.png"),
                    "auc_path": next(iter(sorted(image_dir.glob("auc_results_*.png"))), image_dir / f"auc_results_{folder_id}.png"),
                    "faithfulness_curves_path": next(iter(sorted(image_dir.glob("faithfulness_curves_*.png"))), image_dir / f"faithfulness_curves_{folder_id}.png"),
                    "summary": {
                        "image_id": image_id,
                        "fixed_category": "",
                        "explained_class": "",
                        "top_class": "",
                        "top_confidence": None,
                        "f_S": None,
                        "f_0": None,
                        "has_segmentation": "",
                    },
                }
            )
    if not items:
        raise FileNotFoundError(f"No per-image result images or *_predictions.json files found below: {xai_results_root}")

    auc_columns = [
        "image_no",
        "image_id",
        "fixed_category",
        "method",
        "auc_ins",
        "auc_del",
        *[col for col in FAITHFULNESS_METRIC_COLUMNS if col in auc_all_df.columns],
        "time_exp",
        "time_eval",
    ]
    auc_top_html = f"""
<section class="top-card">
  <h2>Aggregate AUC Results</h2>
  <p class="muted">AUC table: {escape(auc_all_path.name if auc_all_path is not None else 'not found')}</p>
  <p class="muted">AUC summary: {escape(auc_summary_path.name if auc_summary_path is not None else 'not found')}</p>
  <figure>
    <figcaption>Aggregate AUC box plot</figcaption>
    {image_tag(auc_boxplot_path, 'Aggregate AUC box plot')}
  </figure>
  <figure>
    <figcaption>No-ground-truth faithfulness metric box plots</figcaption>
    {image_tag(faithfulness_boxplot_path, 'Faithfulness metric box plots')}
  </figure>
  <h3>Aggregate Summary</h3>
  <div class="table-scroll small-scroll">{dataframe_to_html_table(auc_summary_df)}</div>
  <details class="auc-details">
    <summary>Full AUC Table</summary>
    <div class="table-scroll full-auc-table">{dataframe_to_html_table(auc_all_df, auc_columns)}</div>
  </details>
</section>"""

    overview_rows = []
    sections = []
    for item in items:
        pred = item["pred"]
        s = item["summary"]
        overview_rows.append(
            f'<tr data-image="{escape(item["image_id"])}" data-folder="{escape(item["folder_id"])}">'
            f'<td><a href="#{escape(item["image_id"])}">{escape(item["image_id"])}</a></td>'
            f'<td>{escape(s["fixed_category"])}</td>'
            f'<td>{escape(s["explained_class"])}</td>'
            f'<td>{escape(s["top_class"])}</td>'
            f'<td>{fmt_float(s["top_confidence"], 4)}</td>'
            f'<td>{fmt_float(s["f_S"], 4)}</td>'
            f'<td>{fmt_float(s["f_0"], 4)}</td>'
            f'<td>{escape(s["has_segmentation"])}</td>'
            "</tr>"
        )
        detail_rows = "".join(f"<tr><td>{escape(k)}</td><td>{escape(v)}</td></tr>" for k, v in s.items())
        sections.append(
            f"""
<section class="result-card" id="{escape(item['image_id'])}" data-image="{escape(item['image_id'])}" data-folder="{escape(item['folder_id'])}">
  <div class="section-title">
    <h2>Image {escape(item['image_id'])}</h2>
    <a href="#{escape(item['image_id'])}">#{escape(item['folder_id'])}</a>
  </div>
  <details class="prediction-details">
    <summary>Prediction details</summary>
    <div class="details-grid">
      <div><h3>Prediction Details</h3><table><tbody>{detail_rows}</tbody></table></div>
      <div><h3>Top-k Classes</h3>{top_classes_table(pred.get('top_k_classes', []))}</div>
      <div><h3>YOLO Speed</h3>{speed_table(pred.get('speed', {}))}</div>
    </div>
  </details>
  <details class="auc-details auc-image-table">
    <summary>AUC results for this image</summary>
    {auc_results_table(item['image_id'])}
  </details>
  <figure><figcaption>XAI results</figcaption>{image_tag(item['xai_path'], item['image_id'] + ' XAI results')}</figure>
  {('<figure style="overflow-x:auto"><figcaption>All-method comparison</figcaption>' + image_tag(item['xai_path'].parent / f"{item['folder_id']}_all_methods.png", 'All-method comparison') + '</figure>') if (item['xai_path'].parent / f"{item['folder_id']}_all_methods.png").is_file() else ''}
  {('<figure><figcaption>Ground truth for explained class</figcaption>' + image_tag(Path(pred['ground_truth']['preview_path']), 'Class ground truth') + '</figure>') if pred.get('ground_truth', {}).get('preview_path') else ''}
  <figure><figcaption>AUC curves</figcaption>{image_tag(item['auc_path'], item['image_id'] + ' AUC curves')}</figure>
  <figure><figcaption>Faithfulness curves</figcaption>{image_tag(item['faithfulness_curves_path'], item['image_id'] + ' Faithfulness curves')}</figure>
</section>"""
        )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>XAI Results Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; color: #1f2933; background: #f7f8fa; }}
  header {{ padding: 24px 32px; background: #111827; color: white; }}
  h1, h2, h3 {{ margin: 0; }}
  header p {{ margin: 8px 0 0; color: #cbd5e1; }}
  main {{ padding: 24px 32px 48px; }}
  .controls {{ margin: 18px 0; }}
  input {{ width: min(460px, 100%); padding: 10px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 14px; }}
  .overview-wrap {{ max-height: 420px; overflow: auto; border: 1px solid #e5e7eb; border-radius: 8px; background: white; }}
  .table-scroll {{ overflow: auto; border: 1px solid #e5e7eb; border-radius: 8px; background: white; margin: 10px 0 18px; }}
  .small-scroll {{ max-height: 260px; }}
  .full-auc-table {{ max-height: 520px; }}
  table {{ border-collapse: collapse; width: 100%; background: white; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #e5e7eb; text-align: left; font-size: 13px; vertical-align: top; }}
  th {{ background: #f1f5f9; position: sticky; top: 0; z-index: 1; }}
  a {{ color: #2563eb; text-decoration: none; }}
  .top-card, .result-card {{ margin-top: 24px; padding: 18px; background: white; border: 1px solid #e5e7eb; border-radius: 8px; }}
  .section-title {{ display: flex; align-items: baseline; justify-content: space-between; gap: 16px; margin-bottom: 14px; }}
  .prediction-details, .auc-details {{ margin-bottom: 16px; border: 1px solid #e5e7eb; border-radius: 8px; background: #fbfdff; }}
  .prediction-details summary, .auc-details summary {{ cursor: pointer; padding: 10px 12px; font-weight: 700; color: #334155; }}
  .details-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; padding: 0 12px 12px; }}
  .details-grid h3 {{ margin-bottom: 8px; font-size: 15px; }}
  .auc-details .table-scroll, .auc-image-table table {{ margin: 0 12px 12px; width: calc(100% - 24px); }}
  .top-card h3 {{ margin: 12px 0 8px; font-size: 15px; }}
  figure {{ margin: 0 0 16px; border: 1px solid #e5e7eb; border-radius: 8px; overflow: hidden; background: #fff; }}
  figcaption {{ padding: 8px 10px; font-weight: 700; background: #f8fafc; border-bottom: 1px solid #e5e7eb; }}
  img {{ display: block; width: 70%; height: auto; }}
  .missing {{ padding: 32px; text-align: center; color: #b91c1c; background: #fff1f2; }}
  .muted {{ color: #64748b; }}
</style>
</head>
<body>
<header><h1>XAI Results Report</h1><p>{len(items)} images from {escape(xai_results_root)}</p></header>
<main>
  <div class="controls"><input id="imageFilter" placeholder="Filter by image id, folder id, or class..." oninput="filterImages()"></div>
  {auc_top_html}
  <h2>All Images</h2>
  <div class="overview-wrap">
    <table>
      <thead><tr><th>Image</th><th>Fixed category</th><th>Explained class</th><th>Top class</th><th>Top confidence</th><th>f_S</th><th>f_0</th><th>Segmentation</th></tr></thead>
      <tbody>{"".join(overview_rows)}</tbody>
    </table>
  </div>
  {"".join(sections)}
</main>
<script>
function filterImages() {{
  const q = document.getElementById('imageFilter').value.trim().toLowerCase();
  document.querySelectorAll('[data-image]').forEach(el => {{
    const text = el.innerText.toLowerCase() + ' ' + el.dataset.image + ' ' + el.dataset.folder;
    el.style.display = text.includes(q) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    html_report_path = evaluation_dir / "xai_results_report.html"
    html_report_path.write_text(html_doc, encoding="utf-8")
    print(f"HTML report written to: {html_report_path}")
    return html_report_path



def prepare_inputs(project_root, config, args):
    data = config["data"]
    if data.get("input_format") == "directory" or data.get("name", "").replace("_", "").lower() != "mscoco":
        raise ValueError("OD_yolo currently requires MS-COCO images and COCO annotations")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    def rooted(value):
        path = Path(value).expanduser()
        return path if path.is_absolute() else project_root / path
    partition_dir = partition_path(config, project_root)
    if not partition_dir.is_dir():
        raise FileNotFoundError(f"Partition directory not found: {partition_dir}")
    import partition_files
    compact_stage = partition_files.configured_stage(data)  # data.compact_strategy (split in every config)
    image_dir = rooted(data["image_dir"])
    annotation_path = rooted(data["annotation_file"])
    annotation_images = {int(item["id"]): item for item in json.loads(annotation_path.read_text())["images"]}
    files = {path.name for path in partition_dir.iterdir() if path.is_file()}
    completed = {}
    for name in sorted(files):
        if not name.endswith("_results.json"):
            continue
        image_id = name.removesuffix("_results.json")
        if not image_id.isdigit():
            continue
        try:
            metadata = json.loads((partition_dir / name).read_text())
            stages = list(metadata.get("saved_partitions") or {}) or metadata.get("generation_settings", {}).get("save_partitions") or ["sam", "refined"]
            if not all(f"{image_id}_{stage}.npy" in files for stage in stages):
                continue
        except (ValueError, TypeError, AttributeError):
            continue
        normalized = normalize_image_id(image_id)
        if normalized != image_id:
            continue
        completed[image_id] = metadata
    ids = [normalize_image_id(value) for value in args.image_ids] if args.image_ids else sorted(completed)
    ids = list(dict.fromkeys(ids))
    if args.limit is not None:
        ids = ids[:args.limit]
    if not ids:
        raise ValueError("No completed COCO partition images found")
    for image_id in ids:
        if image_id not in completed:
            raise ValueError(f"{image_id}: incomplete or missing partition metadata/files")
        if int(image_id) not in annotation_images:
            raise ValueError(f"{image_id}: not found in COCO annotations")
        image_path = image_dir / f"{image_id}.jpg"
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
    available = []
    compact_ids = partition_files.stage_files(partition_dir, compact_stage, files)
    for method in SUPPORTED_METHODS:
        if method == "BPT" or all(image_id in compact_ids and
                (not completed[image_id].get("saved_partitions") or
                 set(partition_files.alternatives(compact_stage)) & set(completed[image_id]["saved_partitions"]))
                for image_id in ids):
            available.append(method)
    requested = args.methods if args.methods is not None else SUPPORTED_METHODS
    if not isinstance(requested, list) or not requested or any(method not in SUPPORTED_METHODS for method in requested):
        raise ValueError("Supported methods: BPT, SAM_c, SAM_c_kernelshap")
    methods = list(dict.fromkeys(requested))
    missing = [method for method in methods if method not in available]
    if missing:
        raise ValueError(f"Requested methods are not saved for every selected image: {missing}; "
                         f"both SAM_c methods require existing <image_id>_{compact_stage}.npy "
                         "(or, for greedy, the legacy <image_id>_compact.npy) as SAM_c input")
    if args.output_dir:
        output_root = rooted(args.output_dir)
    else:
        import results_layout
        # results/explanations/MSCOCO/YOLO/<partitions>/...; a run of the old OD_yolo/ layout moves there.
        label = partition_files.run_label(data["mask_dir_final"], partition_files.tag_of(compact_stage))
        explanations = output_path(config, "explanations", project_root)
        results_layout.move_run_label(explanations, output_path(config, "evaluations", project_root),
                                      "OD_yolo", label, args.model, dry_run=getattr(args, "dry_run", False))
        output_root = results_layout.model_root(explanations, "OD_yolo", args.model) / label
    auc_folder = f"_auc_{args.auc_bg_type}" if args.auc_bg_type not in {None, args.bg_type} else ""
    output_root = output_root / f"bg_{args.bg_type}{auc_folder}_B{args.max_evals}{guide_options.folder_suffix(args)}"
    return {"partition_dir": partition_dir, "image_dir": image_dir, "compact_stage": compact_stage,
            "partition_label": partition_files.run_label(partition_dir.name, partition_files.tag_of(compact_stage)),
            "annotation_file": annotation_path, "image_ids": ids,
            "methods": methods, "method_labels": {method: METHOD_LABELS[method] for method in methods},
            "output_root": output_root,
            "evaluation_root": evaluation_path(config, output_root, project_root)}


def run(args):
    from all_methods import apply_budget_selection
    apply_budget_selection(args, 'OD_yolo')
    args.yolo_input_version = YOLO_INPUT_VERSION  # Part of the all-method signature: old markers don't match.
    run_started = time.perf_counter()
    if getattr(args, "explain_all", False):
        from all_methods import validate
        validate(args)
    global METHOD_ORDER
    project_root = find_project_root()
    config = load_config(project_root, args.config)
    import partition_files
    print(partition_files.apply_partition_choice(config, getattr(args, "partition_sam", None),
                                                 getattr(args, "partition_folder", None),
                                                 getattr(args, "partition_strategy", None)), flush=True)
    inputs = prepare_inputs(project_root, config, args)
    if args.explain_all:
        from all_methods import method_names
        inputs["methods"] = method_names(args)
        inputs["method_labels"] = {method: method for method in inputs["methods"]}
    METHOD_ORDER = inputs["methods"]
    print(json.dumps({key: value for key, value in inputs.items()}, indent=2, default=str))
    if args.dry_run:
        return inputs
    print(f"AUC: {args.auc_num_samples} requested points per curve" if args.compute_auc else "AUC: disabled")
    load_runtime_dependencies()
    scripts_dir = project_root / "src" / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import utils_sam as uts
    import utils_sam_2 as uts2
    import utils_xai as utx

    if args.output_dir:
        config.setdefault("output", {})
        config["output"]["explanations"] = str(Path(args.output_dir).expanduser())
    kernel_shap_samples = args.kernel_shap_samples or args.max_evals
    kernel_shap_batch_size = args.kernel_shap_batch_size or args.eval_batch_size

    device = select_device(args.device or config.get("device", "auto"))
    checkpoint_dir = resolve_checkpoint_dir(project_root, args.checkpoint_dir)
    yolo_source = resolve_yolo_source(project_root, args.model, args.weights, checkpoint_dir=str(checkpoint_dir))
    model_started = time.perf_counter()
    model = YOLO(yolo_source)
    model_load_sec = time.perf_counter() - model_started
    class_names = model.names
    print(f"Project root: {project_root}")
    print(f"Device: {device}")
    print(f"YOLO model: {args.model}")
    print(f"YOLO source: {yolo_source}")
    print(f"YOLO checkpoint dir: {checkpoint_dir}")
    print(f"YOLO classes: {yolo_class_count(model)}")
    print(f"shap_bpt version: {shap_bpt.__version__}")
    resource_logging = args.verbose_level in {"medium", "high"}
    if resource_logging:
        print(
            "Run settings: "
            f"max_evals={args.max_evals}, "
            f"explain_batch_size={args.eval_batch_size}, "
            f"auc_eval_batch_size={args.auc_batch_size}, "
            f"kernel_shap_samples={kernel_shap_samples}, "
            f"kernel_shap_batch_size={kernel_shap_batch_size}, "
            f"methods={','.join(METHOD_ORDER)}, "
            f"num_explained_classes={args.num_explained_classes}, "
            f"class_aggregation={args.class_aggregation}, "
            f"bg_type={args.bg_type}, "
            f"verbose_k={args.verbose_k}"
        )
        describe_compute_resources(device)

    masks_base_path = inputs["partition_dir"]
    image_dir = str(inputs["image_dir"])
    exp_no = infer_experiment_no("yolov11", args.bg_type, args.exp_no, max_evals=args.max_evals, include_budget=args.budget_suffix)
    path_results = inputs["output_root"]
    path_results.mkdir(parents=True, exist_ok=True)
    path_evaluations = evaluation_path(config, path_results, project_root)
    path_evaluations.mkdir(parents=True, exist_ok=True)
    print(f"Evaluations: {path_evaluations}")
    save_run_info(
        path_results,
        {
            "exp_no": exp_no,
            "model_group": "yolov11",
            "model": args.model,
            "model_source": yolo_source,
            "num_model_classes": yolo_class_count(model),
            "background_replacement_values": args.bg_type,
            "auc_background": args.auc_bg_type or args.bg_type,
            "background_details": BACKGROUND_REPLACEMENT_DETAILS.get(args.bg_type, "-"),
            "budget_index": budget_exp_index(args.max_evals) if args.budget_suffix else None,
            "budget_details": BUDGET_EXP_DETAILS.get(args.max_evals, "Custom explanation budget"),
            "class_aggregation": args.class_aggregation,
            "max_evals": args.max_evals,
            "eval_batch_size": args.eval_batch_size,
            "auc_batch_size": args.auc_batch_size,
            "auc_num_samples": args.auc_num_samples,
            "kernel_shap_samples": kernel_shap_samples,
            "kernel_shap_batch_size": kernel_shap_batch_size,
            "num_explained_classes": args.num_explained_classes,
            "methods": METHOD_ORDER,
            "image_ids": inputs["image_ids"],
            "show_gt": args.show_gt,
            "method_labels": {method: METHOD_LABELS.get(method, method) for method in METHOD_ORDER},
            "config": args.config,
            "masks_base_path": str(masks_base_path),
            "image_dir": str(image_dir),
            "results_dir": str(path_results),
            "evaluations_dir": str(path_evaluations),
        },
    )
    coco = COCO(str(inputs["annotation_file"]))

    image_ids = inputs["image_ids"]
    print(f"Images to process: {len(image_ids)}")
    print(f"Masks: {masks_base_path}")
    print(f"Results: {path_results}")

    partition_summary_df = build_partition_summary(image_ids, masks_base_path, path_results, uts2)
    partition_summary_df.to_csv(path_evaluations / "partition_summary.csv", index=False)

    failures = []
    retire_old_yolo_results(path_results, path_evaluations)
    auc_table_rows = load_existing_auc_rows(path_results) if args.resume else []
    skipped_images = 0
    top_classes_n = 5
    iteration_durations = []
    image_timings = []
    method_progress = args.verbose_level in {"medium", "high"}
    for iteration_index, image_id in enumerate(tqdm(image_ids, desc="Full image-set XAI", position=0, dynamic_ncols=True), start=1):
        iteration_start = time.time()
        image_started = time.perf_counter()
        first_iteration_breakdown = {
            "load_image_and_target": 0.0,
            "segmentation_lookup": 0.0,
            "yolo_predict": 0.0,
            "save_predictions": 0.0,
            "load_partition_json": 0.0,
            "load_partitions": 0.0,
            "build_bpt": 0.0,
            "explanation": 0.0,
            "single_attribution_plots": 0.0,
            "xai_grid_plot": 0.0,
            "auc_compute": 0.0,
            "auc_plot": 0.0,
        }
        first_iteration_method_times = {}
        if resource_logging:
            reset_iteration_resource_counters(device)
        image_no = int(image_id)
        timer = xai_timing.start(image_id)
        image_was_skipped = False
        try:
            if should_skip_image(path_results, auc_table_rows, image_no, METHOD_ORDER, args):
                image_was_skipped = True
                skipped_images += 1
                if resource_logging and (iteration_index == 1 or (args.verbose_k > 0 and iteration_index % args.verbose_k == 0)):
                    tqdm.write(f"SKIP {image_id}: complete per-image outputs and CSV rows already exist.")
                continue
            auc_table_rows = drop_image_auc_rows(auc_table_rows, image_no)
            if args.verbose:
                print("=" * 100)
                print(f"Image: {image_id}")
            timing_start = time.time()
            timer.begin("load_image_target_baselines", "mixed")
            input_data = load_image_to_explain(
                image_id,
                image_dir,
                model=model,
                class_names=class_names,
                device=device,
                bg_type=args.bg_type,
                aggregate=args.class_aggregation,
            )
            first_iteration_breakdown["load_image_and_target"] += time.time() - timing_start
            timer.end()
            fixed_category = input_data["fixed_category"]
            timing_start = time.time()
            has_segmentation = image_has_segmentation(coco, image_no)
            first_iteration_breakdown["segmentation_lookup"] += time.time() - timing_start
            timing_start = time.time()
            timer.begin("target_prediction", "mixed")
            results = model.predict(ultralytics_input(input_data["image_to_explain"]), verbose=False)
            record_yolo_speed(results)
            timer.end()
            first_iteration_breakdown["yolo_predict"] += time.time() - timing_start
            top_k_classes = utx.get_top_k_classes(results, model.names, k=top_classes_n)
            path_results_img = path_results / str(image_no)
            path_results_img.mkdir(parents=True, exist_ok=True)
            if getattr(args, 'explain_all', False):
                (path_results_img / f'{image_no}_all_complete.json').unlink(missing_ok=True)

            timer.begin("explainer_init_f_S_f_0", "mixed")
            predict_masked = make_predict_yolo_masked(
                model,
                input_data["image_to_explain"],
                input_data["background_image_set"],
                aggregate=args.class_aggregation,
            )
            gpu_pipeline = None
            if args.gpu_pipeline:
                import yolo_gpu
                gpu_pipeline, message = yolo_gpu.build(model, input_data["image_to_explain"],
                                                       input_data["background_image_set"], predict_masked,
                                                       aggregate=args.class_aggregation)
                tqdm.write(f"{image_id}: {message}")
                if gpu_pipeline is not None:
                    predict_masked = gpu_pipeline.predict
            explainer = shap_bpt.Explainer(
                predict_masked,
                input_data["image_to_explain"],
                num_explained_classes=args.num_explained_classes,
                verbose=args.verbose_level == "high",
            )
            predicted_cls = int(explainer.output_indexes[0])
            timer.end()
            f_S = float(explainer.base_nuN[0])
            f_0 = float(explainer.base_nu0[0])
            auc_predict, auc_f_S, auc_f_0 = predict_masked, f_S, f_0
            if args.auc_bg_type not in {None, args.bg_type}:
                auc_backgrounds = load_image(Path(inputs["image_dir"]) / f"{input_data['fname']}.jpg", device=device,
                                             bg_type=args.auc_bg_type)[2]
                auc_predict = make_predict_yolo_masked(model, input_data["image_to_explain"], auc_backgrounds,
                                                       aggregate=args.class_aggregation)
                if gpu_pipeline is not None:
                    auc_pipeline, _ = yolo_gpu.build(model, input_data["image_to_explain"], auc_backgrounds,
                                                     auc_predict, aggregate=args.class_aggregation)
                    auc_predict = auc_pipeline.predict if auc_pipeline is not None else auc_predict
                keep_all = np.ones(input_data["image_to_explain"].shape[:2], dtype=bool)
                auc_f_S, auc_f_0 = (float(score) for score in auc_predict(np.stack([keep_all, ~keep_all]))[:, predicted_cls])
            input_data["explained_class"] = class_names[predicted_cls]
            if args.show_gt:
                timer.begin("ground_truth", "io")
                ground_truth = load_class_ground_truth(
                    coco, image_no, input_data['explained_class'], input_data['image_to_explain'].shape)
                summary = save_ground_truth(ground_truth, input_data['image_to_explain'], path_results_img, image_no,
                                            preview=args.save_gt_png)
                input_data['ground_truth'] = {**ground_truth, **summary}
                timer.end()
            input_data["f_S"] = f_S
            input_data["f_0"] = f_0
            timing_start = time.time()
            timer.begin("save_predictions", "io")
            utx.save_yolo_predictions(
                results,
                input_data,
                config,
                has_segmentation,
                top_k_classes,
                output_json=path_results_img / f"{image_no}_predictions.json",
            )
            first_iteration_breakdown["save_predictions"] += time.time() - timing_start
            timer.end()

            partitions, partition_capped, shap_values, auc_records = {}, {}, {}, []
            comparison_tree, bpt_labels = None, None
            timing_start = time.time()
            with timer.step("load_partition_metadata", "io"):
                partition_results = uts2.load_json_partitions(str(masks_base_path), image_id, verbose=False)
            first_iteration_breakdown["load_partition_json"] += time.time() - timing_start
            methods_iter = tqdm(
                [] if args.explain_all else METHOD_ORDER,
                desc=f"{image_id} methods",
                leave=False,
                position=1,
                dynamic_ncols=True,
                disable=not method_progress,
            )
            for method in methods_iter:
                if method_progress:
                    methods_iter.set_postfix_str(method)
                if method == "BPT":
                    with timer.step("build_bpt", "cpu"):
                        bptree = shap_bpt.build_bpt_from_image(input_data["image_to_explain"])
                    comparison_tree = bptree
                    from experiment_common import bpt_partition_labels
                    _, sam_labels = uts2.load_refine_partitions(
                        input_data["image_to_explain"], str(masks_base_path), image_id,
                        partition_type=inputs.get("compact_stage", "compact"),
                        max_labels=guide_options.max_labels(args))
                    bpt_labels = bpt_partition_labels(
                        bptree, len(np.unique(sam_labels)), input_data["image_to_explain"].shape[:2])
                else:
                    timing_start = time.time()
                    timer.begin("load_partitions", "io")
                    partition_type = inputs.get("compact_stage") or partition_type_for_method(method)
                    partitions[method], partition_capped[method] = uts2.load_refine_partitions(
                        input_data["image_to_explain"], str(masks_base_path), image_id, partition_type=partition_type,
                        max_labels=guide_options.max_labels(args))
                    first_iteration_breakdown["load_partitions"] += time.time() - timing_start
                    timer.end()
                    if method == "SAM_c_kernelshap":
                        bptree = None
                    else:
                        timing_start = time.time()
                        with timer.step("build_bpt_guided", "cpu"):
                            bptree = shap_bpt.build_bpt_from_image(input_data["image_to_explain"], prebuilt_partitions=partition_capped[method],
                                                                   **guide_options.tree_kwargs(args))
                        first_iteration_breakdown["build_bpt"] += time.time() - timing_start

                start = time.time()
                timer.begin(f"method:{method}", "mixed")
                if method == "SAM_c_kernelshap":
                    shap_values[method] = utx.kernel_shap_partition_regions(
                        predict_masked,
                        partition_capped[method],
                        predicted_cls,
                        n_samples=kernel_shap_samples,
                        batch_size=kernel_shap_batch_size,
                        seed=0,
                    )
                else:
                    shap_values[method] = explainer.explain_instance(
                        args.max_evals,
                        bpt=bptree,
                        method="BPT",
                        batch_size=args.eval_batch_size,
                    )
                time_exp = time.time() - start
                timer.end()
                first_iteration_breakdown["explanation"] += time_exp
                first_iteration_method_times[method] = time_exp
                if method_progress:
                    methods_iter.set_postfix_str(f"{method}, exp={format_duration(time_exp)}")
                if args.verbose_level == "high":
                    print(f"{method}: Shapley sum={np.sum(shap_values[method][0])}")

                if args.save_plots and args.save_heatmaps:
                    timing_start = time.time()
                    timer.begin("plots.single_maps", "cpu")
                    utx.plot_single_attributions(
                        shap_values[method],
                        str(path_results_img),
                        f"{method}_{image_no}.png",
                        notebook_style=True,
                        save_plot=True,
                        destroy_fig=True,
                    )
                    first_iteration_breakdown["single_attribution_plots"] += time.time() - timing_start
                    timer.end()

                partition_time_col = PARTITION_TIME_BY_METHOD.get(method)
                auc_records.append(
                    {
                        "label": method,
                        "shap_values": shap_values[method][0],
                        "time_partition": partition_results.get(partition_time_col) if partition_time_col else None,
                        "time_exp": time_exp,
                    }
                )

            comparison_status = {method: {'status': 'complete'} for method in shap_values}
            if getattr(args, 'explain_all', False):
                from types import SimpleNamespace
                from all_methods import compute_extra, best_iou
                from experiment_common import bpt_partition_labels
                from experiment_common import write_json
                comparison_args = SimpleNamespace(**vars(args))
                comparison_args.model_batch_size = args.eval_batch_size
                scoring_adapter = SimpleNamespace(predict_batch=lambda images: predict_yolo_batch(
                    model, images, num_classes=yolo_class_count(model), aggregate=args.class_aggregation))
                if gpu_pipeline is not None:
                    scoring_adapter.predict_batch = gpu_pipeline.predict_images  # LIME
                with timer.step("load_partitions", "io"):
                    _, sam_labels = uts2.load_refine_partitions(
                        input_data['image_to_explain'], str(masks_base_path), image_id,
                        partition_type=inputs.get("compact_stage", "compact"),
                        max_labels=guide_options.max_labels(args))
                partition_capped['SAM_c'] = sam_labels
                if comparison_tree is None:
                    with timer.step("build_bpt", "cpu"):
                        comparison_tree = shap_bpt.build_bpt_from_image(input_data['image_to_explain'])
                with timer.step("bpt_labels_for_plots", "cpu"):
                    bpt_labels = bpt_partition_labels(comparison_tree, len(np.unique(sam_labels)),
                                                     input_data['image_to_explain'].shape[:2])
                with timer.step("explainer_init_f_S_f_0", "mixed"):
                    comparison_explainer = shap_bpt.Explainer(
                        predict_masked, input_data['image_to_explain'], num_explained_classes=None,
                        explained_class_ids=[predicted_cls], verbose=False)
                for method, values, info, elapsed in compute_extra(
                        SimpleNamespace(shap_bpt=shap_bpt, utx=utx), comparison_args, scoring_adapter, input_data['image_to_explain'],
                        input_data['background_image_set'], comparison_explainer, comparison_tree, predicted_cls,
                        labels=sam_labels, predict=predict_masked, dataset_name='MS_COCO'):
                    comparison_status[method] = info
                    if values is None:
                        print(f'{method}: {info["status"]}: {info.get("reason", "")}')
                        continue
                    shap_values[method] = values
                    auc_records.append({'label': method, 'shap_values': values[0],
                                        'time_partition': None, 'time_exp': elapsed})
                    if args.save_plots and args.save_heatmaps:
                        with timer.step("plots.single_maps", "cpu"):
                            utx.plot_single_attributions(values, str(path_results_img), f'{method}_{image_no}.png',
                                                         save_plot=True, destroy_fig=True, notebook_style=True)
                with timer.step("best_iou_vs_gt", "cpu"):
                    for method, values in shap_values.items():
                        result = best_iou(values[0], input_data.get('ground_truth'))
                        if result:
                            result.pop('mask')
                            comparison_status[method].update(result)
                with timer.step("save_attributions", "io"):
                    write_json(path_results_img / f'{image_no}_method_status.json', comparison_status)
                    np.savez_compressed(path_results_img / f'{image_no}_attributions.npz', **shap_values)
            auc_results = []
            if args.compute_auc:
                timing_start = time.time()
                timer.begin("auc_metrics", "mixed")
                auc_results = utx.compute_auc_results(
                    auc_records,
                    auc_predict,
                    auc_f_S,
                    auc_f_0,
                    predicted_cls,
                    batch_size=args.auc_batch_size,
                    num_samples=args.auc_num_samples,
                    extra_samples=(),
                    verbose=args.verbose_level == "high",
                )
                first_iteration_breakdown["auc_compute"] += time.time() - timing_start
                timer.end()
                if args.save_plots and not args.heatmaps_only:
                    timing_start = time.time()
                    timer.begin("plots.auc_curves", "cpu")
                    utx.plot_auc_results(
                        auc_results,
                        str(path_results_img),
                        save_plot=True,
                        image_no=image_no,
                        destroy_figs=True,
                    )
                    utx.plot_faithfulness_curves(
                        auc_results,
                        str(path_results_img),
                        save_plot=True,
                        image_no=image_no,
                        destroy_figs=True,
                    )
                    first_iteration_breakdown["auc_plot"] += time.time() - timing_start
                    timer.end()
                timer.begin("save_metrics_tables", "io")
                image_auc_rows = utx.auc_results_to_rows(
                    auc_results,
                    image_no=image_no,
                    image_id=image_id,
                    fixed_category=fixed_category,
                    f_S=f_S,
                    f_0=f_0,
                )
                (path_results_img / f'{image_id}_metrics.json').write_text(
                    json.dumps(utx.to_jsonable(auc_results), indent=2), encoding='utf-8')
                auc_table_rows.extend(image_auc_rows)
                current_run_path, current_auc_df = save_current_auc_table(auc_table_rows, path_results)
                current_auc_df.to_csv(path_evaluations / current_run_path.name, index=False)
                timer.end()
                if resource_logging and (iteration_index == 1 or (args.verbose_k > 0 and iteration_index % args.verbose_k == 0)):
                    n_saved_images = current_auc_df["image_no"].nunique() if "image_no" in current_auc_df.columns else "unknown"
                    tqdm.write(f"Current-run AUC saved: {current_run_path} ({n_saved_images} images)")

            if args.save_plots and not args.heatmaps_only:
                timer.begin("plots.grids", "cpu")
                from types import SimpleNamespace
                from experiment_common import explanation_grid
                from all_methods import grid_methods
                prediction = {'explained_class': fixed_category,
                              'predicted_class_id': predicted_cls, 'detections': [],
                              'top_k_classes': [{'class_id': cid, 'class_name': name, 'confidence': score}
                                                for cid, name, score in top_k_classes]}
                explanation_grid(SimpleNamespace(plt=plt), input_data['image_to_explain'],
                                 partition_capped['SAM_c'], shap_values, prediction,
                                 path_results_img / f'{image_id}_xai_results.png',
                                 input_data.get('ground_truth'), bpt_labels, auc_results,
                                 display_methods=grid_methods(args) if args.explain_all else None)
                if getattr(args, 'explain_all', False):
                    from all_methods import comparison_plot
                    comparison_plot(SimpleNamespace(plt=plt), input_data['image_to_explain'],
                                    shap_values, prediction, path_results_img / f'{image_no}_all_methods.png',
                                    input_data.get('ground_truth'), comparison_status)
                timer.end()

            if getattr(args, 'explain_all', False):
                from all_methods import comparison_signature
                artifacts = [f'{image_no}_method_status.json', f'{image_no}_attributions.npz']
                if args.save_plots and not args.heatmaps_only:
                    artifacts.append(f'{image_no}_all_methods.png')
                if args.save_plots and args.save_heatmaps:
                    artifacts += [f'{method}_{image_no}.png' for method in shap_values]
                write_json(path_results_img / f'{image_no}_all_complete.json',
                           {'signature': comparison_signature(args), 'artifacts': artifacts})

            timer.write(path_results_img / f'{image_no}_timing.json', extra={
                **xai_timing.device_info(), 'runner': 'OD_yolo', 'budget': args.max_evals,
                'eval_batch_size': args.eval_batch_size, 'auc_batch_size': args.auc_batch_size,
                'auc_num_samples': args.auc_num_samples if args.compute_auc else None,
                'gpu_pipeline': gpu_pipeline is not None,
                'background_replacements': len(input_data['background_image_set']),
                'methods': list(shap_values), 'image_shape': list(input_data['image_to_explain'].shape)})
            image_timings.append({'image_id': image_id,
                                  'total_time_sec': time.perf_counter() - image_started,
                                  'explanation_time_sec': sum(float(row['time_exp']) for row in auc_records),
                                  'evaluation_time_sec': sum(float(row.get('time_eval', 0)) for row in auc_results)})

        except Exception as exc:
            failure = {"image_id": image_id, "error": repr(exc), "traceback": traceback.format_exc()}
            failures.append(failure)
            print(f"FAILED {image_id}: {exc}")
            if args.fail_fast:
                raise
        finally:
            xai_timing.stop()
            iteration_duration = time.time() - iteration_start
            iteration_durations.append(iteration_duration)
            should_print_resources = (
                resource_logging
                and (iteration_index == 1 or (args.verbose_k > 0 and iteration_index % args.verbose_k == 0))
            )
            if should_print_resources:
                pending = len(image_ids) - iteration_index
                avg_time = sum(iteration_durations) / len(iteration_durations)
                eta = avg_time * pending
                resource_text = iteration_resource_summary(device)
                tqdm.write(
                    f"Resources after {image_id} [{iteration_index}/{len(image_ids)}]: "
                    f"iteration={format_duration(iteration_duration)}, "
                    f"avg={format_duration(avg_time)}, "
                    f"pending={pending}, "
                    f"eta={format_duration(eta)}"
                    f"{resource_text}"
                )
            if resource_logging and iteration_index == 1 and not image_was_skipped:
                measured = sum(first_iteration_breakdown.values())
                other = max(0.0, iteration_duration - measured)
                breakdown_parts = [
                    f"total={format_duration(iteration_duration)}",
                    f"load={format_duration(first_iteration_breakdown['load_image_and_target'])}",
                    f"seg={format_duration(first_iteration_breakdown['segmentation_lookup'])}",
                    f"yolo_pred={format_duration(first_iteration_breakdown['yolo_predict'])}",
                    f"save_pred={format_duration(first_iteration_breakdown['save_predictions'])}",
                    f"partition_json={format_duration(first_iteration_breakdown['load_partition_json'])}",
                    f"partition_npys={format_duration(first_iteration_breakdown['load_partitions'])}",
                    f"build_bpt={format_duration(first_iteration_breakdown['build_bpt'])}",
                    f"explain={format_duration(first_iteration_breakdown['explanation'])}",
                    f"single_plots={format_duration(first_iteration_breakdown['single_attribution_plots'])}",
                    f"xai_plot={format_duration(first_iteration_breakdown['xai_grid_plot'])}",
                    f"auc_compute={format_duration(first_iteration_breakdown['auc_compute'])}",
                    f"auc_plot={format_duration(first_iteration_breakdown['auc_plot'])}",
                    f"other={format_duration(other)}",
                ]
                tqdm.write("First image timing breakdown: " + ", ".join(breakdown_parts))
                if first_iteration_method_times:
                    method_parts = [f"{method}={format_duration(first_iteration_method_times[method])}" for method in METHOD_ORDER if method in first_iteration_method_times]
                    tqdm.write("First image explanation by method: " + ", ".join(method_parts))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if auc_table_rows:
        current_run_path, auc_all_df = save_current_auc_table(auc_table_rows, path_results)
        auc_all_df.to_csv(path_evaluations / current_run_path.name, index=False)
        print(f"Current-run AUC table: {current_run_path}")
        aggregate_auc_outputs(auc_all_df, partition_summary_df, path_evaluations, args.max_evals)
        save_time_comparison_outputs(auc_all_df, partition_summary_df, path_evaluations, args.max_evals)
        save_total_time_outputs(auc_all_df, partition_summary_df, path_evaluations, args.max_evals)

    if failures:
        failures_path = path_results / "full_image_set_failures.json"
        failures_path.write_text(json.dumps(failures, indent=2), encoding="utf-8")
        print(f"Failures saved to: {failures_path}")

    all_failed = bool(failures) and len(failures) == len(image_ids)
    if args.build_html and not all_failed:
        build_xai_results_webpage(path_results, evaluation_dir=path_evaluations)

    print(f"Computed images this run: {len(image_ids) - len(failures) - skipped_images}")
    print(f"Skipped complete images: {skipped_images}")
    print(f"Failures: {len(failures)}")
    from run_timing import report_timing
    report_timing(path_results, path_evaluations, image_timings, model_load_sec,
                  time.perf_counter() - run_started, skipped=skipped_images, failed=len(failures))
    if all_failed:
        raise SystemExit(f"All {len(failures)} images failed; first error: {failures[0]['error'][:500]}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="MSCOCO_epito", help="Config name from src/configs or path to YAML.")
    import partition_files
    partition_files.add_partition_arguments(parser)
    parser.add_argument("--methods", nargs="+", choices=SUPPORTED_METHODS, default=list(SUPPORTED_METHODS),
                        help="Default: BPT SAM_c SAM_c_kernelshap; ignores legacy evaluation.methods")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs without loading models or creating outputs")
    parser.add_argument('--show_gt', '--show-gt', action='store_true',
                        help='Show/save COCO segmentation GT for the explained predicted class')
    parser.add_argument("--model", default="yolo11s", help="YOLO model/checkpoint name. Examples: yolo11s, yolo_26.")
    parser.add_argument("--weights", default=None, help="Explicit YOLO weights path. Overrides --model.")
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Directory for YOLO checkpoint cache. Default: src/notebooks/checkpoints.",
    )
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda", "mps"], help="Override config device.")
    parser.add_argument("--gpu-pipeline", action="store_true",
                        help="Build the masked images, letterbox and run NMS on the GPU too. Same scores: every image is "
                             "checked against the default path, which is used if they differ.")
    parser.add_argument("--output-dir", default=None, help="Override output base; bg_<background>_B<max-evals> is created inside it.")
    parser.add_argument("--exp-no", default=None, help="Override experiment number, e.g. E1_1_4.")
    parser.add_argument("--no-budget-suffix", dest="budget_suffix", action="store_false", help="Omit budget suffix from experiment metadata (does not change output paths).")
    parser.add_argument("--max-evals", "--budget", type=int, default=500)
    parser.add_argument("--limit", type=int, default=None, help="Limit number of images for a smoke test.")
    parser.add_argument("--image-ids", nargs="*", default=None, help="Optional explicit image ids.")
    parser.add_argument("--bg-type", default="full",
                        choices=["black", "gray", "white", "blurred", "noise", "full"])
    parser.add_argument("--auc-bg-type", choices=["black", "gray", "white", "blurred", "noise", "full"],
                        help="Background for AUC and other faithfulness metrics; default: same as --bg-type")
    parser.add_argument("--class-aggregation", default="sum", 
                        choices=["sum", "max"])
    parser.add_argument("--num-explained-classes", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--auc-batch-size", type=int, default=4)
    parser.add_argument("--auc_num_samples", "--auc-num-samples", type=int, default=200,
                        help="Requested points per AUC curve; repeated masks are deduplicated")
    parser.add_argument("--kernel-shap-samples", type=int, default=None, help="Number of region coalitions for SAM_c_kernelshap. Default: --max-evals.")
    parser.add_argument("--kernel-shap-batch-size", type=int, default=None, help="Prediction batch size for SAM_c_kernelshap. Default: --eval-batch-size.")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--verbose-level", default="low", 
                        choices=["low", "medium", "high"])
    parser.add_argument("--verbose-k", type=int, default=10, help="Print medium/high resource summary every K images after image 1.")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Recompute images even when complete outputs and CSV rows already exist.")
    parser.add_argument("--no-auc", dest="compute_auc", action="store_false")
    parser.add_argument("--no-plots", dest="save_plots", action="store_false")
    parser.add_argument("--heatmaps-only", action="store_true", help="Save only per-method attribution heatmaps; skip XAI grid, AUC curves, and faithfulness curves.")
    parser.add_argument("--heatmaps", dest="save_heatmaps", action="store_true",
                        help="Also save one attribution heatmap PNG per method (off by default).")
    parser.add_argument("--no-heatmaps", dest="save_heatmaps", action="store_false",
                         help="Default: no per-method attribution heatmap PNGs.")
    parser.add_argument("--gt-png", dest="save_gt_png", action="store_true",
                        help="With --show_gt, also save the GT figure <id>_gt.png (mask and JSON are always saved).")
    parser.add_argument("--no-html", dest="build_html", action="store_false")
    parser.set_defaults(compute_auc=True, save_plots=True, save_heatmaps=False, save_gt_png=False, build_html=True,
                        budget_suffix=True, resume=True)
    from all_methods import add_arguments
    add_arguments(parser)
    guide_options.add_arguments(parser)
    args = parser.parse_args()
    if args.heatmaps_only:
        args.save_heatmaps = True  # Heatmaps are all that --heatmaps-only saves.
    return args


if __name__ == "__main__":
    run(parse_args())
