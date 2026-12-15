# Shared output paths

Each dataset config has three independent output roots:

```yaml
data:
  mask_dir_final: MSCOCO_sam2_large_254_refined_200
output:
  partitions: /beegfs/home/mrashid/datasets/SAM_BPT
  explanations: /beegfs/home/mrashid/repos/XAI/Shap_BPT_SAM_tests/outputs/results
  evaluations: /beegfs/home/mrashid/repos/XAI/Shap_BPT_SAM_tests/outputs/evaluations
```

| Key | Contents |
| --- | --- |
| `output.partitions` | Generated dataset/model partition folders and matching logs |
| `output.explanations` | Per-image explanations, predictions, GT, and resumable run files |
| `output.evaluations` | Aggregate metric CSVs, plots, HTML reports, progress/comparison reports, and partition previews |

`data.mask_dir_final` selects the partition subfolder for explanations/viewing.
Generation still derives its subfolder from dataset/model/budget arguments.
No additional dataset YAML is needed just to select different output purposes.
Relative roots resolve from the repository root. Explicit CLI output paths override
the applicable root.

For black background and budget 500, OD_yolo uses:

```text
<output.partitions>/MSCOCO_sam2_large_254_refined_200/
<output.explanations>/MSCOCO/YOLO/MSCOCO_sam2_large_62_refined_200/bg_full_B500/139/
<output.evaluations>/MSCOCO/YOLO/MSCOCO_sam2_large_62_refined_200/bg_full_B500/xai_results_report.html
<output.evaluations>/previews/MSCOCO_sam2_large_254_refined_200/000000000139.png
```

The explanation-side CSV remains a resume cache; a copy is published to the
evaluation folder as images finish. Aggregate evaluations do not move or duplicate
the original per-image images. Reports link across the two roots.

Older `data.masks_path` + `data.mask_dir` and `output.dir` + `output.folder`
configs remain readable through a shared compatibility helper. New keys take
precedence. Resync the scripts and configs together
before starting a new EPITO process; an already-running job keeps its loaded paths.

## Dataset and model folders

Results are grouped by dataset, then by explained model:

```text
<output.explanations>/<dataset>/<model>/<partitions>/bg_<background>_B<budget>/<image-id>/
<output.evaluations>/<dataset>/<model>/<partitions>/bg_<background>_B<budget>/
```

| Dataset folder | Model folder (runner) |
| --- | --- |
| `MSCOCO` | `YOLO` (`OD_yolo`), `DETR` (`OD_DETR`) |
| `ImageNet` | `ResNet50` (`OC_ResNet`), `VGG16` (`OC_VGG`), `ViT-B16` (`OC_ViT`) |
| `CAMO` | `ViT-B16` (`COD_ViT`) |
| `CelebAHQ` | `CelebA-CNN` (`OC_CelebA`) |
| `BUSI` | `SigLIP` (`OC_BUSI`) |
| `PartImageNet`, `FunnyBirds`, `PACO` | `ResNet50` |
| `KvasirSEG` | `ViT` |
| `ISIC2018` | `EfficientNet-B0` |
| `DOTA` | `YOLO-OBB` (`OD_DOTA`) |
| `RefCOCO` | `CLIP` (`VL_RefCOCO`) |

Other detector weights get their own folder: `--model yolo11m` writes to `MSCOCO/yolo11m`.
The table lives in `src/scripts/explanations/results_layout.py`. Budget studies keep their own folders.

Runs saved under the old `<runner>/` folders are moved, not recomputed. A runner moves its own partitions folder when
it starts; to move everything at once:

```bash
python src/scripts/explanations/results_layout.py --config MSCOCO_epito --dry-run   # only lists the moves
python src/scripts/explanations/results_layout.py --config MSCOCO_epito
```

Do this only when no job started with the older code is still running: such a job keeps writing to the old folder.
If the new folder already exists, the old one is left in place and reported. HTML reports made before the move
have broken image links until the report is rebuilt by the runner.

## Commands

```bash
python src/scripts/view_partitions.py --config MSCOCO_epito --image-id 139
python src/scripts/check_partition_progress.py --limit 1000
python src/scripts/explanations/OD_yolo.py --config MSCOCO_epito --bg-type full --max-evals 500 --limit 2 --dry-run
python src/scripts/check_experiment_progress.py --config MSCOCO_epito
python src/scripts/summarize_results.py --config MSCOCO_epito --bg-type full --max-evals 500
python src/scripts/compare_experiments.py --config MSCOCO_epito
```

The summary command reads the selected explanation run and writes rebuilt reports
under the corresponding evaluation directory. `--results-dir` selects a different
input run explicitly. The comparison/progress commands discover nested runs from
`run_info.json`, including the new `bg_*_B*` folder layout.
