# YOLO explanations from MS-COCO partitions

Model: [YOLO11s](../../SETUP/MODELS/YOLO.md)

**Colour order.** Ultralytics reads NumPy arrays as BGR; the pipeline holds RGB. Since 2026-11-17 every array is converted in `yolo_io.py` before `model.predict` (input version 2). Earlier runs had red and blue swapped. When an older output folder is resumed, its AUC tables are renamed to `*.v1_swapped_channels.csv`, a `yolo_input.json` marker is written, and every image is recomputed. All-method completion markers from older runs no longer match either.

[OD_yolo.py](../../../src/scripts/explanations/OD_yolo.py) is a separate copy of
`run_yolo_full_all.py`. The original is unchanged. It retains YOLO prediction,
ShapBPT/region Kernel SHAP, deletion/insertion AUC, faithfulness metrics,
per-image heatmaps, plots, CSV summaries, resume checks, and the HTML report.

Use the same EPITO environment as [EPITO.md](EPITO.md#1-start-a-session).
No SAM inference or partition generation is run by this script.

Result keys, plot labels, and method-specific output paths use `SAM_c` and
`SAM_c_kernelshap`. Existing partition storage remains `*_compact.npy`; no
regeneration or renaming is required. The generator still uses
`--save-partitions compact` to produce this input.

## 1. Select the saved partition dataset

In `src/configs/MSCOCO_epito.yaml`, check image/annotation paths and set:

```yaml
data:
  mask_dir_final: MSCOCO_sam2_large_254_refined_200
output:
  partitions: /beegfs/home/mrashid/datasets/SAM_BPT
  explanations: /beegfs/home/mrashid/repos/XAI/Shap_BPT_SAM_tests/outputs/results
  evaluations: /beegfs/home/mrashid/repos/XAI/Shap_BPT_SAM_tests/outputs/evaluations
```

These are selected fields, not a replacement config. Use the folder you actually
generated. This runner currently supports MS-COCO only, not directory-format
ImageNet/CAMO/CelebA-HQ configs.

## 2. Validate inputs without a model

```bash
python src/scripts/explanations/OD_yolo.py \
  --config MSCOCO_epito \
  --limit 1 \
  --dry-run
```

### SAM version and compact partitions

The same command for each SAM model (`--sam`, its folder from the generator) and each saved compact file (`--compact-strategy`). Without `--compact-strategy`, the config's default `split` is used. Results of `split` go to `<partition-folder>_split`; each run prints `Partitions: ... | compact file: ...` first.

```bash
# SAM-1 ViT-B, greedy compact partitions
python src/scripts/explanations/OD_yolo.py \
  --config MSCOCO_epito --sam sam1 --compact-strategy greedy \
  --limit 1 \
  --dry-run

# SAM-1 ViT-B, split compact partitions
python src/scripts/explanations/OD_yolo.py \
  --config MSCOCO_epito --sam sam1 --compact-strategy split \
  --limit 1 \
  --dry-run

# SAM-2 Large, greedy compact partitions
python src/scripts/explanations/OD_yolo.py \
  --config MSCOCO_epito --sam sam2 --compact-strategy greedy \
  --limit 1 \
  --dry-run

# SAM-2 Large, split compact partitions
python src/scripts/explanations/OD_yolo.py \
  --config MSCOCO_epito --sam sam2 --compact-strategy split \
  --limit 1 \
  --dry-run
```

This prints selected image IDs, methods, partition paths, and output root. It
requires only Python/PyYAML, does not download weights or create results, and
checks that images exist and their IDs occur in the COCO annotations. Incomplete
partition outputs without their completed metadata/files are excluded.

## 3. Run a two-image experiment

```bash
python src/scripts/explanations/OD_yolo.py \
  --config MSCOCO_epito \
  --limit 1 \
  --max-evals 50 \
  --eval-batch-size 16 \
  --auc-batch-size 8 \
  --verbose-level medium \
  --model yolo11s \
  --bg-type full \
  --class-aggregation sum \
  --no-heatmaps
```

### Faster: `--gpu-pipeline`

By default only the YOLO network itself runs fully batched on the GPU. Masked images are built, letterboxed and
scored on the CPU, and NMS handles one image at a time. `--gpu-pipeline` does all of this in batches on the GPU:

| Step | Default | `--gpu-pipeline` |
| --- | --- | --- |
| Masked images, letterbox, normalisation | CPU | GPU |
| YOLO network | GPU | GPU |
| NMS | one image at a time | GPU, whole batch |
| Class scores | CPU | GPU |
| BPT construction, coalition masks, Shapley bookkeeping, plots, files | CPU | CPU |

- **Same scores:** for every image, both paths are compared on eight masks first. The log says
  `YOLO GPU pipeline on (cuda:0): largest score difference ...`. Above 0.001, that image uses the default path.
- **If it stays off:** the log says `YOLO GPU pipeline off` with the reason, and the run continues on the default path.
- **Ultralytics version:** 8.3 and 8.4 give different YOLO scores, with or without this option. The default NMS IoU is
  0.7 in 8.3 and 0.5 in 8.4, the maximum detections are 300 and 1000, and 8.4 converts images to whole pixel values
  first. Use one version for a whole study. The `pipeline on` line shows the values in use; the version is printed by
  `python -c "import ultralytics; print(ultralytics.__version__)"`.
- **Resume:** the option is not part of the run signature, so it can be switched on in an existing folder.
- **Measured** on an Apple GPU, budget 200, all methods with h-Shap and EAC: 175 s to 73 s for one image, identical maps.

Keep `--eval-batch-size` fixed within a study: BPT and Shap-AA choose their next splits once per batch, so it changes
their maps. `--auc-batch-size` and `--kernel-shap-batch-size` do not change which masks are scored.

The default experiment runs exactly these methods, regardless of legacy
`evaluation.methods` in the config:

| Result key         | Explanation method             | Partition input               |
| ------------------ | ------------------------------ | ----------------------------- |
| `BPT`              | Stock BPT explanations         | Image-built hierarchy         |
| `SAM_c`            | BPT + SAM_c guidance           | `<image_id>_compact_<strategy>.npy` (`data.compact_strategy`; legacy `<image_id>_compact.npy` = greedy) |
| `SAM_c_kernelshap` | Kernel SHAP over SAM_c regions | The same compact file |

No raw-SAM, boosted, filled, or component-refined variant is run. Both SAM_c
methods use the same saved map and the same loader cap/sanitization. Generate
partitions with `--save-partitions compact` (or include compact among other stages)
before this experiment. The new script requires SAM_c maps for each selected
image and validates them before loading model weights.

`--max-evals` controls the BPT explanation budget. `--kernel-shap-samples` controls
the Kernel SHAP coalition budget (defaults to `--max-evals`). A subset of the
three methods can be explicitly selected with `--methods`, but other variants
and the old `auto` option are no longer accepted.

Increase or remove `--limit` for a larger run. `--image-ids 139 285` selects
specific completed COCO images. Other options from the original script remain
available through `--help`, including YOLO weights, background replacement,
Kernel SHAP budgets, plotting controls, and fail-fast behavior.

## Outputs and resume

Default outputs use `output.explanations`, then:

```text
MSCOCO/YOLO/<mask_dir_final>/bg_<background>_B<max-evals>/
```

For example, black background and budget 500 save to:

```text
MSCOCO/YOLO/MSCOCO_sam2_large_62_refined_200/bg_full_B500/139/000000000139_xai_results.png
```

There are no extra method, YOLO-model, or experiment-ID folders. The selected
model, methods, and experiment metadata remain recorded in `run_info.json`.
`--output-dir` overrides the output base; the `bg_<background>_B<max-evals>`
folder is still appended. Use separate output bases when comparing models or
other settings with the same background and budget.

Explanation folders contain `run_info.json`, predictions, GT, attribution images,
per-image curves, and a resume CSV cache. Aggregate metrics/plots and
`xai_results_report.html` are written under `output.evaluations`, mirroring the
same `MSCOCO/YOLO/<partition-folder>/bg_<value>_B<budget>` run path. The HTML report
links back to the per-image explanation files. Existing complete images are skipped by default;
`--no-resume` recomputes them. Use a distinct output directory for changes to
method sets, custom weights, or other settings you want to compare independently.
Recorded generation timings are limited to the stage timing data present in the
partition metadata; notebook batch stages may only have a combined stage time.

Local checks cover input/method selection, partial-output filtering, output-path
isolation, dry runs, and detector-score sum/max aggregation. Actual YOLO/SHAP GPU
execution must be tested on EPITO with the dataset and model weights.

## Show ground truth for the explained class

Add `--show_gt` (or `--show-gt`) to the same command:

```bash
python src/scripts/explanations/OD_yolo.py \
  --config MSCOCO_epito \
  --limit 2 \
  --max-evals 50 \
  --kernel-shap-samples 50 \
  --show_gt
```

The class is the first class actually selected by the explainer, for example
chair. It is matched to COCO categories by name, not the YOLO class index (the
numbering differs). All segmentation instances of that class, including crowd
annotations, are decoded through COCO and unioned into a boolean mask. Other
classes are excluded. Polygon and RLE annotations use COCO's mask decoder.

Each image saves `<image_no>_gt.npy`, `<image_no>_gt.png` (mask + overlay; only with `--gt-png`), and
`<image_no>_gt.json` (class/category/annotation IDs and instance count). The XAI
grid adds a GT overlay, and the HTML report includes the standalone GT preview.
The predictions JSON also records the GT metadata. If that class has no matching
segmentation, an empty mask is saved with an explicit status; it is not replaced
by another class or a bounding box. Unknown custom detector classes are marked
as absent from COCO categories.

The standalone GT files are saved even with `--no-plots` or `--heatmaps-only`.
GT is for visualization; it does not alter explanations or the existing
faithfulness/AUC calculations. Runs with `--show_gt` require GT files before an
image is considered complete for resume, so older results without GT are
recomputed. No SAM or partition regeneration is required.
