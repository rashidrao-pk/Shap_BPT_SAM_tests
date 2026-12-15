# Run XAI experiments

For long EPITO jobs: [resume and Slurm instructions](RESUME_EPITO.md). To run the full XAI at chosen budgets (for example 3000 and 5000) one after another, resumably: [budget runs](BUDGET_RUNS.md). Resume is enabled by default; omit `--no-resume` to continue completed-image experiments.

All runners compare **BPT**, **BPT + SAM_c**, and **SAM_c + Kernel SHAP**.
SAM_c reads the saved compact partition maps: `<id>_compact_<strategy>.npy`, chosen by `data.compact_strategy` in the config (**`split` in every config**; `--compact-strategy greedy` for the greedy file; older folders hold `<id>_compact.npy`, read as greedy). Non-greedy strategies write their results to `<partition folder>_<strategy>`.

**Choose the partitions on the command line.** Every runner (`OC_*`, `OD_*`, `VL_*`) accepts the same options as `view_partitions.py`:
- `--sam sam1 | sam2 | medsam | medicosam` picks the config's `data.mask_dir_final_<model>`, which is the folder the generator wrote for that model.
- `--partition-folder NAME` picks any folder.
- `--compact-strategy greedy | split | mso_0.5 ...` picks the compact file.

Without these options, the config's `data.mask_dir_final` and `data.compact_strategy` apply, as before. Each run prints its choice first, e.g. `Partitions: MSCOCO_sam2_large_254_compact-sam_200 | compact file: <id>_compact_split.npy`. These options do not change the resume signature: earlier runs resume, and each folder and strategy writes to its own output folder.

```bash
python src/scripts/explanations/OD_yolo.py --config MSCOCO_epito --sam sam2 --compact-strategy split --explain_all --limit 5
python src/scripts/explanations/OC_KvasirSEG.py --config KvasirSEG_epito --sam medsam --explain_all --limit 5
```

**Timing per step.** Every image folder gets `<id>_timing.json`, showing where that image's time went:
- **`by_kind_seconds`:** GPU, CPU and disk time.
- **`steps`:** every step with its total time and its own time. Methods include their model calls, e.g. `method:BPT-1000/yolo.predict/inference (GPU)`, and the CPU work of building the masked images (`compose_masked_images`).
- **`slowest_own_time`:** the steps that cost the most on their own.
- **`counters`:** coalitions, model images and model calls.

With `OD_yolo.py --gpu-pipeline`, the masked images, letterbox and NMS also run on the GPU and appear as one step, `yolo.masked_batch (GPU)` ([details](DATASETS/OD_yolo.md#faster---gpu-pipeline)). Otherwise, for YOLO, Ultralytics' own preprocess (CPU), inference (GPU) and NMS (CPU) times are used. For the other models, `model.predict_batch` includes the adapter's preprocessing. To summarise a whole run, with hints on what to try:

```bash
python src/scripts/explanations/timing_report.py results/explanations/MSCOCO/YOLO/MSCOCO_sam2_large_254_compact-sam_200_split/bg_full_B1000
```

All runners default to **`--bg-type full`**, averaging black, gray, white, blurred and noise replacements. New results use `bg_full_B<budget>` folders.

AUC and the other faithfulness metrics use the same background as the explanation. To evaluate with a different one, add `--auc-bg-type`, for example `--bg-type full --auc-bg-type black`. `f_S` and `f_0` are then measured with that background, and results go to a separate `bg_full_auc_black_B<budget>` folder. The budget studies do not accept this option.

## Dataset guides

[MS-COCO](DATASETS/MSCOCO.md), [ImageNet](DATASETS/IMAGENET.md), [CAMO](DATASETS/CAMO.md), [BUSI](DATASETS/BUSI.md), [CelebA](DATASETS/CELEBA.md), [PartImageNet](DATASETS/PARTIMAGENET.md), [FunnyBirds](DATASETS/FUNNYBIRDS.md), [PACO](DATASETS/PACO.md), [Kvasir-SEG](DATASETS/KVASIR_SEG.md), [ISIC 2018](DATASETS/ISIC2018.md), [DOTA](DATASETS/DOTA.md), [RefCOCO](DATASETS/REFCOCO.md) (vision–language)

## ROAD evaluation

ROAD is scored during every run by default; see [ROAD](ROAD.md).

## Who wins

Each run ends with a leaderboard, per-metric boxplots and a written verdict. To compare methods across every dataset and domain, see [Leaderboard](LEADERBOARD.md).

## Before running

Setup first: [Setup](../SETUP/README.md), and the packages for every method in [XAI methods](../SETUP/XAI_METHODS.md).

Activate your EPITO GPU environment and work from the repository root. In the
dataset config, set `data.mask_dir_final` to the generated partition folder.
That folder must include compact maps and completed `*_results.json` files.

[Output paths](../OUTPUT_PATHS.md) come from the same config:

```yaml
output:
  partitions: /beegfs/home/mrashid/datasets/SAM_BPT
  explanations: /beegfs/home/mrashid/repos/XAI/Shap_BPT_SAM_tests/outputs/results
  evaluations: /beegfs/home/mrashid/repos/XAI/Shap_BPT_SAM_tests/outputs/evaluations
```

Append `--dry-run` to any command below to check paths and selected images without
loading model weights. Start with two images; remove `--limit 2` for all completed
inputs. Original ImageNet/CAMO filename stems are preserved.

## MS-COCO: object detection

YOLO:

```bash
python src/scripts/explanations/OD_yolo.py --config MSCOCO_epito --bg-type full --max-evals 50 --limit 2
```

DETR (default checkpoint: `facebook/detr-resnet-50`):

```bash
python src/scripts/explanations/OD_DETR.py --config MSCOCO_epito --bg-type full --max-evals 50 --limit 2
```

Add `--show_gt` to either detector for the COCO segmentation of the explained
class. DETR uses summed detection scores by default; `--class-aggregation max`
uses the maximum score per class. `--threshold` controls DETR score filtering
(default `0` for continuous masked-image scores); displayed boxes use at least
`0.3` confidence. DETR additionally requires `transformers` and `timm`.

## ImageNet: object classification

ResNet-50:

```bash
python src/scripts/explanations/OC_ResNet.py --config ImageNet_epito --bg-type full --max-evals 50 --limit 2
```

ViT-B/16:

```bash
python src/scripts/explanations/OC_ViT.py --config ImageNet_epito --bg-type full --max-evals 50 --limit 2
```

Both use torchvision's default pretrained ImageNet weights and preprocessing.
No COCO annotation file is needed. The explained score is the predicted class
probability; these runs measure model faithfulness, not ImageNet label accuracy.

## CAMO: ViT explanations

```bash
python src/scripts/explanations/COD_ViT.py --config CAMO_epito --bg-type full --max-evals 50 --limit 2
```

This uses the CAMO images/partitions and defaults to an ImageNet-trained ViT-B/16
classifier. For a CAMO-finetuned classifier, add `--checkpoint /path/to/model.pt`
and `--class-names /path/to/classes.json`. The checkpoint must match torchvision's
ViT-B/16 classifier architecture; spatial COD segmentation checkpoints require a
different model adapter. Class names may also be stored in checkpoint metadata.
The default score is ImageNet classification confidence on CAMO images.

## Show ground truth

GT previews automatically use separate semantic colors and a legend for PartImageNet parts, CelebAMask-HQ face parts, ImageNet-S classes and COCO categories. Repeated instances of the same category share a color. Attribution maps use matching colored contours without adding a GT subplot. Binary datasets such as CAMO and BUSI retain binary masks. Foreground evaluation and selected-class filtering are unchanged.

For example, regenerate PartImageNet previews with:

```bash
python src/scripts/view_partitions.py --config PartImageNet_epito \
  --limit 5 --methods sam compact --show-gt
```

GT paths are configured in `data.ground_truth` in each dataset YAML.
Add `--show_gt` to the explanation command:

```bash
python src/scripts/explanations/OC_ResNet.py --config ImageNet_epito --limit 2 --show_gt --no-heatmaps
python src/scripts/explanations/OC_ViT.py --config ImageNet_epito --limit 2 --show_gt --no-heatmaps
python src/scripts/explanations/COD_ViT.py --config CAMO_epito --limit 2 --show_gt --no-heatmaps
```

ImageNetS GT is filtered to the predicted ImageNet class when its synset mapping
is available. Use `--gt-class foreground` to display all annotated objects instead.
CAMO shows its binary camouflaged-object foreground, independently of the ViT's
ImageNet class prediction. Missing annotations/mappings are labelled explicitly.

CelebA face-part GT can be shown in partition previews:

```bash
python src/scripts/view_partitions.py --config CelebAHQ_epito --image-id 0 --methods compact --show_gt --gt-class hair
```

Omit `--gt-class hair` to combine available face-part masks. Partition previews
for ImageNet and CAMO also accept `--show_gt`. See [GT formats and mapping](GROUND_TRUTH.md).

## Outputs and useful options

Outputs follow the same layout for every runner:

```text
<output.explanations>/<dataset>/<model>/<partition-folder>/bg_full_B50/<image-id>/
<output.evaluations>/<dataset>/<model>/<partition-folder>/bg_full_B50/
```

Per-image outputs include predictions, three attribution maps (NPZ), optional
heatmaps/XAI grid, and metrics. Evaluation folders contain CSV summaries, plots,
and `xai_results_report.html`. Existing complete images are skipped by default.

- `--max-evals 500`: increase the BPT explanation budget.
- `--kernel-shap-samples 500`: set the Kernel SHAP coalition budget (defaults to `--max-evals`).
- `--model-batch-size 4`: lower model-forward memory for the four new runners.
- `--auc-num-samples 101`: insertion/deletion sampling for the new runners.
- `--no-auc`: skip metric evaluation for a quick explanation smoke run.
- Individual method heatmap PNGs (`<method>_<id>.png`) are **off by default**; `--heatmaps` saves them. The combined XAI figure, evaluation plots and numeric attribution NPZ are always saved. `--no-heatmaps` is still accepted (it is the default).
- With `--show-gt`, the GT mask, labels and metadata (`<id>_gt.npy`, `<id>_gt_labels.npz`, `<id>_gt.json`) are always saved; the separate GT figure `<id>_gt.png` only with `--gt-png`. The combined figures already draw the GT.
- Images finished before these defaults changed (2026-11-20), with or without `--no-heatmaps`, are reused on resume.
- `--no-plots`: save numeric outputs without explanation/evaluation plots.
- `--no-resume`: recompute selected images when changing settings; alternatively use a separate `--output-dir`.

Run settings and source-image/partition stamps are checked before reusing results.
A completion manifest is written only after all required artifacts succeed.
Pretrained weights download on first use if absent; DETR supports
`--local-files-only` when its checkpoint is already cached.

See [partition generation](../Partitions/README.md) and [YOLO details](DATASETS/OD_yolo.md).
CelebA-HQ attribute explanations use the E5 notebook's trained CNN:

```bash
python src/scripts/download_celeba_checkpoint.py
python src/scripts/explanations/OC_CelebA.py \
  --config CelebAHQ_epito --attribute Brown_Hair --show-gt --limit 1 \
  --explain_all --no-heatmaps --no-auc --no-resume
```

See [CelebA checkpoint, attributes, and GT matching](DATASETS/CELEBA.md).

## Local validation

The four new entry points were smoke-tested on CPU with cached pretrained weights,
real ShapBPT/Kernel SHAP, and a resized bundled photo. Partition maps in that smoke
run were four-quadrant fixtures, not SAM predictions. AUC/faithfulness and resume
are also covered by automated tests. These checks do not establish accuracy on
the full EPITO datasets. See [validation details](VALIDATION.md).

### Combined figure layout

All explanation runners save a two-row, three-column figure:

1. Input image, BPT partitions, SAM_c partitions.
2. BPT, SAM_c, and SAM_c_kernelshap attributions.

With `--show-gt`, available GT uses semantic-colored outlines when labels are available, and black outlines for binary masks, on all three attribution
panels. AUC plots remain separate. The BPT panel cuts the explanation tree to
the SAM_c region count. This combined figure is always saved, with or without `--heatmaps`.
Use `--no-resume` to regenerate previously saved figures.

### Optional all-method comparison

Use `--explain_all` for BPT, BPT+SAM_c and SAM_c+KernelSHAP at one selected
budget (`--budget N` or `--budget-selection selection.json`), then h-Shap and EAC if `--extra-methods` asks
for them, Shap-AA-1000 and LIME-1000 (250 requested SLIC segments for MS-COCO; 100 otherwise). Add
`--gradient_based` for LRP, GradCAM, IDG, GradExp and GradShap, which come last. See [commands, dependencies, budgets, and architecture
support](ALL_METHODS.md). The comparison includes GT-IoU panels when GT is available.

Saved image panels retain their borders while hiding x/y ticks. Empty grid slots
are hidden. This applies to compact XAI, all-method comparisons, GT and partition
previews, and legacy experiment plots.

### Run timing

Every explanation runner prints a timing summary at the end: per-image wall time,
explanation time, AUC/faithfulness time, model-loading time, and total run time.
Image time includes GT, BPT construction and per-image output, but excludes model
loading and aggregate reports. Total run time includes startup and reports.
The same details are saved as `timing_summary.json` in the explanation and
evaluation folders. Only newly computed images enter the timing average; skipped
images are counted separately. No additional CLI flag is required.

### Check explanation progress

From the repository root on EPITO:

```bash
python src/scripts/check_experiment_progress.py \
  --results-root results/explanations --html-report --show-pending 0
```

This scans every runner, partition folder, background/budget and CelebA attribute.
It reports completed/expected images, pending, partial and failed images, average
image time and estimated time remaining. Counts use the run's selected image IDs
(including `--limit`/`--gt-only`), not the whole dataset. Pending includes partial
and failed images; partial means an output directory exists but completion is
not verified, not proof that a process is currently running.

Completion markers and their declared artifacts are authoritative, so
`--no-heatmaps`, `--no-auc` and explicitly unsupported methods do not cause false
pending counts. CSV diagnostics are retained for older experiments. ETA uses
measured image wall times when available, otherwise saved method times; it is an
estimate and excludes earlier partition generation. No timing data means `n/a`.

Results are saved under `results/explanations/experiment_progress/` as CSV and
HTML. Use `--show-pending 20` for image details. To refresh every 30 seconds:

```bash
watch -n 30 'python src/scripts/check_experiment_progress.py --results-root results/explanations --show-pending 0'
```

### AUC curve points

AUC insertion/deletion curves request **200 points per curve by default**. Change
the count with either `--auc-num-samples N` or `--auc_num_samples N`:

```bash
python src/scripts/explanations/OC_ResNet.py \
  --config ImageNet_epito --show-gt --gt-only --limit 1 \
  --explain_all --no-heatmaps --no-resume --auc-num-samples 200
```

The count includes the endpoint thresholds. Repeated masks are deduplicated, so
region-based/tied maps can produce fewer distinct evaluations. Plot titles show
the requested count and each legend entry shows the actual `n`. Metrics save
`auc_requested_points`, `auc_ins_points` and `auc_del_points`; each curve also
records `requested_points` and `evaluated_points`. `--auc-batch-size` only controls
evaluation batch size, not curve resolution. The current YOLO runner uses the
requested count without additional fixed 500/2000-point sweeps. Remove `--no-auc`
if present to enable AUC, and use `--no-resume` to recompute old results.

### Single budget selected by ablation

Use a few examples to select a common budget before the main experiments:

```bash
python src/scripts/explanations/budget_ablation.py \
  --runner OC_ResNet --config ImageNet_epito \
  --show-gt --gt-only --limit 5 --bg-type full
```

The pilot separates calibration and held-out examples and compares candidate
budgets against a higher-budget reference. See [budget ablation](BUDGET_ABLATION.md)
for the dataset/model matrix, common selection command and application to main
runs. No budget is claimed as a universal minimum.

To see how much AUC+ and AUC- still change between consecutive budgets, without a reference map, see [budget steps](BUDGET_STEPS.md).

BUSI breast ultrasound: see [BUSI SigLIP explanations](../SETUP/DATASETS/BUSI.md) for predicted-class explanations and lesion contours.

PartImageNet: [download, partitions, and ResNet50 explanations](../SETUP/DATASETS/PARTIMAGENET.md).

Batch commands for every dataset/model, including ImageNet VGG16: [EPITO sbatch guide](EPITO_SBATCH/README.md).

Direct Python commands for all datasets/models: [interactive EPITO guide](EPITO_INTERACTIVE/README.md).

AUC precision/runtime: [paired 100 vs 200 point comparison](AUC_POINTS_ABLATION.md), reusing saved explanation maps.
