# FunnyBirds explanations

Run from the repository root on a GPU node. First [download the dataset](../../SETUP/DATASETS/FUNNY_BIRD.md), get the checkpoint ([FunnyBirds ResNet-50](../../SETUP/MODELS/FUNNYBIRDS_RESNET50.md)), and [generate partitions](../../Partitions/DATASETS/FUNNYBIRDS.md). Make sure `data.mask_dir_final` names the generated folder.

## Run

```bash
python src/scripts/explanations/OC_FunnyBirds.py \
  --config FunnyBirds_epito --show-gt --limit 1 \
  --budget 1000 --no-heatmaps --explain_all
```

### SAM version and compact partitions

The same command for each SAM model (`--sam`, its folder from the generator) and each saved compact file (`--compact-strategy`). Without `--compact-strategy`, the config's default `split` is used. Results of `split` go to `<partition-folder>_split`; each run prints `Partitions: ... | compact file: ...` first.

```bash
# SAM-1 ViT-B, greedy compact partitions
python src/scripts/explanations/OC_FunnyBirds.py \
  --config FunnyBirds_epito --sam sam1 --compact-strategy greedy --show-gt --limit 1 \
  --budget 1000 --no-heatmaps --explain_all

# SAM-1 ViT-B, split compact partitions
python src/scripts/explanations/OC_FunnyBirds.py \
  --config FunnyBirds_epito --sam sam1 --compact-strategy split --show-gt --limit 1 \
  --budget 1000 --no-heatmaps --explain_all

# SAM-2 Large, greedy compact partitions
python src/scripts/explanations/OC_FunnyBirds.py \
  --config FunnyBirds_epito --sam sam2 --compact-strategy greedy --show-gt --limit 1 \
  --budget 1000 --no-heatmaps --explain_all

# SAM-2 Large, split compact partitions
python src/scripts/explanations/OC_FunnyBirds.py \
  --config FunnyBirds_epito --sam sam2 --compact-strategy split --show-gt --limit 1 \
  --budget 1000 --no-heatmaps --explain_all
```

The three partition methods share the budget: BPT, BPT+SAM_c, and SAM_c+KernelSHAP. `--explain_all` adds Shap-AA and LIME; `--gradient_based` next to it also adds LRP, GradCAM, IDG, GradExp and GradShap, computed and plotted last. Both need `requirements-xai-all.txt`. Remove `--limit 2` for all completed partitions. Add `--dry-run` to check paths without loading the model.

The checkpoint path comes from `model.checkpoint` in the config. Use this runner, not `OC_ResNet`: the model takes 256×256 input without ImageNet normalization, and gets 7 of 40 sampled images right if preprocessed for ImageNet.

The explained class is the model's top prediction, fixed for each image. Classes are named `class_0` to `class_49`, matching the image's parent folder.

## Ground truth

`--show-gt` outlines the five class-defining parts: beak, eye, foot, tail, and wing. To select one, add `--gt-class beak`. `--gt-class body` also works, but every class shares the body, so it is not class evidence.

## Reading the results

- Check whether attribution falls on parts instead of the body or background distractors.
- The union of parts is an upper bound on the evidence: only parts that differ from competing classes separate them.
- These runs report insertion/deletion AUC and GT localization, not the paper's FunnyBirds protocols. Do not compare them with the paper's scores.

## Outputs and resume

```text
<output.explanations>/FunnyBirds/ResNet50/<partition-folder>/bg_full_B1000/<image-id>/
<output.evaluations>/FunnyBirds/ResNet50/<partition-folder>/bg_full_B1000/
```

Repeat the same command to resume: completed images are skipped. Individual method images are not saved by default (`--heatmaps` adds them; `--no-heatmaps` is accepted and changes nothing); the combined plots and numeric results are always kept. With `--show-gt`, the separate GT figure `<id>_gt.png` is saved only with `--gt-png`.
