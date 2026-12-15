"""Optional baseline comparison, with explicit method status and GT IoU panels.

References and method conventions are documented in docs/XAI/ALL_METHODS.md.
Imports of optional attribution packages are deferred until comparison mode.
"""
from contextlib import contextmanager
import copy
import importlib.util
import time
import textwrap
from pathlib import Path
from types import MethodType

import numpy as np


def add_arguments(parser):
    parser.add_argument('--explain_all', '--explain-all', action='store_true',
                        help='Compare budgeted BPT, BPT+SAM_c, SAM_c+KernelSHAP, the --extra-methods, Shap-AA and LIME')
    parser.add_argument('--gradient_based', '--gradient-based', action='store_true',
                        help='With --explain_all, also compute the gradient methods (LRP, GradCAM, IDG, GradExp, '
                             'GradShap); they come last in tables and plots')
    parser.add_argument('--bpt-budgets', '--partition-budgets', nargs='+', type=int, default=None,
                        help='Explicit manual sweep override; default is one --budget for all three methods')
    parser.add_argument('--budget-selection', type=Path,
                        help='Validated selection.json from the separate budget ablation')
    parser.add_argument('--lime-budgets', nargs='+', type=int, default=[1000],
                        help='LIME perturbation samples, not superpixel counts')
    parser.add_argument('--aa-budget', type=int, default=1000)
    parser.add_argument('--lime-segments', type=int, help='Default: 250 for MS-COCO, 100 otherwise')
    parser.add_argument('--gradient-samples', type=int, default=20)
    parser.add_argument('--idg-steps', type=int, default=50)
    parser.add_argument('--attribution-batch-size', type=int, default=4)
    parser.add_argument('--explanation-seed', type=int, default=0)
    parser.add_argument('--extra-methods', nargs='+', default=[], choices=['hshap', 'hshap-cs', 'eac'],
                        help='Extra baselines at the partition budget(s): native h-Shap, h-Shap with cycle '
                             'spinning, EAC on the compact SAM map (docs/XAI/ALL_METHODS.md)')
    parser.add_argument('--hshap-min-size', type=int, default=8, help='Smallest h-Shap quadrant side in pixels')
    parser.add_argument('--eac-mc-samples', type=int, default=2000,
                        help='Surrogate samples per concept for EAC values (no model queries)')
    parser.add_argument('--eac-estimator', choices=['eac', 'shapley'], default='eac',
                        help="eac: the released code's Bernoulli(0.5) estimator; shapley: permutation sampling")


EXTRA_OPTIONS = ['extra_methods', 'hshap_min_size', 'eac_mc_samples', 'eac_estimator']
EXTRA_PREFIX = {'hshap': 'hShap', 'hshap-cs': 'hShap-CS', 'eac': 'EAC'}
GRADIENT_METHODS = ['LRP', 'GradCAM', 'IDG', 'GradExp', 'GradShap']


def with_gradients(args):
    """A copy of args with --gradient_based on: the settings of runs made before the flag existed."""
    import argparse
    return argparse.Namespace(**{**vars(args), 'gradient_based': True})


def without_unset_gradients(values):
    """Before --gradient_based existed every --explain_all run computed the gradient methods. Dropping the flag
    when it is on keeps those runs' signatures; a run without gradients keeps gradient_based: False."""
    if values.get('gradient_based', True):
        values.pop('gradient_based', None)
    return values


def drop_gradient_rows(rows, args):
    """Rows of a finished image without the gradient methods, unless this run asks for them."""
    if getattr(args, 'gradient_based', False):
        return rows
    return [row for row in rows if row.get('method', row.get('label')) not in GRADIENT_METHODS]


def without_unused_extras(values):
    """Drop the extra-method options when none is requested, so earlier runs keep their signatures."""
    if not values.get('extra_methods'):
        for option in EXTRA_OPTIONS:
            values.pop(option, None)
    return values


def partition_budgets(args):
    return list(dict.fromkeys(args.bpt_budgets or [args.max_evals]))


def apply_budget_selection(args, runner=None):
    path = getattr(args, 'budget_selection', None)
    if path is None:
        return
    import json
    from config_paths import resolve_path
    path = resolve_path(path)
    selection = json.loads(path.read_text())
    budget = selection.get('selected_budget')
    if selection.get('status') != 'validated' or not isinstance(budget, int) or isinstance(budget, bool) or budget < 2:
        raise ValueError('The ablation did not validate a budget; inspect selection.json instead of applying it')
    if args.bpt_budgets is not None:
        raise ValueError('Use --budget-selection without a separate --partition-budgets override')
    if set(selection.get('methods', [])) != {'BPT', 'BPT+SAM_c', 'SAM_c+KernelSHAP'}:
        raise ValueError('The common budget must be validated for all three partition-based methods')
    if args.compute_auc and selection.get('auc_points') != args.auc_num_samples:
        raise ValueError('Use the AUC point count validated by the pilot')
    scopes = selection.get('scopes', [])
    attribute = (args.attribute or ('Brown_Hair' if args.target_class is None else f'class_{args.target_class}')) if runner == 'OC_CelebA' else None
    if runner and not any(scope.get('runner') == runner and scope.get('background') == args.bg_type
                          and (runner != 'OC_CelebA' or scope.get('attribute') == attribute) for scope in scopes):
        raise ValueError('This runner/background/attribute was not validated by the budget pilot; collect its pilot first')
    if getattr(args, 'kernel_shap_samples', None) not in {None, budget}:
        raise ValueError('--kernel-shap-samples conflicts with the selected common budget')
    args.max_evals = budget
    args.budget_selection = path


def validate(args):
    for name in ['bpt_budgets', 'lime_budgets']:
        values = partition_budgets(args) if name == 'bpt_budgets' else getattr(args, name)
        if not values or any(value < 2 for value in values):
            raise ValueError(f'{name} must contain budgets of at least 2')
    for name in ['gradient_samples', 'attribution_batch_size']:
        if getattr(args, name) < 1:
            raise ValueError(f'{name} must be positive')
    if args.aa_budget < 2 or (args.lime_segments is not None and args.lime_segments < 1):
        raise ValueError('--aa-budget must be at least 2 and --lime-segments must be positive')
    if args.idg_steps < 2:
        raise ValueError('--idg-steps must be at least 2')
    if getattr(args, 'gradient_based', False) and not args.explain_all:
        raise ValueError('--gradient_based adds methods to --explain_all; pass both')
    needed = ['lime'] + (['captum', 'shap'] if getattr(args, 'gradient_based', False) else [])
    missing = [module for module in needed if importlib.util.find_spec(module) is None]
    if missing:
        raise ImportError('Install comparison dependencies: python -m pip install -r requirements-xai-all.txt '
                          f'(missing: {", ".join(missing)})')


def partition_methods(args):
    """BPT, the guided BPT (tagged when its merge settings differ from v1, e.g. BPT+SAM_c@a4W2), KernelSHAP."""
    import guide_options
    return ['BPT', f'BPT+SAM_c{guide_options.method_tag(args)}', 'SAM_c+KernelSHAP']


def method_names(args):
    """Computation, table and plot order: the partition methods, h-Shap and EAC (--extra-methods), Shap-AA,
    LIME, then the gradient methods with --gradient_based."""
    extras = [method for method in EXTRA_PREFIX if method in (getattr(args, 'extra_methods', None) or [])]
    return ([f'{method}-{budget}' for method in partition_methods(args)
             for budget in partition_budgets(args)] +
            [f'{EXTRA_PREFIX[method]}-{budget}' for method in extras for budget in partition_budgets(args)] +
            [f'Shap-AA-{args.aa_budget}'] +
            [f'LIME-{budget}' for budget in dict.fromkeys(args.lime_budgets)] +
            (GRADIENT_METHODS if getattr(args, 'gradient_based', False) else []))


def grid_methods(args):
    budget = max(partition_budgets(args))
    return [f'{method}-{budget}' for method in partition_methods(args)]


def lime_segment_count(args, dataset_name):
    if args.lime_segments is not None:
        return args.lime_segments
    return 250 if str(dataset_name).replace('_', '').replace('-', '').lower() == 'mscoco' else 100


def comparison_signature(args, legacy_no_heatmaps=False):
    import hashlib
    import json
    import guide_options
    ignored = {'limit', 'image_ids', 'dry_run', 'resume', 'verbose', 'verbose_level', 'verbose_k', 'fail_fast',
               'gpu_pipeline',  # Same scores, computed faster
               'partition_sam', 'partition_folder', 'partition_strategy'}  # Part of the output folder already
    if guide_options.is_default(args):
        ignored |= set(guide_options.DEFAULTS)  # v1 merge: completion markers from before these options stay valid.
    values = without_unused_extras({key: value for key, value in vars(args).items() if key not in ignored})
    without_unset_gradients(values)
    # Figure options: the GT PNG flag is new; save_heatmaps is fixed at its old default so markers written before
    # 2026-11-20 without --no-heatmaps stay valid (OD_yolo also accepts the False variant).
    values.pop('save_gt_png', None)
    if 'save_heatmaps' in values:
        values['save_heatmaps'] = not legacy_no_heatmaps
    return hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()


class UnsupportedMethod(Exception):
    """A known architecture restriction, rather than a fabricated attribution."""


@contextmanager
def seeded(torch, seed):
    state = np.random.get_state()
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        np.random.seed(seed)
        devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)
            torch.backends.mha.set_fastpath_enabled(False)
            yield
    finally:
        np.random.set_state(state)
        torch.backends.mha.set_fastpath_enabled(fastpath)


def best_iou(heatmap, ground_truth):
    """Best threshold IoU over distinct saliency values; ties remain together.

    This is a GT-selected diagnostic, not an unbiased localization estimate.
    Ignored GT pixels are excluded from both intersection and union.
    """
    if ground_truth is None or not np.any(ground_truth['mask']):
        return None
    labels = ground_truth.get('label_map')
    ignored = ground_truth.get('ignored_labels', [1000])  # 1000: ImageNet-S; DOTA records its own.
    valid = np.ones(heatmap.shape, dtype=bool) if labels is None else ~np.isin(np.asarray(labels), ignored)
    scores = np.asarray(heatmap)[valid].ravel()
    truth = np.asarray(ground_truth['mask'], dtype=bool)[valid].ravel()
    order = np.argsort(-scores, kind='stable')
    sorted_scores, sorted_truth = scores[order], truth[order]
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(scores) - 1]
    true_positive = np.cumsum(sorted_truth)[ends]
    union = int(truth.sum()) + ends + 1 - true_positive
    ious = true_positive / np.maximum(union, 1)
    position = int(np.argmax(ious))
    threshold = float(sorted_scores[ends[position]])
    return {'best_iou': float(ious[position]), 'threshold': threshold,
            'threshold_selection': 'maximum IoU using GT on this image',
            'mask': (np.asarray(heatmap) >= threshold) & valid}


def lime_map(adapter, image, replacements, target, budget, args, dataset_name=None):
    from lime.lime_image import LimeImageExplainer
    from skimage.segmentation import slic
    requested_segments = lime_segment_count(args, dataset_name)
    segments = slic(image, n_segments=requested_segments, compactness=10,
                    start_label=0, channel_axis=-1)
    result = []
    for background in replacements:
        exp = LimeImageExplainer(random_state=args.explanation_seed).explain_instance(
            image, adapter.predict_batch, labels=(target,), top_labels=None,
            hide_color=background, num_features=len(np.unique(segments)), num_samples=budget,
            batch_size=args.model_batch_size, segmentation_fn=lambda _: segments,
            random_seed=args.explanation_seed)
        weights = dict(exp.local_exp[target])
        result.append(np.vectorize(lambda label: weights.get(int(label), 0.0))(segments))
    return np.mean(result, axis=0)[None], {'samples_per_background': budget,
                                         'background_count': len(replacements),
                                         'requested_regions': requested_segments,
                                         'regions': len(np.unique(segments)), 'segmentation': 'SLIC',
                                         'local_surrogate_r2': float(exp.score)}


def _residual_forward(self, x):
    identity = x
    out = self.relu1(self.bn1(self.conv1(x)))
    out = self.relu2(self.bn2(self.conv2(out)))
    out = self.bn3(self.conv3(out))
    if self.downsample is not None:
        identity = self.downsample(x)
    return self.relu3(self.addition(out, identity))


def lrp_model(model):
    """Independent residual nodes for Captum; preserve the scoring model."""
    import torch
    from torchvision.models.resnet import Bottleneck
    from captum.attr._utils.custom_modules import Addition_Module
    result = copy.deepcopy(model)
    if hasattr(result, 'unit13') and hasattr(result, 'model'):
        # The notebook registers units twice (named and Sequential aliases).
        # Captum needs a single traversal of each executed layer.
        class CelebaLRP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.features, self.fc = result.model, result.fc
            def forward(self, x):
                return self.fc(self.features(x).flatten(1))
        return CelebaLRP().eval()
    for module in result.modules():
        if isinstance(module, Bottleneck):
            module.relu1 = torch.nn.ReLU()
            module.relu2 = torch.nn.ReLU()
            module.relu3 = torch.nn.ReLU()
            module.addition = Addition_Module()
            # Remove the unused shared ReLU so Captum only hooks executed nodes.
            del module.relu
            module.forward = MethodType(_residual_forward, module)
        elif isinstance(module, torch.nn.ReLU):
            module.inplace = False
    return result.eval()


def vit_gradcam_layer(model, architecture):
    """Select the pre-attention norm across torchvision and HF ViT layouts."""
    if architecture == 'vit_b_16':
        return model.encoder.layers[-1].ln_1
    if architecture == 'clip_vit':
        return model.vision_model.encoder.layers[-1].layer_norm1
    # Transformers 4 uses vit.encoder.layer; newer Transformers uses vit.layers.
    backbone = getattr(model, 'vit', None)
    encoder = getattr(backbone, 'encoder', None)
    for blocks in (getattr(encoder, 'layer', None), getattr(backbone, 'layers', None)):
        if blocks is not None and len(blocks):
            norm = getattr(blocks[-1], 'layernorm_before', None)
            if norm is not None:
                return norm
    raise UnsupportedMethod('ViT GradCAM needs the last pre-attention layernorm; '
                            'neither vit.encoder.layer nor vit.layers has a supported block')


class GradientMethods:
    def __init__(self, adapter, image, replacements, args):
        import torch
        from PIL import Image
        if not hasattr(adapter, 'preprocess') or not hasattr(adapter, 'model'):
            raise UnsupportedMethod('Gradient baselines require a torchvision image classifier; detector scoring has no gradient adapter')
        self.adapter, self.args, self.torch = adapter, args, torch
        self.image = image
        self.model = adapter.model
        self.device = adapter.device
        self.x = adapter.preprocess(Image.fromarray(image)).unsqueeze(0).to(self.device)
        self.baselines = torch.stack([adapter.preprocess(Image.fromarray(background))
                                     for background in replacements]).to(self.device)
        self.forward = getattr(adapter, 'forward_tensor', None) or (lambda x: torch.softmax(self.model(x), dim=1))

    def restore(self, values):
        """Undo center crop/resize; assign zero outside the model's field of view."""
        import torchvision.transforms.functional as F
        torch = self.torch
        values = values.detach().float()
        while values.ndim > 2:
            values = values.sum(dim=0)
        crop_h, crop_w = self.x.shape[-2:]
        values = torch.nn.functional.interpolate(values[None, None], (crop_h, crop_w),
                                                  mode='bilinear', align_corners=False)[0, 0]
        if getattr(self.adapter, 'preprocessing_geometry', None) == 'resize':
            return torch.nn.functional.interpolate(values[None, None], self.image.shape[:2],
                                                    mode='bilinear', align_corners=False)[0].cpu().numpy()
        raw = torch.from_numpy(np.array(self.image)).permute(2, 0, 1).float()
        resized = F.resize(raw, self.adapter.preprocess.resize_size,
                           interpolation=self.adapter.preprocess.interpolation,
                           antialias=self.adapter.preprocess.antialias)
        rh, rw = resized.shape[-2:]
        # Torchvision center_crop rounds the half-offset, including odd sizes.
        padded_h, padded_w = max(rh, crop_h), max(rw, crop_w)
        canvas = torch.zeros((padded_h, padded_w), device=values.device)
        top, left = int(round((padded_h-crop_h)/2)), int(round((padded_w-crop_w)/2))
        canvas[top:top+crop_h, left:left+crop_w] = values
        pad_top, pad_left = (padded_h-rh)//2, (padded_w-rw)//2
        canvas = canvas[pad_top:pad_top+rh, pad_left:pad_left+rw]
        output = torch.nn.functional.interpolate(canvas[None, None], self.image.shape[:2],
                                                 mode='bilinear', align_corners=False)
        return output[0].cpu().numpy()

    def compute(self, method, target):
        torch, args = self.torch, self.args
        x = self.x.detach().requires_grad_(True)
        with torch.enable_grad(), seeded(torch, args.explanation_seed):
            if method == 'LRP':
                if getattr(self.adapter, 'name', '') not in {'resnet50', 'celeba_cnn', 'vgg16'}:
                    raise UnsupportedMethod('LRP for this architecture needs a dedicated relevance backend; no substitute map is generated')
                from captum.attr import LRP
                model = lrp_model(self.model)
                try:
                    with torch.no_grad():
                        if not torch.allclose(model(x), self.model(x), atol=1e-5, rtol=1e-4):
                            raise ValueError('LRP residual conversion changed model scores')
                    values = LRP(model).attribute(x, target=target)
                finally:
                    del model
            elif method == 'GradCAM':
                from captum.attr import LayerGradCam
                if getattr(self.adapter, 'name', '') == 'resnet50':
                    layer = self.model.layer4[-1]
                    values = LayerGradCam(self.forward, layer).attribute(x, target=target, relu_attributions=True)
                elif getattr(self.adapter, 'name', '') == 'vgg16':
                    layer = next(module for module in reversed(list(self.model.features.modules()))
                                 if isinstance(module, torch.nn.Conv2d))
                    values = LayerGradCam(self.forward, layer).attribute(x, target=target, relu_attributions=True)
                elif getattr(self.adapter, 'name', '') == 'celeba_cnn':
                    values = LayerGradCam(self.forward, self.model.unit8.conv).attribute(
                        x, target=target, relu_attributions=True)
                elif getattr(self.adapter, 'name', '') == 'efficientnet_b0_isic':
                    values = LayerGradCam(self.forward, self.model.encoder[0][-1]).attribute(
                        x, target=target, relu_attributions=True)
                elif getattr(self.adapter, 'name', '') == 'siglip_busi':
                    # SigLIP has patch tokens and mean pooling, without a CLS token.
                    layer = self.model.vision_model.encoder.layers[-1].layer_norm1
                    saved = []
                    hook = layer.register_forward_hook(lambda _, __, output: saved.append(output))
                    try:
                        score = self.forward(x)[:, target].sum()
                        features = saved[-1]
                        gradient = torch.autograd.grad(score, features)[0]
                        patch = self.model.config.vision_config.patch_size
                        height, width = self.x.shape[-2] // patch, self.x.shape[-1] // patch
                        if features.shape[1] != height * width:
                            raise UnsupportedMethod('SigLIP GradCAM patch-token geometry does not match model input')
                        weights = gradient.mean(dim=1, keepdim=True)
                        values = (features * weights).sum(dim=-1).relu().reshape(1, 1, height, width)
                    finally:
                        hook.remove()
                elif getattr(self.adapter, 'name', '') in {'vit_b_16', 'vit_kvasir', 'clip_vit'}:
                    # Patch tokens before the last attention block still influence CLS.
                    layer = vit_gradcam_layer(self.model, self.adapter.name)
                    saved = []
                    def capture(_, __, output):
                        saved.append(output)
                    hook = layer.register_forward_hook(capture)
                    try:
                        score = self.forward(x)[:, target].sum()
                        if not saved or not isinstance(saved[-1], torch.Tensor) or saved[-1].ndim != 3:
                            raise UnsupportedMethod('ViT GradCAM did not capture batch/patch/channel activations')
                        features = saved[-1]
                        gradient = torch.autograd.grad(score, features)[0]
                        patch = (self.model.config.patch_size if self.adapter.name == 'vit_kvasir'
                                 else self.model.config.vision_config.patch_size if self.adapter.name == 'clip_vit'
                                 else self.model.patch_size)
                        patch_h, patch_w = (patch, patch) if isinstance(patch, int) else patch
                        height, width = x.shape[-2]//patch_h, x.shape[-1]//patch_w
                        if features.shape[1] != height*width+1:
                            raise UnsupportedMethod('ViT GradCAM patch-token geometry does not match model input')
                        weights = gradient[:, 1:].mean(dim=1, keepdim=True)
                        values = (features[:, 1:] * weights).sum(dim=-1).relu().reshape(1, 1, height, width)
                    finally:
                        hook.remove()
                else:
                    raise UnsupportedMethod('No GradCAM target layer configured for this architecture')
            elif method == 'GradExp':
                import shap
                explainer = shap.GradientExplainer(self.forward_module(target), self.baselines,
                                                   batch_size=args.attribution_batch_size)
                values = explainer.shap_values(x, nsamples=args.gradient_samples,
                                                ranked_outputs=None, rseed=args.explanation_seed)
                if isinstance(values, list):
                    values = values[0]
                else:
                    values = np.asarray(values)[..., 0]
                values = torch.as_tensor(values, device=self.device)
            elif method == 'GradShap':
                from captum.attr import GradientShap
                # Bound memory by accumulating sample-weighted chunks.
                values = torch.zeros_like(x)
                remaining = args.gradient_samples
                while remaining:
                    count = min(remaining, args.attribution_batch_size)
                    values += GradientShap(self.forward).attribute(
                        x, baselines=self.baselines, target=target, n_samples=count, stdevs=.0001) * count
                    remaining -= count
                values /= args.gradient_samples
            elif method == 'IDG':
                values = self.idg(x, target)
            else:
                raise ValueError(method)
        self.model.zero_grad(set_to_none=True)
        return self.restore(values)

    def forward_module(self, target):
        torch, model = self.torch, self.model
        score_function = self.forward
        class ProbabilityModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = model
            def forward(self, x):
                return score_function(x)[:, target:target+1]
        return ProbabilityModel().eval()

    def idg(self, x, target):
        """Adaptive, decision-slope-weighted path gradients (IDG).

        Uses the published decision-slope sampling strategy, with guards for
        constant scores and partial batches. Empty intervals keep their position.
        """
        torch, args = self.torch, self.args
        steps = args.idg_steps
        total = torch.zeros_like(x)
        for baseline in self.baselines:
            baseline = baseline[None]
            difference = x.detach() - baseline
            grid = torch.linspace(0, 1, steps, device=x.device)
            with torch.no_grad():
                scores = torch.cat([self.forward(baseline + grid[i:i+args.attribution_batch_size, None, None, None] * difference)[:, target]
                                    for i in range(0, steps, args.attribution_batch_size)])
            slopes = torch.cat([scores.new_zeros(1), scores.diff() * (steps-1)])
            allocation = slopes - slopes.min()
            allocation[0] = 0
            if float(allocation.sum()) < 1e-12:
                allocation = torch.ones_like(allocation)
                allocation[0] = 0
            expected = allocation / allocation.sum() * steps
            counts = expected.floor().long()
            remainder = steps - int(counts.sum())
            counts[torch.argsort(expected-counts, descending=True)[:remainder]] += 1
            alphas, widths = [], []
            for index in range(1, steps):
                count = int(counts[index])
                if count:
                    alphas.append((index-1 + torch.arange(count, device=x.device)/count)/(steps-1))
                    widths.append(torch.full((count,), 1/((steps-1)*count), device=x.device))
            alphas, widths = torch.cat(alphas), torch.cat(widths)
            gradients, decisions = [], []
            for start in range(0, len(alphas), args.attribution_batch_size):
                points = (baseline + alphas[start:start+args.attribution_batch_size, None, None, None] * difference).detach().requires_grad_(True)
                score = self.forward(points)[:, target]
                gradients.append(torch.autograd.grad(score.sum(), points)[0].detach())
                decisions.append(score.detach())
            decisions = torch.cat(decisions)
            local_slopes = torch.cat([decisions.new_zeros(1), decisions.diff()/alphas.diff().clamp_min(1e-12)])
            weighted = torch.cat(gradients) * (local_slopes*widths)[:, None, None, None]
            total += weighted.mean(dim=0, keepdim=True) * difference
        return total / len(self.baselines)


def compute_extra(runtime, args, adapter, image, replacements, explainer, tree, target,
                  labels=None, predict=None, dataset_name=None):
    """Yield name, map, status, seconds for every requested baseline."""
    gradients = None
    gradient_error = None
    sam_tree = None
    names = method_names(args)
    for index, name in enumerate(names, 1):
        show_progress = getattr(args, 'verbose_level', 'low') != 'low'
        if show_progress:
            print(f'Method {index}/{len(names)}: {name} starting', flush=True)
        started = time.perf_counter()
        import xai_timing
        timer = xai_timing.current()
        # Gradient methods run their forward/backward passes on the device inside this step.
        timer.begin(f'method:{name}', 'gpu' if name in GRADIENT_METHODS else 'mixed')
        info = {'status': 'complete'}
        try:
            if name.startswith(('BPT-', 'BPT+SAM_c-', 'BPT+SAM_c@', 'SAM_c+KernelSHAP-', 'Shap-AA-')):
                method, budget = name.rsplit('-', 1)
                budget = int(budget)
                if method == 'SAM_c+KernelSHAP':
                    if labels is None or predict is None:
                        raise ValueError('SAM KernelSHAP requires saved SAM_c labels and masked prediction')
                    if len(np.unique(labels)) == 1:
                        values = np.full((1, *labels.shape), float(explainer.base_nuN[0])-float(explainer.base_nu0[0]))
                    else:
                        values = runtime.utx.kernel_shap_partition_regions(
                            predict, labels, target, n_samples=budget,
                            batch_size=args.kernel_shap_batch_size or args.eval_batch_size,
                            seed=args.explanation_seed)
                else:
                    if method.split('@')[0] == 'BPT+SAM_c':
                        import guide_options
                        if labels is None:
                            raise ValueError('BPT+SAM_c requires saved SAM_c labels')
                        if sam_tree is None:
                            with timer.step('build_bpt_guided', 'cpu'):
                                sam_tree = runtime.shap_bpt.build_bpt_from_image(image, prebuilt_partitions=labels,
                                                                                 **guide_options.tree_kwargs(args))
                        selected_tree = sam_tree
                        info['guide'] = guide_options.settings(args)
                    elif method == 'BPT':
                        if tree is None:
                            tree = runtime.shap_bpt.build_bpt_from_image(image)
                        selected_tree = tree
                    else:
                        selected_tree = None
                    values = explainer.explain_instance(budget, bpt=selected_tree,
                                                        method='AA' if method == 'Shap-AA' else 'BPT',
                                                        batch_size=args.eval_batch_size)
                info['budget'] = budget
            elif name.startswith(('hShap-', 'EAC-')):
                method, budget = name.rsplit('-', 1)
                if predict is None:
                    raise ValueError(f'{method} requires the masked predictor')
                if method == 'EAC':
                    import eac_native
                    if labels is None:
                        raise ValueError('EAC uses the compact SAM map as its concepts')
                    values, details = eac_native.explain(
                        predict, labels, target, int(budget), mc_samples=args.eac_mc_samples,
                        estimator=args.eac_estimator, batch_size=args.eval_batch_size, seed=args.explanation_seed)
                else:
                    import hshap_native
                    explain = (hshap_native.explain_cycle_spinning if method == 'hShap-CS'
                               else hshap_native.explain_budgeted)
                    values, details = explain(predict, target, image.shape[:2], int(budget),
                                              min_size=args.hshap_min_size)
                values = values[None]
                info.update(details)
            elif name.startswith('LIME-'):
                values, details = lime_map(adapter, image, replacements, target, int(name.split('-')[1]), args,
                                           dataset_name=dataset_name)
                info.update(details)
            else:
                if gradient_error:
                    raise UnsupportedMethod(gradient_error)
                if gradients is None:
                    try:
                        gradients = GradientMethods(adapter, image, replacements, args)
                    except UnsupportedMethod as error:
                        gradient_error = str(error)
                        raise
                values = gradients.compute(name, target)
                info.update(score='logit' if name == 'LRP' or getattr(adapter, 'score_type', '') == 'attribute logit' else 'classification probability',
                            reduction='signed sum over input channels',
                            alignment='inverse direct resize' if getattr(adapter, 'preprocessing_geometry', None) == 'resize' else 'inverse model resize and center crop; zero outside crop')
            values = np.asarray(values, dtype=float)
            if values.shape != (1, *image.shape[:2]) or not np.isfinite(values).all():
                raise ValueError(f'{name}: invalid attribution map {values.shape}')
        except UnsupportedMethod as error:
            values = None
            info = {'status': 'unsupported', 'reason': str(error)}
        elapsed = time.perf_counter()-started
        timer.end()
        if show_progress:
            print(f"Method {index}/{len(names)}: {name} {info['status']} ({elapsed:.1f}s)", flush=True)
        yield name, values, info, elapsed


def comparison_plot(runtime, image, attributions, prediction, output, ground_truth, statuses):
    """Scrollable heatmaps and oracle-threshold GT overlap, like the notebook."""
    plt = runtime.plt
    names = list(statuses)
    columns = 1 + len(names)
    has_gt = ground_truth is not None and np.any(ground_truth['mask'])
    rows = 2 if has_gt else 1
    fig, axes = plt.subplots(rows, columns, figsize=(2.1*columns, 2.5*rows), squeeze=False)
    iou_results = {}
    try:
        for row in axes:
            row[0].imshow(image)
            row[0].set_title('Input')
        offset = 1
        for column, name in enumerate(names, offset):
            heatmap = attributions.get(name)
            ax = axes[0, column]
            ax.set_title(name, fontsize=10)
            if heatmap is None:
                for row in axes:
                    row[column].text(.5, .5, statuses[name]['status'] + '\n' + textwrap.fill(statuses[name].get('reason', ''), 25),
                                     ha='center', va='center', wrap=True, fontsize=7,
                                     transform=row[column].transAxes)
                continue
            heatmap = np.asarray(heatmap)[0]
            from attribution_visuals import notebook_style, draw_gt_boundaries
            ax.imshow(heatmap, origin='upper', **notebook_style(heatmap))
            if has_gt:
                mask = np.asarray(ground_truth['mask'], dtype=bool)
                draw_gt_boundaries(ax, ground_truth)
                result = best_iou(heatmap, ground_truth)
                selected = result.pop('mask')
                iou_results[name] = result
                # TP blue, FP orange, FN magenta, TN white.
                overlap = np.ones((*mask.shape, 3))
                overlap[selected & mask] = [0, .15, 1]
                overlap[selected & ~mask] = [1, .55, 0]
                overlap[~selected & mask] = [1, 0, 1]
                axes[1, column].imshow(overlap)
                axes[1, column].set_title(f"Best IoU: {result['best_iou']:.3f}", fontsize=9)
        if has_gt:
            from ground_truth import draw_semantic_legend
            draw_semantic_legend(axes[0, 0], ground_truth, inside=True)
        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
        top = (prediction.get('top_k_classes') or [{}])[0]
        top_text = top.get('class_name', 'unavailable')
        if 'confidence' in top:
            top_text += f" ({float(top['confidence']):.4f})"
        fig.suptitle(f"Top predicted: {top_text} | Explained: {prediction['explained_class']}" +
                     (' | IoU thresholds selected using GT' if has_gt else ''), fontsize=11)
        fig.subplots_adjust(left=.008, right=.992, bottom=.04, top=.85, wspace=.12, hspace=.35)
        fig.savefig(output, dpi=130)
    finally:
        plt.close(fig)
    return iou_results
