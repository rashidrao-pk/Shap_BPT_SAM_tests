"""YOLO scores of masked images computed entirely on the model's device (OD_yolo --gpu-pipeline).

The default path builds every masked image with NumPy, letterboxes it with OpenCV, uploads it, runs the network and
then does NMS and score extraction image by image. Here only the boolean masks are uploaded: composition,
letterbox, normalisation, network, NMS and the per-class score sums run as batched tensor operations, and one
[masks x classes] array comes back.

The steps follow Ultralytics' detection predictor: the same fused network, confidence / IoU thresholds, maximum
detections and padding. Images whose longer side is already 640 pixels (most of MS-COCO) are only padded, so the
network gets the same input. Others are resized here: byte images with OpenCV's integer arithmetic (the
same values), floating-point images with torch (equal up to rounding). Newer Ultralytics versions convert
floating-point images to bytes before anything else, and so does this module when the installed version does.
`build` compares both paths on the actual image, and the runner falls back to the default path if they differ.
"""
import numpy as np

PADDING = 114      # Ultralytics' letterbox colour
CLASS_OFFSET = 7680  # Ultralytics' max_wh: keeps boxes of different classes apart in NMS
TOLERANCE = 1e-3


class Unsupported(Exception):
    """The loaded model or its prediction settings need the default path."""


def letterbox_geometry(height, width, size, stride):
    """((new height, new width), (left, right, top, bottom)) of Ultralytics' minimum-rectangle letterbox."""
    ratio = min(size[0] / height, size[1] / width)
    new_h, new_w = round(height * ratio), round(width * ratio)
    pad_h, pad_w = (size[0] - new_h) % stride / 2, (size[1] - new_w) % stride / 2
    return (new_h, new_w), (round(pad_w - .1), round(pad_w + .1), round(pad_h - .1), round(pad_h + .1))


def converts_to_bytes():
    """Whether the installed Ultralytics truncates floating-point images to uint8 (8.4 does, 8.3 does not)."""
    try:
        from ultralytics.data.loaders import LoadPilAndNumpy
        return np.asarray(LoadPilAndNumpy._single_check(np.full((2, 2, 3), 1.7))).dtype == np.uint8
    except Exception:  # Unknown version: the score check decides
        return False


def resize_bytes(images, height, width):
    """cv2.resize(..., INTER_LINEAR) for whole values 0-255 in [n, 3, H, W], with its 11-bit integer weights."""
    import torch

    def axis(old, new, border_weights):
        position = ((np.arange(new) + .5) * (old / new) - .5).astype(np.float32)
        first = np.floor(position).astype(np.int64)
        fraction = position - first
        if not border_weights:  # OpenCV resets them for columns but not for rows, which changes the rounding
            fraction[(first < 0) | (first >= old - 1)] = 0
        second, first = (first + 1).clip(0, old - 1), first.clip(0, old - 1)
        weights = np.rint((1 - fraction) * 2048), np.rint(fraction * 2048)
        return [torch.from_numpy(array).to(images.device) for array in
                (first, second, *(weight.astype(np.int32) for weight in weights))]

    left, right, left_weight, right_weight = axis(images.shape[3], width, False)
    top, bottom, top_weight, bottom_weight = axis(images.shape[2], height, True)
    values = images.int()
    rows = (values[..., left] * left_weight + values[..., right] * right_weight) >> 4
    out = (((rows[:, :, top] * top_weight[:, None]) >> 16) + ((rows[:, :, bottom] * bottom_weight[:, None]) >> 16) + 2) >> 2
    return out.clamp(0, 255).float()


def batched_scores(prediction, conf, iou, max_det, aggregate='sum'):
    """[images x classes] detection scores from raw YOLO output [images, 4 + classes, boxes].

    Same rules as ultralytics non_max_suppression (best class per box, NMS within a class), with one NMS call for
    the whole batch: boxes of different images are moved apart, in double precision so that no coordinate is rounded.
    """
    import torch
    from torchvision.ops import nms
    images, classes = prediction.shape[0], prediction.shape[1] - 4
    best, label = prediction[:, 4:].max(1)
    image, box = torch.where(best > conf)
    device = prediction.device
    cpu = device.type == 'mps'  # MPS has no double precision
    score, label = best[image, box], label[image, box]
    xywh = prediction[image, :4, box]
    half = xywh[:, 2:] / 2
    corners = torch.cat([xywh[:, :2] - half, xywh[:, :2] + half], 1) + label[:, None].to(xywh.dtype) * CLASS_OFFSET
    if cpu:
        image, label, score, corners = image.cpu(), label.cpu(), score.cpu(), corners.cpu()
    shift = image.double()[:, None] * CLASS_OFFSET * (classes + 2)
    kept = nms(corners.double() + shift, score.double(), iou)  # Sorted by score
    image, label, score = image[kept], label[kept], score[kept].double()
    counts = torch.bincount(image, minlength=images)
    if len(kept) and int(counts.max()) > max_det:
        order = torch.argsort(image, stable=True)
        starts = torch.cumsum(counts, 0) - counts
        rank = torch.arange(len(order), device=order.device) - starts[image[order]]
        order = order[rank < max_det]
        image, label, score = image[order], label[order], score[order]
    out = torch.zeros(images * classes, dtype=torch.float64, device=score.device)
    index = image * classes + label
    if aggregate == 'max':
        out.scatter_reduce_(0, index, score, reduce='amax')
    else:
        out.index_add_(0, index, score)
    return out.view(images, classes)


class DevicePredictor:
    """Masked prediction for one image; `predict(masks)` replaces OD_yolo's predict_yolo_masked."""

    def __init__(self, model, image, backgrounds, aggregate='sum'):
        import torch
        self.torch, self.aggregate = torch, aggregate
        predictor = model.predictor
        if predictor is None or predictor.model is None:
            raise Unsupported('run one normal prediction first')
        args, self.network = predictor.args, predictor.model
        # Ultralytics 8.4 renamed some of these (args.half -> quantize, network.pt -> network.format == 'pt').
        native = getattr(self.network, 'pt', False) or getattr(self.network, 'format', None) == 'pt'
        if (args.task != 'detect' or args.classes is not None or args.agnostic_nms or args.augment or not args.rect
                or getattr(args, 'tile', None) or getattr(predictor, 'scale_fill', False) or not native
                or getattr(self.network, 'fp16', False) or getattr(self.network, 'end2end', False)):
            raise Unsupported('only plain PyTorch detection models with default prediction settings')
        self.conf, self.iou, self.max_det = args.conf, args.iou, args.max_det
        self.device = predictor.device
        size, stride = predictor.imgsz, int(self.network.stride)
        size = (size, size) if isinstance(size, int) else tuple(size)
        self.shape = image.shape[:2]
        self.resized, self.padding = letterbox_geometry(*self.shape, size, stride)
        # Blurred (and so full) backgrounds are floating point, and so are the images composed with them.
        backgrounds = np.asarray(backgrounds)
        self.truncate = converts_to_bytes()
        self.byte_images = self.truncate or np.result_type(image, backgrounds) == np.uint8
        self.image = self._upload(image[None])
        self.backgrounds = self._upload(backgrounds)

    def _upload(self, images):
        """[n, H, W, RGB] array -> [n, RGB, H, W] float tensor, values 0-255."""
        images = np.asarray(images)
        if self.truncate and images.dtype.kind == 'f':  # Before float32, which could round 99.999... up to 100
            images = images.astype(np.uint8)
        array = np.ascontiguousarray(images.transpose(0, 3, 1, 2), dtype=np.float32)
        return self.torch.from_numpy(array).to(self.device)

    def _scores(self, images, byte_images):
        """Letterbox, network, NMS and class scores for [n, 3, H, W] images with values 0-255.
        byte_images: the default path resizes uint8 images, so a resize gives whole values again."""
        functional = self.torch.nn.functional
        if self.resized != self.shape:
            if byte_images:
                images = resize_bytes(images, *self.resized)
            else:
                images = functional.interpolate(images, size=self.resized, mode='bilinear', align_corners=False)
        images = functional.pad(images, self.padding, value=PADDING) / 255
        output = self.network(images)
        output = output[0] if isinstance(output, (list, tuple)) else output
        if output.ndim != 3 or output.shape[-1] == 6:
            raise Unsupported(f'unexpected network output {tuple(output.shape)}')
        return batched_scores(output, self.conf, self.iou, self.max_det, self.aggregate)

    def predict(self, masks, verbose=False):
        """Mean class scores over the backgrounds for boolean masks [n, H, W] (True keeps the image)."""
        torch = self.torch
        import xai_timing
        timer = xai_timing.current()
        count, replacements = len(masks), len(self.backgrounds)
        timer.count('coalitions', count)
        timer.count('model_images', count * replacements)
        timer.count('model_calls')
        with timer.step('yolo.masked_batch (GPU)', 'gpu'), torch.inference_mode():
            masks = torch.from_numpy(np.ascontiguousarray(masks, dtype=bool)).to(self.device)
            images = torch.where(masks[:, None, None], self.image[None], self.backgrounds[None])
            scores = self._scores(images.flatten(0, 1), self.byte_images)
            return scores.view(count, replacements, -1).mean(1).cpu().numpy()

    def predict_images(self, images):
        """Class scores of complete images (LIME composes its own), all of this image's size."""
        torch = self.torch
        import xai_timing
        timer = xai_timing.current()
        images = np.asarray(images)
        timer.count('model_images', len(images))
        timer.count('model_calls')
        with timer.step('yolo.image_batch (GPU)', 'gpu'), torch.inference_mode():
            return self._scores(self._upload(images), self.truncate or images.dtype == np.uint8).cpu().numpy()

    def difference(self, reference, seed=0):
        """Largest score difference from the default path on the full, the empty and six random-block masks."""
        rng = np.random.default_rng(seed)
        height, width = self.shape
        blocks = rng.random((6, 8, 8)) < np.linspace(.2, .8, 6)[:, None, None]
        rows, columns = np.arange(height) * 8 // height, np.arange(width) * 8 // width
        masks = np.concatenate([np.ones((1, height, width), bool), np.zeros((1, height, width), bool),
                                blocks[:, rows][:, :, columns]])
        return float(np.abs(self.predict(masks) - reference(masks)).max())


def build(model, image, backgrounds, reference, aggregate='sum'):
    """(predictor or None, message). None when the fast path is unsupported, fails or differs from `reference`."""
    try:
        predictor = DevicePredictor(model, image, backgrounds, aggregate)
        difference = predictor.difference(reference)
    except Unsupported as error:
        return None, f'YOLO GPU pipeline off: {error}'
    except Exception as error:  # E.g. another Ultralytics version: the default path still works
        return None, f'YOLO GPU pipeline off, using the default path: {type(error).__name__}: {str(error).strip()[:300]}'
    if difference > TOLERANCE:
        return None, f'YOLO GPU pipeline off for this image: scores differ by {difference:.2g} (limit {TOLERANCE:g})'
    return predictor, (f'YOLO GPU pipeline on ({predictor.device}): largest score difference {difference:.1g} '
                       f'(conf {predictor.conf}, NMS IoU {predictor.iou}, max detections {predictor.max_det})')
