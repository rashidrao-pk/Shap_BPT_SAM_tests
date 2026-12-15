"""The GPU pipeline must give the default path's YOLO scores."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src/scripts/explanations'), str(ROOT / 'src/scripts')]
torch = pytest.importorskip('torch')
pytest.importorskip('torchvision')
import yolo_gpu  # noqa: E402

WEIGHTS = next((path for path in [ROOT / 'checkpoints/yolo11s.pt', ROOT / 'src/checkpoints/yolo11s.pt'] if path.is_file()), None)


def raw_output(images=6, classes=5, boxes=400, seed=0):
    """Clustered random boxes, so that NMS has real work, in the network's [images, 4 + classes, boxes] layout."""
    rng = np.random.default_rng(seed)
    centres = rng.uniform(60, 580, (images, 12, 2))[:, rng.integers(0, 12, boxes)] + rng.normal(0, 8, (images, boxes, 2))
    sizes = rng.uniform(40, 120, (images, boxes, 2))
    scores = rng.uniform(0, 1, (images, boxes, classes)) ** 3
    scores[2] = 0  # An image without detections
    return torch.as_tensor(np.concatenate([centres, sizes, scores], 2).transpose(0, 2, 1), dtype=torch.float32)


@pytest.mark.parametrize('max_det', [300, 7])
@pytest.mark.parametrize('aggregate', ['sum', 'max'])
def test_batched_nms_matches_ultralytics(max_det, aggregate):
    nms = pytest.importorskip('ultralytics.utils.nms')
    output = raw_output()
    expected = np.zeros((6, 5))
    for row, detections in zip(expected, nms.non_max_suppression(output.clone(), .25, .7, max_det=max_det)):
        for score, label in detections[:, 4:6].tolist():
            row[int(label)] = max(row[int(label)], score) if aggregate == 'max' else row[int(label)] + score
    assert expected.sum() > 0 and not expected[2].any()
    actual = yolo_gpu.batched_scores(output, .25, .7, max_det, aggregate).numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-6)


@pytest.mark.parametrize('shape', [(426, 640), (640, 480), (333, 500), (900, 1200), (375, 500), (640, 427)])
def test_letterbox_geometry_matches_ultralytics(shape):
    augment = pytest.importorskip('ultralytics.data.augment')
    expected = augment.LetterBox((640, 640), auto=True, stride=32)(image=np.zeros((*shape, 3), np.uint8)).shape[:2]
    (height, width), (left, right, top, bottom) = yolo_gpu.letterbox_geometry(*shape, (640, 640), 32)
    assert (height + top + bottom, width + left + right) == expected


def test_signature_ignores_the_pipeline():
    from all_methods import comparison_signature
    args = dict(max_evals=10, explain_all=True)
    assert (comparison_signature(SimpleNamespace(**args, gpu_pipeline=True))
            == comparison_signature(SimpleNamespace(**args, gpu_pipeline=False))
            == comparison_signature(SimpleNamespace(**args)))  # Markers written before the option stay valid


@pytest.fixture(scope='module')
def yolo():
    if WEIGHTS is None:
        pytest.skip('yolo11s.pt not found in checkpoints/ or src/checkpoints/')
    pytest.importorskip('ultralytics')
    import OD_yolo
    OD_yolo.load_runtime_dependencies()
    return OD_yolo, OD_yolo.YOLO(str(WEIGHTS))


@pytest.mark.parametrize('background', ['full', 'black'])
def test_masked_scores_match_the_default_path(yolo, tmp_path, background):
    from PIL import Image
    od, model = yolo
    path = tmp_path / 'image.jpg'
    Image.open(ROOT / 'data/sample_images/truck.jpg').convert('RGB').resize((640, 427)).save(path)
    image, _, backgrounds, _ = od.load_image(path, torch.device('cpu'), bg_type=background)
    default = od.make_predict_yolo_masked(model, image, backgrounds)
    assert default(np.ones((1, *image.shape[:2]), bool)).sum() > .25
    predictor, message = yolo_gpu.build(model, image, backgrounds, default)
    assert predictor is not None, message
    assert predictor.difference(default, seed=1) < 1e-4
    np.testing.assert_allclose(predictor.predict_images([image, image])[1], default(np.ones((1, *image.shape[:2]), bool))[0], atol=1e-4)


def test_a_difference_keeps_the_default_path(yolo, monkeypatch):
    monkeypatch.setattr(yolo_gpu, 'DevicePredictor', lambda *a: SimpleNamespace(difference=lambda reference: .5, device='cpu'))
    predictor, message = yolo_gpu.build(None, None, None, None)
    assert predictor is None and 'off' in message
