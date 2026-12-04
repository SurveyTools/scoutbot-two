# -*- coding: utf-8 -*-
"""Equivalence of scoutbot's batched sliced_predict with SAHI's get_sliced_prediction.

A fake detector finds coloured blobs in each tile, so no model is needed and
blobs that straddle tile overlaps exercise the shift-and-merge path for real.
"""

from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image
from sahi.models.base import DetectionModel
from sahi.predict import get_sliced_prediction
from sahi.prediction import ObjectPrediction
from sahi.slicing import get_slice_bboxes
from sahi.utils.compatibility import fix_full_shape_list, fix_shift_amount_list

from scoutbot.tile_batched.sliced import sliced_predict

SLICE = dict(
    slice_height=512, slice_width=512, overlap_height_ratio=0.25, overlap_width_ratio=0.25
)


class BlobDetector(DetectionModel):
    """Reports one box per blob id (red channel) present in a tile."""

    def __init__(self, confidence_threshold=0.45):
        super().__init__(
            confidence_threshold=confidence_threshold,
            category_mapping={'0': 'animal', '1': 'other'},
            load_at_init=False,
            device='cpu',
        )
        self.calls: list = []

    def load_model(self):
        pass

    def perform_inference(self, images):
        if isinstance(images, np.ndarray):
            images = [images]
        self.calls.append(images)
        preds = []
        for tile in images:
            dets = []
            red = tile[..., 0]
            for blob_id in np.unique(red[red > 0]):
                ys, xs = np.nonzero(red == blob_id)
                score = (int(blob_id) % 97 + 2) / 100  # 0.02 .. 0.98
                if score >= self.confidence_threshold:
                    box = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
                    dets.append(([int(v) for v in box], score, int(blob_id) % 2))
            preds.append(dets)
        self._original_predictions = preds

    def _create_object_prediction_list_from_original_predictions(
        self, shift_amount_list=[[0, 0]], full_shape_list=None
    ):
        shift_amount_list = fix_shift_amount_list(shift_amount_list)
        full_shape_list = fix_full_shape_list(full_shape_list)
        self._object_prediction_list_per_image = [
            [
                ObjectPrediction(
                    bbox=box,
                    category_id=cls,
                    category_name=self.category_mapping[str(cls)],
                    score=score,
                    shift_amount=shift_amount_list[k],
                    full_shape=None if full_shape_list is None else full_shape_list[k],
                )
                for box, score, cls in dets
            ]
            for k, dets in enumerate(self._original_predictions)
        ]


def _blob_image(width, height, n_blobs, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[..., 1:] = 40
    for blob_id in range(1, n_blobs + 1):
        w, h = rng.integers(8, 70, size=2)
        x, y = rng.integers(0, max(1, width - w)), rng.integers(0, max(1, height - h))
        arr[y : y + h, x : x + w, 0] = blob_id
    # Pin blobs across the first vertical and horizontal tile overlaps (384..512).
    if width > 520 and height > 520 and n_blobs:
        arr[100:140, 370:530, 0] = 200
        arr[370:530, 100:140, 0] = 151
    return arr


def _key(prediction_list):
    return [
        (
            tuple(round(float(v), 6) for v in p.bbox.to_xyxy()),
            round(float(p.score.value), 6),
            p.category.id,
        )
        for p in prediction_list
    ]


def _both(image, *, conf, standard, agnostic, batch_size):
    sahi_result = get_sliced_prediction(
        image=image,
        detection_model=BlobDetector(conf),
        perform_standard_pred=standard,
        postprocess_class_agnostic=agnostic,
        verbose=0,
        **SLICE,
    )
    ours_model = BlobDetector(conf)
    ours = sliced_predict(
        image,
        ours_model,
        perform_standard_pred=standard,
        postprocess_class_agnostic=agnostic,
        batch_size=batch_size,
        **SLICE,
    )
    return (
        _key(sahi_result.object_prediction_list),
        _key(ours.object_prediction_list),
        ours_model,
    )


CASES = {
    # name: (width, height, n_blobs, conf, standard_pred, batch_size)
    'straddling_overlaps': (1500, 1000, 60, 0.45, False, 7),
    'standard_pred': (1500, 1000, 60, 0.45, True, 7),
    'low_confidence': (1500, 1000, 60, 0.05, False, 7),
    'zero_detections': (1500, 1000, 0, 0.45, False, 7),
    'smaller_than_one_slice': (300, 200, 6, 0.03, True, 7),
    'uneven_chunks_batch_1': (1100, 700, 30, 0.3, False, 1),
    'uneven_chunks_batch_5': (1100, 700, 30, 0.3, False, 5),
    'one_chunk': (1100, 700, 30, 0.3, False, 1000),
}


@pytest.mark.parametrize('agnostic', [True, False])
@pytest.mark.parametrize('case', list(CASES))
def test_matches_sahi(case, agnostic, tmp_path):
    width, height, n_blobs, conf, standard, batch_size = CASES[case]
    path = tmp_path / f'{case}.png'
    Image.fromarray(_blob_image(width, height, n_blobs)).save(path)

    expected, got, _ = _both(
        str(path), conf=conf, standard=standard, agnostic=agnostic, batch_size=batch_size
    )

    assert got == expected
    if n_blobs and case != 'zero_detections':
        assert expected, 'case must actually produce detections'


def test_exif_orientation_is_applied_like_sahi(tmp_path):
    path = tmp_path / 'rotated.jpg'
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW on display
    Image.fromarray(_blob_image(1200, 800, 40)).save(path, exif=exif, quality=100)

    expected, got, _ = _both(
        str(path), conf=0.3, standard=False, agnostic=True, batch_size=4
    )

    assert got == expected and expected


def test_chunks_are_bounded_views_covering_every_tile(tmp_path):
    path = tmp_path / 'img.png'
    Image.fromarray(_blob_image(1500, 1000, 20)).save(path)
    model = BlobDetector(0.3)

    sliced_predict(
        str(path),
        model,
        perform_standard_pred=False,
        postprocess_class_agnostic=True,
        batch_size=4,
        **SLICE,
    )

    expected_tiles = len(get_slice_bboxes(1000, 1500, **SLICE))
    assert sum(len(c) for c in model.calls) == expected_tiles
    assert all(len(c) <= 4 for c in model.calls)
    # Views into the decoded image: sliced_predict adds no per-tile copies.
    assert all(not tile.flags.owndata for c in model.calls for tile in c)


def test_coreml_model_is_batched_like_any_other(tmp_path):
    # Core ML runs through scoutbot's own runner, which takes a batch.
    path = tmp_path / 'img.png'
    Image.fromarray(_blob_image(1100, 700, 10)).save(path)
    model = BlobDetector(0.3)
    model._coreml = True

    sliced_predict(
        str(path),
        model,
        perform_standard_pred=False,
        postprocess_class_agnostic=True,
        batch_size=64,
        **SLICE,
    )

    assert [len(c) for c in model.calls] == [len(get_slice_bboxes(700, 1100, **SLICE))]


@pytest.fixture
def sahi_ultralytics_model():
    # SAHI's own detector, as a caller might pass to pipeline(); its
    # perform_inference takes one array, never a list. Random weights from the
    # architecture YAML: offline, and enough to exercise the call contract.
    from sahi.models.ultralytics import UltralyticsDetectionModel
    from ultralytics import YOLO

    return UltralyticsDetectionModel(
        model=YOLO('yolov8n.yaml'), confidence_threshold=0.45, device='cpu'
    )


def test_sahi_ultralytics_model_one_tile_per_call(tmp_path, sahi_ultralytics_model):
    path = tmp_path / 'img.png'
    Image.fromarray(_blob_image(1100, 700, 10)).save(path)
    common = dict(perform_standard_pred=False, postprocess_class_agnostic=True, **SLICE)

    expected = get_sliced_prediction(
        image=str(path), detection_model=sahi_ultralytics_model, verbose=0, **common
    )
    got = sliced_predict(str(path), sahi_ultralytics_model, batch_size=1, **common)

    assert _key(got.object_prediction_list) == _key(expected.object_prediction_list)


def test_pipeline_accepts_a_sahi_ultralytics_model(tmp_path, sahi_ultralytics_model):
    import scoutbot

    path = tmp_path / 'img.png'
    Image.fromarray(_blob_image(1100, 700, 10)).save(path)

    wic, detections = scoutbot.pipeline(
        str(path), batched_detection_model=sahi_ultralytics_model
    )

    assert isinstance(detections, list)


def test_image_is_decoded_once(tmp_path):
    path = tmp_path / 'img.png'
    Image.fromarray(_blob_image(1100, 700, 10)).save(path)
    real_open = Image.open
    opened: list = []

    def counting_open(*args, **kwargs):
        opened.append(args[0])
        return real_open(*args, **kwargs)

    with patch.object(Image, 'open', counting_open):
        sliced_predict(
            str(path),
            BlobDetector(0.3),
            perform_standard_pred=False,
            postprocess_class_agnostic=True,
            batch_size=8,
            **SLICE,
        )

    assert len(opened) == 1


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def assert_detection_parity(expected, got, *, min_iou=0.9, max_dconf=0.01):
    """Same count; every expected box matched (same label) at IoU >= min_iou, |dconf| <= max_dconf."""
    exp = [(p.bbox.to_xyxy(), float(p.score.value), p.category.name) for p in expected]
    rest = [(p.bbox.to_xyxy(), float(p.score.value), p.category.name) for p in got]
    assert len(rest) == len(exp), f'{len(exp)} expected vs {len(rest)} got'
    for box, conf, label in exp:
        scored = [(_iou(box, r[0]), i) for i, r in enumerate(rest) if r[2] == label]
        assert scored, f'no {label} left to match {box}'
        best_iou, best = max(scored)
        assert best_iou >= min_iou, f'{box} best IoU {best_iou:.3f}'
        assert abs(rest[best][1] - conf) <= max_dconf, (
            f'{box} conf {conf} vs {rest[best][1]}'
        )
        rest.pop(best)


def _device_available(device):
    import torch

    if device == 'mps':
        return torch.backends.mps.is_available()
    if device.startswith('cuda'):
        return torch.cuda.is_available()
    return True


@pytest.mark.slow
@pytest.mark.parametrize(
    'config,device',
    [('v3', 'cpu'), ('v3', 'mps'), ('v3', 'cuda:0'), ('v3-coreml', 'cpu')],
)
def test_real_image_parity_with_sahi(config, device, real_image):
    import sys

    from scoutbot import model_store
    from scoutbot.tile_batched.main import Yolov8DetectionModel

    if config.endswith('coreml'):
        if sys.platform != 'darwin':
            pytest.skip('Core ML runs only on macOS')
        cfg = model_store.CONFIGS[config]
        model_path = model_store.CACHE_DIR / str(cfg['name'])
        if not model_path.exists():
            pytest.skip(f'{config} bundle absent (run: scoutbot export-coreml)')
    elif not _device_available(device):
        pytest.skip(f'{device} unavailable')
    else:
        model_path = model_store.fetch(config=config)

    model = Yolov8DetectionModel(
        model_path=str(model_path), confidence_threshold=0.45, device=device
    )
    common = dict(perform_standard_pred=False, postprocess_class_agnostic=True, **SLICE)
    expected = get_sliced_prediction(
        image=real_image, detection_model=model, verbose=0, **common
    )
    got = sliced_predict(real_image, model, batch_size=128, **common)

    assert_detection_parity(expected.object_prediction_list, got.object_prediction_list)
