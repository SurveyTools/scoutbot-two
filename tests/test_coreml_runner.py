# -*- coding: utf-8 -*-
"""Tests for scoutbot.tile_batched.coreml_runner (coremltools mocked; no model needed)."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

IMGSZ = 64
NC = 3
ANCHORS = 4


def _spec(
    *,
    input_name='img_in',
    outputs=(('var_out', [1, 4 + NC, ANCHORS]),),
    names=None,
    args="{'batch': 1, 'nms': False}",
):
    names = names if names is not None else "{0: 'detection', 1: 'elephant', 2: 'kob'}"
    image_type = SimpleNamespace(width=IMGSZ, height=IMGSZ)
    spec = SimpleNamespace(
        description=SimpleNamespace(
            input=[
                SimpleNamespace(
                    name=input_name, type=SimpleNamespace(imageType=image_type)
                )
            ],
            output=[
                SimpleNamespace(
                    name=name,
                    type=SimpleNamespace(multiArrayType=SimpleNamespace(shape=shape)),
                )
                for name, shape in outputs
            ],
            metadata=SimpleNamespace(
                userDefined={'names': names, 'args': args, 'task': 'detect'}
            ),
        )
    )
    return spec


def _raw(boxes):
    """Raw (1, 4+nc, A) output; boxes = [(cx, cy, w, h, cls, score), ...] one per anchor."""
    out = np.zeros((1, 4 + NC, ANCHORS), dtype=np.float32)
    for a, (cx, cy, w, h, cls, score) in enumerate(boxes):
        out[0, :4, a] = (cx, cy, w, h)
        out[0, 4 + cls, a] = score
    return out


class FakeCoreML:
    """Stands in for coremltools: records compute units, inputs and returns canned outputs."""

    def __init__(self, spec, raw_for_tile=None):
        self.spec = spec
        self.raw_for_tile = raw_for_tile or (lambda image: _raw([]))
        self.loaded_with = None
        self.inputs: list = []
        self.module = MagicMock()
        self.module.ComputeUnit = SimpleNamespace(
            CPU_AND_NE='CPU_AND_NE',
            CPU_AND_GPU='CPU_AND_GPU',
            ALL='ALL',
            CPU_ONLY='CPU_ONLY',
        )
        self.module.models.MLModel.side_effect = self._load

    def _load(self, path, compute_units=None, **kwargs):
        self.loaded_with = compute_units
        model = MagicMock()
        model.get_spec.return_value = self.spec
        out_name = self.spec.description.output[0].name

        def predict(batch):
            self.inputs.extend(batch)
            in_name = self.spec.description.input[0].name
            return [{out_name: self.raw_for_tile(item[in_name])} for item in batch]

        model.predict.side_effect = predict
        return model


def _runner(fake, **kwargs):
    from scoutbot.tile_batched.coreml_runner import CoreMLTileRunner

    with patch.dict(sys.modules, {'coremltools': fake.module}):
        return CoreMLTileRunner('/fake/model.mlpackage', **kwargs)


def _tiles(n, size=IMGSZ):
    return [np.full((size, size, 3), k, dtype=np.uint8) for k in range(n)]


class TestSpecContract:
    def test_names_and_io_come_from_the_spec(self):
        fake = FakeCoreML(_spec())
        runner = _runner(fake)

        assert runner.names == {0: 'detection', 1: 'elephant', 2: 'kob'}
        assert runner.task == 'detect'
        runner.predict(_tiles(2))
        assert all(set(item) == {'img_in'} for item in fake.inputs)

    def test_two_outputs_raise(self):
        spec = _spec(outputs=(('a', [1, 7, 4]), ('b', [1, 7, 4])))
        with pytest.raises(ValueError, match='exactly one output'):
            _runner(FakeCoreML(spec))

    def test_unexpected_output_shape_raises(self):
        with pytest.raises(ValueError, match='shape'):
            _runner(FakeCoreML(_spec(outputs=(('o', [4 + NC, ANCHORS]),))))

    def test_names_must_match_class_count(self):
        spec = _spec(names="{0: 'detection', 1: 'elephant'}")
        with pytest.raises(ValueError, match='2 names.*3 classes'):
            _runner(FakeCoreML(spec))

    def test_built_in_nms_raises(self):
        with pytest.raises(ValueError, match='NMS'):
            _runner(FakeCoreML(_spec(args="{'batch': 1, 'nms': True}")))


class TestPredict:
    def test_one_result_per_tile_for_many_tiles(self):
        runner = _runner(FakeCoreML(_spec()))

        results = runner.predict(_tiles(5))

        assert len(results) == 5

    def test_tiles_reach_the_model_as_rgb_pil_images(self):
        fake = FakeCoreML(_spec())
        runner = _runner(fake)
        tile = np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8)
        tile[..., 0] = 200  # red

        runner.predict([tile])

        image = fake.inputs[0]['img_in']
        assert isinstance(image, Image.Image) and image.mode == 'RGB'
        assert image.size == (IMGSZ, IMGSZ)
        assert image.getpixel((0, 0)) == (200, 0, 0), 'no channel flip on this path'

    def test_synthetic_anchor_decodes_to_xyxy(self):
        fake = FakeCoreML(_spec(), lambda image: _raw([(32, 32, 16, 8, 1, 0.9)]))
        runner = _runner(fake, conf=0.45)

        (pred,) = runner.predict(_tiles(1))

        assert pred.shape == (1, 6)
        assert pred[0, :4].tolist() == pytest.approx([24, 28, 40, 36])
        assert float(pred[0, 4]) == pytest.approx(0.9)
        assert int(pred[0, 5]) == 1

    def test_nms_falls_back_to_ops_on_older_ultralytics(self, monkeypatch):
        # ultralytics.utils.nms appeared during 8.3.x; pyproject allows >=8.3,
        # where non_max_suppression lives in ultralytics.utils.ops.
        from ultralytics.utils import nms

        monkeypatch.setitem(sys.modules, 'ultralytics.utils.nms', None)
        monkeypatch.setattr(
            'ultralytics.utils.ops.non_max_suppression',
            nms.non_max_suppression,
            raising=False,
        )
        fake = FakeCoreML(_spec(), lambda image: _raw([(32, 32, 16, 8, 1, 0.9)]))
        runner = _runner(fake, conf=0.45)

        (pred,) = runner.predict(_tiles(1))

        assert pred.shape == (1, 6)

    def test_confidence_filter(self):
        fake = FakeCoreML(
            _spec(),
            lambda image: _raw([(20, 20, 8, 8, 1, 0.3), (44, 44, 8, 8, 2, 0.8)]),
        )
        runner = _runner(fake, conf=0.45)

        (pred,) = runner.predict(_tiles(1))

        assert pred[:, 5].tolist() == [2]

    def test_small_tile_is_letterboxed_and_boxes_mapped_back(self):
        # A 32 px tile is scaled up 2x to fill the 64 px input, as Ultralytics does.
        fake = FakeCoreML(
            _spec(),
            lambda image: _raw([(32, 32, 16, 8, 1, 0.9), (60, 32, 16, 8, 2, 0.9)]),
        )
        runner = _runner(fake)

        (pred,) = runner.predict(_tiles(1, size=32))

        assert fake.inputs[0]['img_in'].size == (IMGSZ, IMGSZ)
        boxes = {int(c): b for *b, _, c in pred.tolist()}
        assert boxes[1] == pytest.approx([12, 14, 20, 18])
        assert boxes[2] == pytest.approx([26, 14, 32, 18]), 'clipped to the tile'


class TestComputeUnits:
    @pytest.mark.parametrize(
        'value,member',
        [
            (None, 'CPU_AND_NE'),
            ('cpu_and_ne', 'CPU_AND_NE'),
            ('cpu_and_gpu', 'CPU_AND_GPU'),
            ('all', 'ALL'),
            ('cpu_only', 'CPU_ONLY'),
        ],
    )
    def test_values_map_to_compute_unit_members(self, value, member):
        fake = FakeCoreML(_spec())
        runner = _runner(fake, compute_units=value)

        assert fake.loaded_with == member
        assert runner.compute_units == (value or 'cpu_and_ne')

    def test_unknown_value_raises(self):
        with pytest.raises(ValueError, match='compute_units'):
            _runner(FakeCoreML(_spec()), compute_units='npu')


# --- real model (darwin, slow) ------------------------------------------------


def _coreml_model_path():
    from scoutbot import model_store

    if sys.platform != 'darwin':
        pytest.skip('Core ML runs only on macOS')
    path = model_store.CACHE_DIR / str(model_store.CONFIGS['v3-coreml']['name'])
    if not path.exists():
        pytest.skip('v3-coreml bundle absent (run: scoutbot export-coreml)')
    return str(path)


BB25_SAMPLE = '/Volumes/BB25B/_data/BB25_20250510A_83F/BB25_20250510A_83F-L/*01.jpg'


@pytest.fixture
def parity_images(real_image):
    import glob

    return [real_image] + sorted(glob.glob(BB25_SAMPLE))[:3]


@pytest.mark.slow
def test_runner_honours_gpu_compute_units():
    import coremltools as ct

    from scoutbot.tile_batched.coreml_runner import CoreMLTileRunner

    runner = CoreMLTileRunner(_coreml_model_path(), compute_units='cpu_and_gpu')

    assert runner.model.compute_unit == ct.ComputeUnit.CPU_AND_GPU


@pytest.mark.slow
def test_runner_parity_with_the_ultralytics_coreml_path(parity_images):
    from scoutbot.tile_batched.main import Yolov8DetectionModel
    from scoutbot.tile_batched.sliced import sliced_predict
    from tests.test_sliced import SLICE, assert_detection_parity

    class UltralyticsCoreML(Yolov8DetectionModel):
        """The Phase 0-fixed Ultralytics Core ML path: BGR in, one tile per call."""

        def load_model(self):
            from ultralytics import YOLO

            self.set_model(YOLO(self.model_path, task='detect'))

        def perform_inference(self, images):
            if isinstance(images, np.ndarray):
                images = [images]
            boxes = []
            for tile in images:
                (result,) = self.model.predict(
                    source=tile[:, :, ::-1],
                    imgsz=512,
                    conf=self.confidence_threshold,
                    verbose=False,
                    device='cpu',
                )
                data = result.boxes.data
                boxes.append(data[data[:, 4] >= self.confidence_threshold])
            self._original_predictions = boxes

    path = _coreml_model_path()
    reference = UltralyticsCoreML(
        model_path=path, confidence_threshold=0.45, device='cpu'
    )
    runner = Yolov8DetectionModel(
        model_path=path, confidence_threshold=0.45, device='cpu'
    )
    common = dict(perform_standard_pred=False, postprocess_class_agnostic=True, **SLICE)

    for image in parity_images:
        expected = sliced_predict(image, reference, batch_size=1, **common)
        single = sliced_predict(image, runner, batch_size=1, **common)
        batched = sliced_predict(image, runner, batch_size=64, **common)

        assert_detection_parity(
            expected.object_prediction_list, single.object_prediction_list
        )
        assert_detection_parity(
            single.object_prediction_list, batched.object_prediction_list
        )


def test_cli_names_map_to_runner_values():
    from scoutbot.tile_batched.coreml_runner import (
        CLI_COMPUTE_UNITS,
        COMPUTE_UNITS,
        MIXED_COMPUTE_UNITS,
    )

    assert set(CLI_COMPUTE_UNITS) == {'ane', 'gpu', 'all', 'cpu'}
    assert set(CLI_COMPUTE_UNITS.values()) == set(COMPUTE_UNITS)
    assert MIXED_COMPUTE_UNITS == ('cpu_and_ne', 'cpu_and_gpu')
