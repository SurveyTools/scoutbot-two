"""Scoutbot-owned Core ML tile runner.

Replaces Ultralytics' Core ML backend for tile inference, because that backend:

- hard-codes ``ComputeUnit.CPU_AND_NE``, so the GPU (or ALL) can't be chosen;
- runs only ``im[0]`` of a static-shape model, so it can't take a batch;
- adds ~45% per-tile overhead on top of raw ``MLModel.predict``.

Geometry and NMS reuse Ultralytics' own ``LetterBox``, ``scale_boxes`` and
``non_max_suppression`` with the arguments its ``predict()`` uses, so the
output matches the Ultralytics path. The model spec is checked up front and
anything unexpected raises rather than being decoded wrongly.
"""

import ast

import numpy as np

# Accepted values -> coremltools.ComputeUnit member names.
COMPUTE_UNITS = {
    'cpu_and_ne': 'CPU_AND_NE',
    'cpu_and_gpu': 'CPU_AND_GPU',
    'all': 'ALL',
    'cpu_only': 'CPU_ONLY',
}
DEFAULT_COMPUTE_UNITS = 'cpu_and_ne'  # Ultralytics' choice, kept as the default
# Short CLI names (--compute-units) -> runner values.
CLI_COMPUTE_UNITS = {
    'ane': 'cpu_and_ne',
    'gpu': 'cpu_and_gpu',
    'all': 'all',
    'cpu': 'cpu_only',
}
# 'mixed' alternates workers between the Neural Engine and the GPU.
MIXED_COMPUTE_UNITS = ('cpu_and_ne', 'cpu_and_gpu')


def _metadata(spec, key, default=None):
    raw = spec.description.metadata.userDefined.get(key)
    return default if raw is None else ast.literal_eval(raw)


class CoreMLTileRunner:
    def __init__(
        self,
        model_path,
        compute_units=None,
        conf: float = 0.25,
        iou: float = 0.7,
        max_det: int = 300,
    ):
        import coremltools as ct

        name = compute_units or DEFAULT_COMPUTE_UNITS
        if name not in COMPUTE_UNITS:
            raise ValueError(
                f'compute_units must be one of {sorted(COMPUTE_UNITS)}, got {compute_units!r}'
            )
        self.compute_units = name
        self.conf, self.iou, self.max_det = conf, iou, max_det
        self.model = ct.models.MLModel(
            str(model_path), compute_units=getattr(ct.ComputeUnit, COMPUTE_UNITS[name])
        )

        spec = self.model.get_spec()
        image_input = spec.description.input[0]
        self.input_name = image_input.name
        image_type = image_input.type.imageType
        self.imgsz = (int(image_type.height), int(image_type.width))

        outputs = list(spec.description.output)
        if len(outputs) != 1:
            raise ValueError(
                f'Core ML model must have exactly one output (raw boxes), '
                f'found {len(outputs)}: {[o.name for o in outputs]}'
            )
        self.output_name = outputs[0].name
        shape = [int(d) for d in outputs[0].type.multiArrayType.shape]
        if len(shape) != 3 or shape[0] != 1 or shape[1] <= 4:
            raise ValueError(
                f'Core ML output {self.output_name!r} has shape {shape}; '
                'expected [1, 4 + classes, anchors]'
            )
        num_classes = shape[1] - 4

        if _metadata(spec, 'args', {}).get('nms'):
            # An NMS-included export emits final boxes; running NMS on them
            # again (as below) would corrupt them.
            raise ValueError(
                'Core ML model was exported with NMS included; need nms=False'
            )
        names = _metadata(spec, 'names', {})
        if len(names) != num_classes:
            raise ValueError(
                f'Core ML metadata lists {len(names)} names but the output has '
                f'{num_classes} classes'
            )
        self.names = {int(k): v for k, v in names.items()}
        self.task = spec.description.metadata.userDefined.get('task', 'detect')

    def predict(self, tiles):
        """RGB uint8 HWC tiles -> one (n, 6) [x1, y1, x2, y2, conf, cls] tensor per tile."""
        import torch
        from PIL import Image
        from ultralytics.data.augment import LetterBox
        from ultralytics.utils.ops import scale_boxes

        try:
            from ultralytics.utils.nms import non_max_suppression
        except ImportError:  # Ultralytics before utils.nms (early 8.3.x)
            from ultralytics.utils.ops import non_max_suppression

        if not tiles:
            return []
        # Same letterbox as Ultralytics' predictor for a static-shape export:
        # scale to fit, pad centred with 114. A no-op for full-size tiles.
        letterbox = LetterBox(self.imgsz, auto=False)
        # The model's input colour space is RGB and SAHI's tiles are RGB, so
        # unlike the Ultralytics numpy path there is no channel flip here.
        inputs = [
            {
                self.input_name: Image.fromarray(
                    np.ascontiguousarray(letterbox(image=tile))
                )
            }
            for tile in tiles
        ]
        # The batch API beats a Python loop (Task 3.1: ANE 358 vs 320 tiles/s,
        # GPU 362 vs 208) and returns one dict per input.
        outputs = self.model.predict(inputs)
        if len(outputs) != len(tiles):
            raise RuntimeError(
                f'Core ML returned {len(outputs)} outputs for {len(tiles)} tiles'
            )
        raw = torch.from_numpy(
            np.concatenate(
                [np.asarray(o[self.output_name], dtype=np.float32) for o in outputs]
            )
        )
        # Ultralytics' detect predictor defaults: class-aware, no class filter.
        preds = non_max_suppression(
            raw, self.conf, self.iou, None, False, max_det=self.max_det
        )
        for pred, tile in zip(preds, tiles):
            pred[:, :4] = scale_boxes(self.imgsz, pred[:, :4], tile.shape)  # also clips
        return preds
