import logging
import os
import sys
from time import perf_counter_ns
from typing import Optional

from sahi.models.ultralytics import UltralyticsDetectionModel as _Base

from scoutbot._observability import emit

log = logging.getLogger(__name__)


def _env_batch_size() -> Optional[int]:
    """DETECTOR_BATCH_SIZE as an explicit request, or None to let the planner choose."""
    raw = os.getenv('DETECTOR_BATCH_SIZE', '').strip()
    if not raw:
        return None
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f'DETECTOR_BATCH_SIZE must be a positive integer, got {raw!r}')
    return int(raw)


# Tiles per inference call when the user sets it. Unset (None), the batch size
# comes from the resource planner (scoutbot._resources) instead of a fixed 128.
DETECTOR_BATCH_SIZE = _env_batch_size()


def _resolve_compute_units_actual(model_path) -> 'str | None':
    """Probe the actual compute units used by a loaded Core ML model.

    coremltools does not expose which physical hardware (ANE, GPU, or CPU)
    executed a given prediction — ``MLModel.compute_unit`` returns the loading
    parameter, not a runtime measurement.  This function therefore always
    returns ``None`` so the benchmark prints ``actual=null`` rather than
    echoing the requested value.  The function signature and call site are
    retained so a future coremltools release that adds a real runtime query
    can be dropped in here without touching callers.
    """
    return None


def _is_out_of_memory(exc: Exception) -> bool:
    """GPU out-of-memory on CUDA or MPS; nothing else is retried."""
    import torch

    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    # MPS raises a plain RuntimeError with this fixed prefix.
    return isinstance(exc, RuntimeError) and 'MPS backend out of memory' in str(exc)


def _reduce_batch_size(model, batch_size: int, device, exc: Exception) -> int:
    # Batched and unbatched inference give identical detections, so a
    # smaller batch costs speed, never correctness. Halving settles within a
    # few steps (128 -> 1 in at most seven) and is easy to follow in the
    # warnings; the worker keeps the smaller size for the rest of the run.
    import torch

    new_size = max(1, batch_size // 2)
    log.warning(
        f'Out of memory at batch size {batch_size} on {device}; '
        f'retrying at {new_size}: {str(exc).splitlines()[0]}'
    )
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    elif str(device).startswith('mps'):
        torch.mps.empty_cache()
    model.batch_size = min(model.batch_size, new_size)
    model.batch_size_reductions = getattr(model, 'batch_size_reductions', 0) + 1
    emit(
        getattr(model, 'observer', None),
        {
            'name': 'batch_size_reduced',
            'status': 'ok',
            'backend': 'coreml' if model._coreml else 'pt',
            'device': str(device),
            'old_batch_size': batch_size,
            'new_batch_size': new_size,
            'error': str(exc).splitlines()[0],
        },
    )
    return new_size


class Yolov8DetectionModel(_Base):
    def __init__(
        self,
        *args,
        observer=None,
        batch_size: Optional[int] = None,
        compute_units: Optional[str] = None,
        **kwargs,
    ):
        if compute_units is not None and not str(kwargs.get('model_path', '')).endswith(
            '.mlpackage'
        ):
            # Refuse rather than silently ignore: compute units mean nothing to torch.
            raise ValueError(
                f'compute_units={compute_units!r} applies only to Core ML (.mlpackage) '
                f'models, not {kwargs.get("model_path")!r}'
            )
        self.compute_units = compute_units
        self.observer = observer
        if batch_size is None:
            batch_size = DETECTOR_BATCH_SIZE
        if batch_size is None:
            # No planner ran (a bare pipeline() call): the cost table's default,
            # without probing; GPU out-of-memory still halves it at run time.
            from scoutbot import _resources

            batch_size = _resources.default_batch_size(
                _resources.backend_for(
                    kwargs.get('model_path', ''), kwargs.get('device', 'cpu')
                )
            )
        self.batch_size = batch_size
        self.batch_size_reductions = 0  # halvings after GPU out-of-memory
        self._coreml = False
        self._compute_units_actual = None
        super().__init__(*args, **kwargs)

    def load_model(self):
        # Core ML (.mlpackage) bundles run through scoutbot's own runner (see
        # coreml_runner.py) instead of Ultralytics' Core ML backend, which pins
        # the Neural Engine and runs only the first tile of a batch. No
        # model.to(device): a torch device (esp. the cuda:0 default) means
        # nothing to Core ML. For .pt models, task='detect' stops a '-cls'
        # filename being mis-guessed as a classifier (result.boxes = None).
        started_ns = perf_counter_ns()
        observer = getattr(self, 'observer', None)
        try:
            if str(self.model_path).endswith('.mlpackage'):
                if sys.platform != 'darwin':
                    raise RuntimeError(
                        f'Core ML .mlpackage models require macOS (darwin); '
                        f'current platform is {sys.platform!r}. '
                        f'Use a .pt config instead (e.g. config="v3").'
                    )
                from scoutbot.tile_batched import coreml_runner

                self._coreml = True
                self._compute_units_actual = _resolve_compute_units_actual(
                    self.model_path
                )
                self.set_model(
                    coreml_runner.CoreMLTileRunner(
                        self.model_path,
                        compute_units=self.compute_units,
                        conf=self.confidence_threshold,
                    )
                )
                return

            from ultralytics import YOLO

            model = YOLO(self.model_path, task='detect')
            model.to(self.device)
            self.set_model(model)
        finally:
            ended_ns = perf_counter_ns()
            emit(
                observer,
                {
                    'name': 'load_model',
                    'status': 'ok',
                    'started_ns': started_ns,
                    'ended_ns': ended_ns,
                    'duration_ns': ended_ns - started_ns,
                    'model_path': str(self.model_path),
                    'backend': 'coreml'
                    if str(self.model_path).endswith('.mlpackage')
                    else 'pt',
                    'device': str(getattr(self, 'device', 'cpu')),
                },
            )

    def perform_inference(self, images, batch_size: Optional[int] = None):
        if self.model is None:
            raise ValueError('Model is not loaded, call .load_model() first')

        # Core ML picks its hardware from compute units, never the torch device
        # (the cuda:0 CLI default would otherwise be reported).
        device = 'coreml' if self._coreml else self.device

        started_ns = perf_counter_ns()
        observer = getattr(self, 'observer', None)

        import numpy as np
        import torch

        # SAHI calls with a single numpy array (one slice at a time);
        # external callers may pass a list for true batch inference.
        if isinstance(images, np.ndarray):
            images = [images]
        if not self._coreml:
            # Ultralytics treats numpy input as BGR and flips it to RGB, while
            # SAHI hands over RGB tiles (SAHI's own UltralyticsDetectionModel
            # passes image[:, :, ::-1] for the same reason). A view, so the
            # caller's tile is untouched and no copy is made here. The Core ML
            # runner takes RGB directly: the model's input colour space is RGB.
            images = [image[:, :, ::-1] for image in images]

        batch_size = batch_size or self.batch_size
        all_preds = []

        try:
            predict_kwargs = {'conf': self.confidence_threshold}

            i = 0
            while i < len(images):
                chunk = images[i : i + batch_size]
                try:
                    if self._coreml:
                        preds = self.model.predict(chunk)
                    else:
                        preds = self.model.predict(
                            source=chunk,
                            verbose=False,
                            device=device,
                            **predict_kwargs,
                        )
                except Exception as exc:
                    if batch_size == 1 or not _is_out_of_memory(exc):
                        raise
                    batch_size = _reduce_batch_size(self, batch_size, device, exc)
                    continue  # retry the same tiles in smaller chunks
                all_preds.extend(preds)
                i += len(chunk)

            # Ultralytics' Core ML backend ran only im[0] of a static-shape
            # model, so a multi-tile list silently came back with one result.
            # Losing tiles means losing animals; refuse rather than drop them.
            if len(all_preds) != len(images):
                raise RuntimeError(
                    f'Inference returned {len(all_preds)} results for '
                    f'{len(images)} tiles; tiles would be silently dropped'
                )

            if self._coreml:  # the runner returns (n, 6) tensors directly
                boxes = list(all_preds)
            else:
                boxes = [
                    result.boxes.data if result.boxes is not None else torch.zeros((0, 6))
                    for result in all_preds
                ]
            self._original_predictions = [
                b[b[:, 4] >= self.confidence_threshold] for b in boxes
            ]
        finally:
            ended_ns = perf_counter_ns()
            emit(
                observer,
                {
                    'name': 'perform_inference',
                    'status': 'ok',
                    'started_ns': started_ns,
                    'ended_ns': ended_ns,
                    'duration_ns': ended_ns - started_ns,
                    'backend': 'coreml' if self._coreml else 'pt',
                    'device': device,
                    'tile_count': len(images),
                    'batch_size': batch_size,
                    'confidence_threshold': self.confidence_threshold,
                    'compute_units_requested': (
                        getattr(self, 'compute_units', None) or 'cpu_and_ne'
                        if self._coreml
                        else None
                    ),
                    'compute_units_actual': getattr(self, '_compute_units_actual', None),
                },
            )
