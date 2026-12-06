# -*- coding: utf-8 -*-
"""
ScoutBot v3 Pipeline

ScoutBot provides a unified ML pipeline for wildlife detection in aerial imagery.
The pipeline uses YOLOv8 with SAHI (Slicing Aided Hyper Inference) for detecting
animals in large images.

Example usage:

.. code-block:: python

    import scoutbot

    # Process a single image
    filepath = '/path/to/image.jpg'
    wic_score, detections = scoutbot.pipeline(filepath, config='v3')

    # Process multiple images in batch
    filepaths = ['/path/to/image1.jpg', '/path/to/image2.jpg']
    wic_list, detects_list = scoutbot.batch(filepaths, config='v3')

    # Each detection is a dictionary:
    # {
    #     'l': class_label (str)
    #     'c': confidence (float)
    #     'x': x_top_left (float)
    #     'y': y_top_left (float)
    #     'w': width (float)
    #     'h': height (float)
    # }
"""

import json
import os
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version
from os.path import exists
from pathlib import Path
from time import perf_counter_ns

from scoutbot import utils
from scoutbot._batch_mp import _load_processed
from scoutbot._observability import build_batch_summary, emit
from scoutbot.registry.paths import get_examples_dir

log = utils.init_logging()
QUIET = not utils.VERBOSE

from scoutbot import loc, model_store, tile_batched  # NOQA

# pyproject.toml is the single source of truth for the version; read it from the installed
# package metadata rather than duplicating it here (a hardcoded copy silently drifted before).
try:
    __version__ = _package_version('scoutbot')
except PackageNotFoundError:  # running from a source tree with no installed dist metadata
    __version__ = '0.0.0+unknown'
# Backwards-compatible aliases.
VERSION = __version__
version = __version__


def _resolve_model(config=None, model_name=None, **overrides):
    """
    Resolve a registry entry and build the effective run config.

    Returns:
        tuple: (model_path: str, effective_run_config: dict, provenance: dict)

    Raises:
        RuntimeError: if the model is not in the registry.
    """
    from pathlib import Path as _Path

    from scoutbot import registry as _registry

    if model_name is None:
        if config is None:
            config = 'v3'
        model_name = f'scoutbot-{config}'

    entry = _registry.lookup(model_name)
    if entry is None:
        hint = (
            f'uv run scoutbot fetch --config {config}'
            if config
            else (
                'uv run scoutbot register --name scoutbot-v3 '
                '--path /path/to/model.pt --arch yolov8'
            )
        )
        raise RuntimeError(f"Model '{model_name}' not found in registry. Run: {hint}")

    effective = dict(entry.default_run_config)
    effective.update({k: v for k, v in overrides.items() if v is not None})

    provenance = {
        'name': entry.name,
        'file': _Path(entry.path).name,
        'md5': entry.md5,
        'framework': entry.framework,
        'run_config': dict(effective),
    }

    return entry.path, effective, provenance


def _resolve_run_model(
    config,
    model_name,
    observer_kwargs,
    *,
    loc_thresh,
    slice_height,
    slice_width,
    overlap_height_ratio,
    overlap_width_ratio,
    perform_standard_pred,
    postprocess_class_agnostic,
):
    """Resolve the model once, in the parent, before choosing a run mode.

    Multiprocess workers never download (DL-2), and ``--processes auto`` needs
    the model path to plan before it knows whether the run is multiprocess.

    Returns ``(model_path, effective_run_config, provenance_or_None)``.
    """
    if model_name is not None:
        return _resolve_model(
            config=config,
            model_name=model_name,
            confidence_threshold=loc_thresh if loc_thresh != 0.45 else None,
            slice_height=slice_height if slice_height != 512 else None,
            slice_width=slice_width if slice_width != 512 else None,
            overlap_height_ratio=overlap_height_ratio
            if overlap_height_ratio != 0.25
            else None,
            overlap_width_ratio=overlap_width_ratio
            if overlap_width_ratio != 0.25
            else None,
        )
    # Use the model-store surface directly (not the loc compatibility wrapper)
    # so new code does not reinforce loc.
    model_path = model_store.fetch(config=config, **observer_kwargs)
    effective_run_config = {
        'confidence_threshold': loc_thresh,
        'slice_height': slice_height,
        'slice_width': slice_width,
        'overlap_height_ratio': overlap_height_ratio,
        'overlap_width_ratio': overlap_width_ratio,
        'perform_standard_pred': perform_standard_pred,
        'postprocess_class_agnostic': postprocess_class_agnostic,
    }
    return model_path, effective_run_config, None


def _validate_processes(processes):
    if processes == 'auto':
        return
    if isinstance(processes, bool) or not isinstance(processes, int) or processes < 1:
        raise ValueError(f"processes must be >= 1 or 'auto', got {processes!r}")


_IMAGE_SIGNATURES = (b'\xff\xd8\xff', b'\x89PNG', b'II*\x00', b'MM\x00*', b'RIFF')


def _first_image_megapixels(filepaths):
    """Megapixels of the first image, from its header (no decode), or None."""
    from PIL import Image

    for filepath in filepaths[:1]:
        # Ultralytics replaces PIL.Image.open with a version that tries to
        # pip-install pi-heif when a file fails to open, so only hand PIL files
        # whose signature it can read.
        try:
            with open(filepath, 'rb') as fh:
                header = fh.read(8)
            if not header.startswith(_IMAGE_SIGNATURES):
                raise ValueError('unrecognised image signature')
            with Image.open(filepath) as image:
                width, height = image.size
        except (OSError, ValueError) as exc:
            log.warning(f'Could not read the size of {filepath} for planning: {exc}')
            return None
        return width * height / 1e6
    return None


def _validate_compute_units(compute_units, model_path, *, allow_mixed=True):
    """Refuse compute units a run can't honour, rather than ignore them (P3)."""
    from scoutbot.tile_batched.coreml_runner import COMPUTE_UNITS

    if compute_units is None:
        return
    allowed = [*COMPUTE_UNITS, 'mixed'] if allow_mixed else list(COMPUTE_UNITS)
    if compute_units not in allowed:
        raise ValueError(f'compute_units must be one of {allowed}, got {compute_units!r}')
    if not str(model_path).endswith('.mlpackage'):
        raise ValueError(
            f'compute_units applies only to Core ML (.mlpackage) models, '
            f'not {model_path!r}'
        )


def _worker_overrides(compute_units):
    """Per-worker model arguments: one entry for a single unit, alternating for mixed."""
    from scoutbot.tile_batched.coreml_runner import MIXED_COMPUTE_UNITS

    if compute_units is None:
        return None
    if compute_units == 'mixed':
        return [{'compute_units': units} for units in MIXED_COMPUTE_UNITS]
    return [{'compute_units': compute_units}]


def _check_mixed_workers(compute_units, processes):
    if compute_units == 'mixed' and processes < 2:
        # Running Neural Engine only instead would be a silent fallback.
        raise ValueError(
            f"compute_units='mixed' needs at least 2 workers (one Neural Engine, "
            f"one GPU), but this run has {processes} worker; use 'cpu_and_ne' or "
            f'free memory for a second worker'
        )


def _plan_resources(filepaths, model_path, backend_device, processes, compute_units=None):
    """Probe this run's resources and choose its worker count and batch size.

    Returns ``(processes, batch_size, resources_record)``; the record is the
    run summary's ``resources`` block, closed with ``_resources.finish_record``.
    """
    from scoutbot import _resources
    from scoutbot.tile_batched import main as _tile_main

    resources = _resources.probe(backend_device)
    chosen = _resources.plan(
        resources,
        backend=_resources.backend_for(model_path, backend_device, compute_units),
        image_megapixels=_first_image_megapixels(filepaths),
        requested_processes=processes,
        requested_batch_size=_tile_main.DETECTOR_BATCH_SIZE,
    )
    return chosen.processes, chosen.batch_size, _resources.start_record(resources, chosen)


def fetch(config=None, observer=None):
    """
    Fetch the YOLOv8 model file from CDN if it does not exist locally.

    Args:
        config (str, optional): the configuration to use, one of ``v3``
            or ``v3-cls``.  Defaults to ``v3``.

    Returns:
        str: Path to the model file.
    """
    if config is None:
        config = loc.DEFAULT_CONFIG
    if observer is None:
        return loc.fetch(config=config)
    return loc.fetch(config=config, observer=observer)


def pipeline(
    filepath,
    config=None,
    model_name=None,
    batched_detection_model=None,
    backend_device=os.getenv('SCOUTBOT_DEVICE', 'cuda:0'),
    loc_thresh=0.45,
    slice_height=512,
    slice_width=512,
    overlap_height_ratio=0.25,
    overlap_width_ratio=0.25,
    perform_standard_pred=False,
    postprocess_class_agnostic=True,
    observer=None,
    compute_units=None,
):
    """
    Run the ML pipeline on a given image filepath and return the detections.

    The final output is a list of dictionaries, each representing a single detection.
    Each dictionary has a structure with the following keys:

        ::

            {
                'l': class_label (str)
                'c': confidence (float)
                'x': x_top_left (float)
                'y': y_top_left (float)
                'w': width (float)
                'h': height (float)
            }

    Args:
        filepath (str): image filepath (relative or absolute)
        config (str, optional): the configuration to use, one of ``v3``
            or ``v3-cls``.  Defaults to ``v3``.
        batched_detection_model: Pre-loaded YOLOv8 model (optional, for batch efficiency)
        backend_device (str): torch backend device (e.g., 'cuda:0', 'cpu', 'mps')
        loc_thresh (float): confidence threshold for detections
        slice_height (int): height of image slices for SAHI
        slice_width (int): width of image slices for SAHI
        overlap_height_ratio (float): vertical overlap ratio between slices
        overlap_width_ratio (float): horizontal overlap ratio between slices
        perform_standard_pred (bool): also run standard (non-sliced) prediction
        postprocess_class_agnostic (bool): apply class-agnostic NMS
        compute_units (str, optional): Core ML compute units for the model this
            call loads: ``'cpu_and_ne'`` (default), ``'cpu_and_gpu'``,
            ``'all'`` or ``'cpu_only'``. Ignored when
            ``batched_detection_model`` is given. Raises ``ValueError`` for a
            ``.pt`` model.

    Returns:
        tuple ( float, list ( dict ) ): wic score (max detection confidence), list of detections
    """
    from scoutbot.tile_batched import sliced

    if config is None:
        config = loc.DEFAULT_CONFIG

    started_ns = perf_counter_ns()
    observer_kwargs = {'observer': observer} if observer is not None else {}
    if batched_detection_model is None:
        if model_name is not None:
            yolov8_model_path, _, _ = _resolve_model(model_name=model_name)
        else:
            yolov8_model_path = loc.fetch(config=config, **observer_kwargs)

        _validate_compute_units(compute_units, yolov8_model_path, allow_mixed=False)
        batched_detection_model = tile_batched.Yolov8DetectionModel(
            model_path=yolov8_model_path,
            confidence_threshold=loc_thresh,
            device=backend_device,
            **({'compute_units': compute_units} if compute_units is not None else {}),
            **observer_kwargs,
        )

    try:
        det_result = sliced.sliced_predict(
            filepath,
            batched_detection_model,
            slice_height=slice_height,
            slice_width=slice_width,
            overlap_height_ratio=overlap_height_ratio,
            overlap_width_ratio=overlap_width_ratio,
            perform_standard_pred=perform_standard_pred,
            postprocess_class_agnostic=postprocess_class_agnostic,
            # A caller-supplied SAHI model may not batch; keep SAHI's one tile per call.
            batch_size=getattr(batched_detection_model, 'batch_size', 1),
        )

        coco_prediction_list = []
        for object_prediction in det_result.object_prediction_list:
            coco_prediction_list.append(
                object_prediction.to_coco_prediction(image_id=None).json
            )

        wic_score = max([item['score'] for item in coco_prediction_list], default=0)

        detects = []
        for pred in coco_prediction_list:
            detects.append(
                {
                    'l': pred['category_name'],
                    'c': pred['score'],
                    'x': pred['bbox'][0],
                    'y': pred['bbox'][1],
                    'w': pred['bbox'][2],
                    'h': pred['bbox'][3],
                }
            )

        wic_ = round(wic_score, 4)
        ended_ns = perf_counter_ns()
        emit(
            observer,
            {
                'name': 'pipeline',
                'status': 'ok',
                'started_ns': started_ns,
                'ended_ns': ended_ns,
                'duration_ns': ended_ns - started_ns,
                'config': config,
                'filepath': filepath,
                'backend': 'coreml'
                if str(getattr(batched_detection_model, 'model_path', '')).endswith(
                    '.mlpackage'
                )
                else 'pt',
                'device': backend_device,
                'detections': len(detects),
                'wic': wic_,
            },
        )
        return wic_, detects
    except Exception as exc:
        ended_ns = perf_counter_ns()
        emit(
            observer,
            {
                'name': 'pipeline',
                'status': 'error',
                'started_ns': started_ns,
                'ended_ns': ended_ns,
                'duration_ns': ended_ns - started_ns,
                'config': config,
                'filepath': filepath,
                'backend': 'coreml'
                if str(getattr(batched_detection_model, 'model_path', '')).endswith(
                    '.mlpackage'
                )
                else 'pt',
                'device': backend_device,
                'error_type': type(exc).__name__,
            },
        )
        raise


def batch(
    filepaths,
    config=None,
    model_name=None,
    backend_device=os.getenv('SCOUTBOT_DEVICE', 'cuda:0'),
    loc_thresh=0.45,
    slice_height=512,
    slice_width=512,
    overlap_height_ratio=0.25,
    overlap_width_ratio=0.25,
    perform_standard_pred=False,
    postprocess_class_agnostic=True,
    show_progress=True,
    observer=None,
    processes=1,
    compute_units=None,
):
    """
    Run the ML pipeline on a batch of image filepaths and return detections.

    The output is a list of outputs matching the output of :func:`scoutbot.pipeline`,
    except the processing reuses the loaded model for efficiency.

    Args:
        filepaths (list): list of image filepaths (relative or absolute)
        config (str, optional): the configuration to use, one of ``v3``
            or ``v3-cls``.  Defaults to ``v3``.
        backend_device (str): torch backend device (e.g., 'cuda:0', 'cpu', 'mps')
        loc_thresh (float): confidence threshold for detections
        slice_height (int): height of image slices for SAHI
        slice_width (int): width of image slices for SAHI
        overlap_height_ratio (float): vertical overlap ratio between slices
        overlap_width_ratio (float): horizontal overlap ratio between slices
        perform_standard_pred (bool): also run standard (non-sliced) prediction
        postprocess_class_agnostic (bool): apply class-agnostic NMS
        show_progress (bool): show progress bar during processing
        processes (int or 'auto'): number of worker processes. Defaults to
            1 (the sequential loop). When greater than 1, the model is
            resolved once in the parent and each worker loads its own copy, so
            ensure N copies fit in memory (and GPU memory on CUDA). Images are
            spread across workers; results are still returned in input order.
            ``'auto'`` chooses the count from the probed memory, GPU memory
            and cores. On platforms without a ``forkserver`` start method
            (e.g. Windows), a warning is logged and the sequential path runs.
            The tiles-per-call batch size is planned the same way unless
            ``DETECTOR_BATCH_SIZE`` is set.
        compute_units (str, optional): Core ML compute units:
            ``'cpu_and_ne'`` (default), ``'cpu_and_gpu'``, ``'all'``,
            ``'cpu_only'``, or ``'mixed'``, which alternates workers between
            the Neural Engine and the GPU and needs at least 2 processes.
            Mixed runs are not bit-for-bit repeatable: which worker an image
            lands on varies, and near-threshold detections can differ by
            fp16 jitter (confidence within ~0.01). Raises ``ValueError`` for a
            ``.pt`` model.

    Returns:
        tuple ( list ( float ), list ( list ( dict ) ) ): list of wic scores, list of detection lists
    """
    import contextlib
    import time

    from tqdm import tqdm

    from scoutbot import _batch_mp, _resources

    _validate_processes(processes)

    if config is None:
        config = loc.DEFAULT_CONFIG

    started_ns = perf_counter_ns()
    observer_kwargs = {'observer': observer} if observer is not None else {}

    model_path, effective_run_config, _ = _resolve_run_model(
        config,
        model_name,
        observer_kwargs,
        loc_thresh=loc_thresh,
        slice_height=slice_height,
        slice_width=slice_width,
        overlap_height_ratio=overlap_height_ratio,
        overlap_width_ratio=overlap_width_ratio,
        perform_standard_pred=perform_standard_pred,
        postprocess_class_agnostic=postprocess_class_agnostic,
    )
    _validate_compute_units(compute_units, model_path)
    if processes != 'auto':
        _check_mixed_workers(compute_units, processes)
    processes, batch_size, resources_record = _plan_resources(
        filepaths, model_path, backend_device, processes, compute_units
    )
    _check_mixed_workers(compute_units, processes)
    if processes > 1:
        processes = _batch_mp._effective_processes(processes)

    batched_detection_model = None
    if processes == 1:
        batched_detection_model = tile_batched.Yolov8DetectionModel(
            model_path=model_path,
            confidence_threshold=loc_thresh,
            device=backend_device,
            batch_size=batch_size,
            compute_units=compute_units,
            **observer_kwargs,
        )

    wic_list = []
    detects_list = []
    mp_results: dict = {}

    status = 'ok'
    try:
        if processes > 1:
            submit = _batch_mp.make_mp_submit(
                model_path=model_path,
                effective_run_config=effective_run_config,
                config_name=config,
                backend_device=backend_device,
                processes=processes,
                batch_size=batch_size,
                worker_overrides=_worker_overrides(compute_units),
            )
            # Each unique path is inferred once; duplicates reuse its result.
            unique_filepaths = list(dict.fromkeys(filepaths))
            with (
                tqdm(
                    total=len(unique_filepaths),
                    desc='Processing',
                    unit='img',
                    disable=not show_progress,
                ) as progress_bar,
                # closing() shuts the pool down as soon as we raise, instead of
                # leaving workers running until the generator is garbage collected.
                contextlib.closing(submit(unique_filepaths)) as stream,
            ):
                for filepath, record, events in stream:
                    for event in events:
                        emit(observer, event)
                    if 'error' in record:
                        raise RuntimeError(
                            f'Failed to process {filepath}: {record["error"]}'
                        )
                    mp_results[filepath] = (record['wic'], record['detections'])
                    progress_bar.update(1)
            # Workers finish in completion order; callers get input order.
            wic_list = [mp_results[fp][0] for fp in filepaths]
            detects_list = [mp_results[fp][1] for fp in filepaths]
            return wic_list, detects_list

        iterator = tqdm(
            filepaths,
            desc='Processing',
            unit='img',
            disable=not show_progress,
        )
        t_start = time.time()
        for i, filepath in enumerate(iterator):
            wic_, detects = pipeline(
                filepath,
                config,
                batched_detection_model=batched_detection_model,
                backend_device=backend_device,
                loc_thresh=loc_thresh,
                slice_height=slice_height,
                slice_width=slice_width,
                overlap_height_ratio=overlap_height_ratio,
                overlap_width_ratio=overlap_width_ratio,
                perform_standard_pred=perform_standard_pred,
                postprocess_class_agnostic=postprocess_class_agnostic,
                observer=observer,
            )
            wic_list.append(wic_)
            detects_list.append(detects)

            if show_progress:
                elapsed = time.time() - t_start
                mean_s = elapsed / (i + 1)
                iterator.set_postfix(
                    {'file': Path(filepath).name[:20], 's/img': f'{mean_s:.1f}'}
                )
        return wic_list, detects_list
    except Exception as exc:
        status = 'error'
        ended_ns = perf_counter_ns()
        emit(
            observer,
            {
                'name': 'batch',
                'status': status,
                'started_ns': started_ns,
                'ended_ns': ended_ns,
                'duration_ns': ended_ns - started_ns,
                'config': config,
                'backend': 'coreml' if str(model_path).endswith('.mlpackage') else 'pt',
                'device': backend_device,
                'file_count': len(filepaths),
                'processed': len(mp_results) if processes > 1 else len(wic_list),
                'processes': processes,
                'compute_units': compute_units,
                'resources': _resources.finish_record(resources_record),
                'error_type': type(exc).__name__,
            },
        )
        raise
    finally:
        if status == 'ok':
            ended_ns = perf_counter_ns()
            emit(
                observer,
                {
                    'name': 'batch',
                    'status': status,
                    'started_ns': started_ns,
                    'ended_ns': ended_ns,
                    'duration_ns': ended_ns - started_ns,
                    'config': config,
                    'backend': 'coreml'
                    if str(model_path).endswith('.mlpackage')
                    else 'pt',
                    'device': backend_device,
                    'file_count': len(filepaths),
                    'processed': len(wic_list),
                    'processes': processes,
                    'compute_units': compute_units,
                    'resources': _resources.finish_record(resources_record),
                },
            )


def batch_resumable(
    filepaths,
    output_path,
    config=None,
    model_name=None,
    backend_device=os.getenv('SCOUTBOT_DEVICE', 'cuda:0'),
    loc_thresh=0.45,
    slice_height=512,
    slice_width=512,
    overlap_height_ratio=0.25,
    overlap_width_ratio=0.25,
    perform_standard_pred=False,
    postprocess_class_agnostic=True,
    show_progress=True,
    observer=None,
    processes=1,
    summary_json=None,
    compute_units=None,
):
    """
    Process images with automatic resume capability.

    Results are written to a JSONL file as each image completes.
    If processing is interrupted, calling again with the same output_path
    will skip already-processed images.

    Each line in the output JSONL file is a complete JSON object:

        ::

            {"filepath": "/path/to/img.jpg", "wic": 0.85, "detections": [...], "timestamp": "...", "config": "v3"}

    Args:
        filepaths (list): list of image filepaths (relative or absolute)
        output_path (str or Path): path to output JSONL file
        config (str, optional): the configuration to use, one of ``v3``
            or ``v3-cls``.  Defaults to ``v3``.
        backend_device (str): torch backend device (e.g., 'cuda:0', 'cpu', 'mps')
        loc_thresh (float): confidence threshold for detections
        slice_height (int): height of image slices for SAHI
        slice_width (int): width of image slices for SAHI
        overlap_height_ratio (float): vertical overlap ratio between slices
        overlap_width_ratio (float): horizontal overlap ratio between slices
        perform_standard_pred (bool): also run standard (non-sliced) prediction
        postprocess_class_agnostic (bool): apply class-agnostic NMS
        show_progress (bool): show progress bar during processing
        processes (int): number of worker processes to use. Defaults to 1
            (the sequential loop). When greater than 1, the model is resolved
            once in the parent and each of the N worker processes loads its
            own copy, so ensure N copies fit in available VRAM. Linux/CUDA is
            the primary target for this mode. On platforms without a
            ``forkserver`` start method (e.g. Windows), a value greater than 1
            is not honored: a warning is logged and the sequential path runs.
        summary_json (str or Path, optional): if given, the machine-readable
            batch summary (counts, timing, throughput) is written to this
            path as JSON on completion, in both sequential and multiprocess
            modes.
        compute_units (str, optional): Core ML compute units:
            ``'cpu_and_ne'`` (default), ``'cpu_and_gpu'``, ``'all'``,
            ``'cpu_only'``, or ``'mixed'``, which alternates workers between
            the Neural Engine and the GPU and needs at least 2 processes.
            Mixed runs are not bit-for-bit repeatable: which worker an image
            lands on varies, and near-threshold detections can differ by
            fp16 jitter (confidence within ~0.01). Raises ``ValueError`` for a
            ``.pt`` model.

    Returns:
        dict: Summary with keys 'processed', 'skipped', 'errors', 'total'
    """
    from datetime import datetime, timezone

    from tqdm import tqdm

    from scoutbot import _batch_mp, _resources

    _validate_processes(processes)

    if config is None:
        config = loc.DEFAULT_CONFIG

    started_ns = perf_counter_ns()
    observer_kwargs = {'observer': observer} if observer is not None else {}
    output_path = Path(output_path)

    processed = _load_processed(output_path)

    remaining = [fp for fp in filepaths if fp not in processed]

    if not remaining:
        log.info('All files already processed')
        # 'auto' is resolved by resource planning, which is skipped when there is
        # nothing to run; no workers start, so record the run as sequential.
        if processes == 'auto':
            processes = 1
        result = {
            'processed': 0,
            'skipped': len(filepaths),
            'errors': 0,
            'total': len(filepaths),
        }
        summary_event = build_batch_summary(
            [],
            wall_ns=perf_counter_ns() - started_ns,
            processes=processes,
            mode='sequential' if processes == 1 else 'multiprocess',
            start_method=None,  # no pool was started; nothing ran
            processed=0,
            skipped=len(filepaths),
            errors=0,
            total=len(filepaths),
            default_pid=os.getpid(),
            base={
                'name': 'batch_resumable',
                'config': config,
                'backend': 'unknown',
                'device': backend_device,
                'output_path': str(output_path),
                'file_count': len(filepaths),
            },
        )
        emit(observer, summary_event)
        if summary_json is not None:
            Path(summary_json).write_text(
                json.dumps(summary_event, indent=2, sort_keys=True) + '\n'
            )
        return result

    log.info(f'Resuming: {len(processed)} done, {len(remaining)} remaining')

    model_path, effective_run_config, model_provenance = _resolve_run_model(
        config,
        model_name,
        observer_kwargs,
        loc_thresh=loc_thresh,
        slice_height=slice_height,
        slice_width=slice_width,
        overlap_height_ratio=overlap_height_ratio,
        overlap_width_ratio=overlap_width_ratio,
        perform_standard_pred=perform_standard_pred,
        postprocess_class_agnostic=postprocess_class_agnostic,
    )
    _validate_compute_units(compute_units, model_path)
    if processes != 'auto':
        _check_mixed_workers(compute_units, processes)
    processes, batch_size, resources_record = _plan_resources(
        remaining, model_path, backend_device, processes, compute_units
    )
    _check_mixed_workers(compute_units, processes)
    if processes > 1:
        # Spawn-only platforms (e.g. Windows) have no 'forkserver' context; drop
        # to sequential with a warning instead of crashing later in the pool.
        processes = _batch_mp._effective_processes(processes)

    if processes > 1:
        work = _batch_mp.BatchWork(
            remaining=remaining,
            skipped_count=len(filepaths) - len(remaining),
            total_count=len(filepaths),
        )
        submit = _batch_mp.make_mp_submit(
            model_path=model_path,
            effective_run_config=effective_run_config,
            config_name=config,
            backend_device=backend_device,
            processes=processes,
            batch_size=batch_size,
            worker_overrides=_worker_overrides(compute_units),
        )
        progress_bar = tqdm(
            total=len(remaining),
            desc='Processing',
            unit='img',
            disable=not show_progress,
        )

        def _on_progress(filepath, record):
            progress_bar.update(1)

        try:
            result = _batch_mp.run_batch(
                work,
                output_path,
                submit,
                summary_meta={
                    'mode': 'multiprocess',
                    'start_method': _batch_mp.start_method_for(
                        backend_device, _worker_overrides(compute_units)
                    ),
                    'processes': processes,
                    'default_pid': os.getpid(),
                    'resources': resources_record,
                    'base': {
                        'name': 'batch_resumable',
                        'config': config,
                        'backend': 'coreml'
                        if str(model_path).endswith('.mlpackage')
                        else 'pt',
                        'device': backend_device,
                        'compute_units': compute_units,
                        'output_path': str(output_path),
                        'file_count': len(filepaths),
                    },
                },
                provenance=model_provenance,
                on_progress=_on_progress,
                observer=observer,
            )
        finally:
            progress_bar.close()  # closed even if run_batch fails fast on worker death
        if summary_json is not None:
            Path(summary_json).write_text(
                json.dumps(result['summary'], indent=2, sort_keys=True) + '\n'
            )
        return {k: result[k] for k in ('processed', 'skipped', 'errors', 'total')}

    batched_detection_model = tile_batched.Yolov8DetectionModel(
        model_path=model_path,
        confidence_threshold=loc_thresh,
        device=backend_device,
        batch_size=batch_size,
        compute_units=compute_units,
        **observer_kwargs,
    )

    processed_count = 0
    error_count = 0

    with open(output_path, 'a') as f:
        iterator = tqdm(
            remaining,
            desc='Processing',
            unit='img',
            disable=not show_progress,
        )

        for filepath in iterator:
            try:
                wic_, detects = pipeline(
                    filepath,
                    config,
                    batched_detection_model=batched_detection_model,
                    backend_device=backend_device,
                    loc_thresh=loc_thresh,
                    slice_height=slice_height,
                    slice_width=slice_width,
                    overlap_height_ratio=overlap_height_ratio,
                    overlap_width_ratio=overlap_width_ratio,
                    perform_standard_pred=perform_standard_pred,
                    postprocess_class_agnostic=postprocess_class_agnostic,
                    observer=observer,
                )

                record = {
                    'filepath': filepath,
                    'wic': wic_,
                    'detections': detects,
                    'timestamp': datetime.now(timezone.utc)
                    .isoformat()
                    .replace('+00:00', 'Z'),
                    'config': config,
                }
                if model_provenance is not None:
                    record['model'] = model_provenance

                f.write(json.dumps(record) + '\n')
                f.flush()
                processed_count += 1

                if show_progress:
                    iterator.set_postfix(
                        {
                            'file': Path(filepath).name[:20],
                            'detects': len(detects),
                        }
                    )

            except Exception as e:
                log.error(f'Failed to process {filepath}: {e}')
                error_record = {
                    'filepath': filepath,
                    'error': str(e),
                    'timestamp': datetime.now(timezone.utc)
                    .isoformat()
                    .replace('+00:00', 'Z'),
                    'config': config,
                }
                f.write(json.dumps(error_record) + '\n')
                f.flush()
                error_count += 1

    result = {
        'processed': processed_count,
        'skipped': len(processed),
        'errors': error_count,
        'total': len(filepaths),
    }
    ended_ns = perf_counter_ns()
    summary_event = build_batch_summary(
        [],  # v1: per-phase breakdown is not collected on the sequential path
        wall_ns=ended_ns - started_ns,
        processes=1,
        mode='sequential',
        start_method=None,
        processed=processed_count,
        skipped=len(processed),
        errors=error_count,
        total=len(filepaths),
        default_pid=os.getpid(),
        base={
            'name': 'batch_resumable',
            'config': config,
            'backend': 'coreml' if str(model_path).endswith('.mlpackage') else 'pt',
            'device': backend_device,
            'compute_units': compute_units,
            'output_path': str(output_path),
            'file_count': len(filepaths),
        },
    )
    # Spec: the sequential summary keys per_worker_counts by the parent pid (the
    # single process that did all the work). build_batch_summary derives counts
    # from per-image events, which the sequential path does not collect, so set
    # it explicitly here.
    summary_event['per_worker_counts'] = {os.getpid(): processed_count}
    reductions = getattr(batched_detection_model, 'batch_size_reductions', 0)
    if isinstance(reductions, int) and reductions:
        summary_event['batch_size_reductions'] = {os.getpid(): reductions}
    summary_event['resources'] = _resources.finish_record(resources_record)
    emit(observer, summary_event)
    if summary_json is not None:
        Path(summary_json).write_text(
            json.dumps(summary_event, indent=2, sort_keys=True) + '\n'
        )
    return result


def get_classes(config=None):
    """
    Get the list of class labels supported by the model.

    Args:
        config (str, optional): the configuration to use. Defaults to ``v3``.

    Returns:
        list: list of class label strings
    """
    if config is None:
        config = loc.DEFAULT_CONFIG

    yolov8_model_path = loc.fetch(config=config)
    model = tile_batched.Yolov8DetectionModel(
        model_path=yolov8_model_path,
        confidence_threshold=0.5,
        device='cpu',
    )
    return list(model.category_names)


def example():
    """Run the pipeline on the bundled example image as a quick end-to-end smoke check.

    Downloads the example image (cached under the OSW home), runs ``pipeline`` with
    the default ``v3`` config, prints the WIC score, detection count, and
    detections, and returns ``(wic_score, detections)``. This is a single-image
    install check, not a tour of the API -- see the docs for batch, multi-class
    (``v3-cls``), and Core ML usage.
    """
    import hashlib

    import requests

    # Served from the OSW public bucket (byte-identical to the retired Wild Me
    # copy, so the pinned hash is unchanged). Source: examples/1be4d40a-...jpg.
    TEST_IMAGE_URL = 'https://storage.googleapis.com/osw-public-data/scoutbot/examples/scout.example.jpg'
    TEST_IMAGE_HASH = '786a940b062a90961f409539292f09144c3dbdbc6b6faa64c3e764d63d55c988'

    cache_dir = get_examples_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    img_filepath = cache_dir / 'scout.example.jpg'

    def _sha256(path):
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                h.update(chunk)
        return h.hexdigest()

    if not img_filepath.exists() or _sha256(img_filepath) != TEST_IMAGE_HASH:
        log.info('Downloading example image...')
        with requests.get(TEST_IMAGE_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(img_filepath, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)

    assert exists(str(img_filepath))
    log.debug(f'Running pipeline on image: {img_filepath}')

    wic, detects = pipeline(str(img_filepath), config='v3')
    print(f'ScoutBot example (config v3) on {img_filepath.name}:')
    print(f'  WIC score: {wic:.4f}  |  {len(detects)} detection(s)')
    print(json.dumps(detects, indent=2))
    print(
        'For batch, multi-class (v3-cls), and Core ML usage, see '
        'https://surveytools.github.io/scoutbot-two/usage.html'
    )
    return wic, detects
