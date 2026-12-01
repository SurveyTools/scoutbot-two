# -*- coding: utf-8 -*-
"""
Concurrency benchmark: sequential vs threaded vs multiprocess execution of
`scoutbot.pipeline()`, with per-worker memory costs.

Motivation: profiling on real survey imagery (8000x5320px, v3 config) showed each
pipeline() call splits roughly 55% GPU inference / 45% CPU (SAHI tiling + NMS
merge, all pure Python). Threading only overlaps the portion that releases the
GIL (GPU kernel launches) and plateaus quickly with more workers; separate
processes have no shared GIL, so they parallelize the CPU-bound 45% too and
scale further. On an RTX 5070 with the full v3 pipeline, before batched tile
inference:

    sequential          ~3.5-3.9s/image  (baseline)
    threaded, 8 workers ~2.96s/image     (-22%, plateaus - GIL-limited)
    multiprocess, 8     ~1.75s/image     (-55%, plateaus around 8-16 procs)

Memory columns (per worker, worst worker reported) feed the resource planner
(scoutbot/_resources.py):

    fixed    model loaded and warmed on one blank tile, before any image
    peak     high-water mark over the run (RSS from getrusage; GPU memory from
             torch.cuda.max_memory_reserved on CUDA, or the MPS driver's
             allocation sampled after each image)
    working  peak - fixed: the per-image cost at this batch size, also given
             per megapixel of the first image

Core ML runs outside torch, so its accelerator memory shows up only in RSS, if
at all.

Usage:
    uv run python benchmarks/benchmark_concurrency.py
    uv run python benchmarks/benchmark_concurrency.py --images examples --workers 8 --processes 8
    uv run python benchmarks/benchmark_concurrency.py --modes sequential multiprocess --processes 4
    uv run python benchmarks/benchmark_concurrency.py --config v3-coreml --device cpu \\
        --modes multiprocess --processes 4 --batch-size 1 --images /path/to/jpgs --limit 13
"""

import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty

import scoutbot
from scoutbot import model_store, tile_batched
from scoutbot._batch_mp import start_method_for
from scoutbot._observability import aggregate_phase_ns, list_observer
from scoutbot.tile_batched.coreml_runner import CLI_COMPUTE_UNITS, MIXED_COMPUTE_UNITS

try:
    import resource
except ImportError:  # Windows: no getrusage, so peak RSS is not reported
    resource = None  # type: ignore[assignment]

LOC_THRESH = 0.45

_LFS_PREFIX = b'version https://git-lfs.github.com'
_VALID_SIGS = (b'\xff\xd8\xff', b'\x89PNG')  # JPEG and PNG magic bytes


def _validate_images(images):
    """Fail fast with a clear message if images are Git LFS stubs or wrong type."""
    stubs, bad = [], []
    header_len = max(len(_LFS_PREFIX), 8)
    for p in images:
        with open(p, 'rb') as fh:
            header = fh.read(
                header_len
            )  # only the magic bytes, not the whole (multi-MB) image
        if header[: len(_LFS_PREFIX)] == _LFS_PREFIX:
            stubs.append(p)
        elif not any(header[: len(sig)] == sig for sig in _VALID_SIGS):
            bad.append(p)
    if stubs:
        names = ', '.join(p.name for p in stubs[:3])
        raise SystemExit(
            f'{len(stubs)} image(s) are Git LFS pointer stubs ({names}...).\n'
            f'Run: git lfs install && git lfs pull'
        )
    if bad:
        names = ', '.join(p.name for p in bad[:3])
        raise SystemExit(f'{len(bad)} file(s) are not valid JPEG/PNG images: {names}')


# --- memory accounting -------------------------------------------------------


def _peak_rss_bytes():
    """This process's resident-set high-water mark, in bytes (None on Windows)."""
    if resource is None:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == 'darwin' else peak * 1024  # Linux reports KiB


def _gpu_bytes(device):
    """GPU memory this process holds, or None when it has no torch GPU device."""
    import torch

    device = str(device)
    if device.startswith('cuda') and torch.cuda.is_available():
        # Reserved, not allocated: the caching allocator's reservation is what
        # other workers on the card can no longer use.
        return torch.cuda.max_memory_reserved()
    if device == 'mps' and torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory()
    return None


def _memory_sample(device, previous=None):
    """Fold the current peak RSS/GPU readings into ``previous`` (keeps the max)."""
    rss, gpu = _peak_rss_bytes(), _gpu_bytes(device)
    if previous is None:
        return {'fixed_rss': rss, 'peak_rss': rss, 'fixed_gpu': gpu, 'peak_gpu': gpu}
    sample = dict(previous)
    if rss is not None:
        sample['peak_rss'] = max(rss, previous['peak_rss'] or 0)
    if gpu is not None:
        sample['peak_gpu'] = max(gpu, previous['peak_gpu'] or 0)
    return sample


def _summarise_memory(per_worker, image_megapixels):
    """Worst-worker fixed, peak and per-image costs across ``{pid: sample}``."""

    def worst(key):
        values = [w[key] for w in per_worker.values() if w[key] is not None]
        return max(values) if values else None

    def working(fixed_key, peak_key):
        values = [
            w[peak_key] - w[fixed_key]
            for w in per_worker.values()
            if w[peak_key] is not None and w[fixed_key] is not None
        ]
        return max(values) if values else None

    working_rss = working('fixed_rss', 'peak_rss')
    return {
        'workers': len(per_worker),
        'image_megapixels': image_megapixels,
        'fixed_rss_bytes': worst('fixed_rss'),
        'peak_rss_bytes': worst('peak_rss'),
        'working_set_rss_bytes': working_rss,
        'working_set_rss_bytes_per_mp': (
            working_rss / image_megapixels if working_rss is not None else None
        ),
        'fixed_gpu_bytes': worst('fixed_gpu'),
        'peak_gpu_bytes': worst('peak_gpu'),
        'working_set_gpu_bytes': working('fixed_gpu', 'peak_gpu'),
    }


def _image_megapixels(path):
    from PIL import Image

    with Image.open(path) as im:  # reads the header only, no decode
        width, height = im.size
    return width * height / 1e6


# --- model and pipeline ------------------------------------------------------


def _worker_compute_units(choice, slot):
    """Runner compute units for worker ``slot`` under ``--compute-units choice``."""
    if choice is None:
        return None
    if choice == 'mixed':
        return MIXED_COMPUTE_UNITS[slot % len(MIXED_COMPUTE_UNITS)]
    return CLI_COMPUTE_UNITS[choice]


def _start_method(device, compute_units):
    """Production's rule (scoutbot._batch_mp.start_method_for) for these workers."""
    overrides = [
        {'compute_units': _worker_compute_units(compute_units, slot)} for slot in (0, 1)
    ]
    return start_method_for(device, overrides)


def _build_model(args, observer=None, model_path=None, slot=0):
    # model_path lets the caller resolve/fetch the model once and hand every
    # worker the same local path, so N workers don't race fetch()'s download
    # and registry write (the production rule for processes=N). When model_path
    # is None (sequential/threaded, single process) the single owner fetches.
    if model_path is None:
        model_path = model_store.fetch(config=args.config, observer=observer)
    compute_units = _worker_compute_units(args.compute_units, slot)
    return tile_batched.Yolov8DetectionModel(
        model_path=model_path,
        confidence_threshold=LOC_THRESH,
        device=args.device,
        observer=observer,
        batch_size=args.batch_size,
        **({'compute_units': compute_units} if compute_units else {}),
    )


def _warm_fixed(model, device):
    """Initialise the predictor on one blank tile, then sample the fixed cost."""
    import numpy as np

    model.perform_inference([np.zeros((512, 512, 3), dtype=np.uint8)])
    return _memory_sample(device)


def _run_one(model, args, filepath, observer=None):
    return scoutbot.pipeline(
        str(filepath),
        config=args.config,
        batched_detection_model=model,
        backend_device=args.device,
        loc_thresh=LOC_THRESH,
        observer=observer,
    )


def run_sequential(images, args):
    events = []
    observer = list_observer(events)
    model = _build_model(args, observer=observer)
    memory = _warm_fixed(model, args.device)
    _run_one(model, args, images[0], observer=observer)  # warm-up image
    events.clear()  # phase totals cover timed runs only (parity with multiprocess)

    t0 = time.monotonic()
    for img in images[1:]:
        _run_one(model, args, img, observer=observer)
        memory = _memory_sample(args.device, memory)
    wall_s = time.monotonic() - t0
    return wall_s, len(images) - 1, aggregate_phase_ns(events), {os.getpid(): memory}


def run_threaded(images, args):
    events = []
    observer = list_observer(events)
    model = _build_model(args, observer=observer)

    # Ultralytics lazily fuses conv+batchnorm in-place on the model's *first*
    # predict() call. That mutation isn't thread-safe -- two threads racing to
    # fuse the same model corrupts it (AttributeError: bn). Warm up single-
    # threaded first so every concurrent call afterward hits an already-
    # initialized predictor.
    memory = _warm_fixed(model, args.device)
    _run_one(model, args, images[0], observer=observer)
    events.clear()

    def _timed(img):
        _run_one(model, args, img, observer=observer)

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(_timed, images[1:]))  # warm-up image already run
    wall_s = time.monotonic() - t0
    memory = _memory_sample(args.device, memory)
    return wall_s, len(images) - 1, aggregate_phase_ns(events), {os.getpid(): memory}


_mp_model = None
_mp_args = None
_mp_events: list = []
_mp_queue = None
_mp_memory = None


def _mp_init(args, event_queue, model_path, worker_counter):
    # perform_inference/load_model events fire via the model's *own* observer
    # (fixed at construction), so it is wired in here, not per call. model_path
    # is resolved once by the parent so workers don't race fetch().
    global _mp_model, _mp_args, _mp_events, _mp_queue, _mp_memory
    _mp_args = args
    _mp_events = []
    _mp_queue = event_queue
    with worker_counter.get_lock():  # each worker's slot, for --compute-units mixed
        slot = worker_counter.value
        worker_counter.value += 1
    _mp_model = _build_model(
        args, observer=list_observer(_mp_events), model_path=model_path, slot=slot
    )
    _mp_memory = _warm_fixed(_mp_model, args.device)


def _mp_run_one(filepath):
    # Push this image's events and the worker's running memory sample to the
    # shared queue as one batch, keeping IPC off the per-tile hot path. Pool.map
    # does not guarantee each worker gets a separate "report" task, so every
    # result carries the sample; the parent keeps the latest per pid (peaks only
    # grow, so the latest is the worker's high-water mark).
    global _mp_memory
    _mp_events.clear()  # bound memory: only this image's events accumulate
    _run_one(_mp_model, _mp_args, filepath, observer=list_observer(_mp_events))
    _mp_memory = _memory_sample(_mp_args.device, _mp_memory)
    _mp_queue.put((os.getpid(), list(_mp_events), _mp_memory))


def _drain_queue(event_queue):
    """Non-blocking drain of every per-image batch currently queued."""
    batches = []
    while True:
        try:
            batches.append(event_queue.get_nowait())
        except Empty:
            break
    return batches


def run_multiprocess(images, args):
    # Same start method as production (scoutbot._batch_mp.start_method_for):
    # forkserver workers never inherit the parent's CUDA context, and
    # torch/ultralytics are preloaded once in the server instead of per worker.
    # Workers that use Metal (MPS, Core ML on the GPU) need spawn.
    #
    # A Manager().Queue() is used deliberately: its put() is a synchronous RPC
    # that completes before the worker task returns, so once pool.map() returns
    # every batch is already enqueued and the drain below is complete.
    start_method = _start_method(args.device, args.compute_units)
    ctx = multiprocessing.get_context(start_method)
    if start_method == 'forkserver':
        ctx.set_forkserver_preload(['torch', 'ultralytics'])
    model_path = model_store.fetch(config=args.config)
    manager = ctx.Manager()
    event_queue = manager.Queue()
    worker_counter = ctx.Value('i', 0)
    with ctx.Pool(
        processes=args.processes,
        initializer=_mp_init,
        initargs=(args, event_queue, model_path, worker_counter),
    ) as pool:
        # Warm-up uses the SAME first image once per worker rather than
        # images[:processes], which would process those images twice. Pool
        # scheduling doesn't strictly guarantee one per worker; an unwarmed
        # worker just pays its cold start inside the timed pass.
        pool.map(_mp_run_one, [images[0]] * args.processes)
        warm = _drain_queue(event_queue)
        timed = images[1:]  # match sequential/threaded: first image is warm-up
        t0 = time.monotonic()
        pool.map(_mp_run_one, timed)
        wall_s = time.monotonic() - t0
        batches = _drain_queue(event_queue)
    memory = {pid: sample for pid, _, sample in warm + batches}
    all_events = [event for _, events, _ in batches for event in events]
    return wall_s, len(timed), aggregate_phase_ns(all_events), memory


MODES = {
    'sequential': run_sequential,
    'threaded': run_threaded,
    'multiprocess': run_multiprocess,
}


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--images', default='examples', help='dir of images to benchmark')
    ap.add_argument(
        '--limit', type=int, default=None, help='use only the first N images (sorted)'
    )
    ap.add_argument('--config', default='v3', help='model config (e.g. v3, v3-coreml)')
    ap.add_argument('--device', default='cuda:0', help='torch device')
    ap.add_argument(
        '--compute-units',
        choices=[*CLI_COMPUTE_UNITS, 'mixed'],
        default=None,
        help='Core ML compute units; mixed alternates workers ANE / GPU',
    )
    ap.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='tiles per inference call (default: DETECTOR_BATCH_SIZE)',
    )
    ap.add_argument(
        '--workers', type=int, default=8, help='thread count for threaded mode'
    )
    ap.add_argument(
        '--processes', type=int, default=8, help='process count for multiprocess mode'
    )
    ap.add_argument(
        '--modes',
        nargs='+',
        choices=list(MODES),
        default=list(MODES),
        help='which execution modes to benchmark',
    )
    ap.add_argument(
        '--summary-json',
        default=None,
        help='optional path for a machine-readable JSON summary',
    )
    return ap.parse_args(argv)


def _mb(value):
    return f'{value / 2**20:,.0f}' if value is not None else '-'


def main(argv=None):
    args = _parse_args(argv)
    if args.batch_size is None:
        from scoutbot.tile_batched.main import DETECTOR_BATCH_SIZE

        args.batch_size = DETECTOR_BATCH_SIZE

    image_dir = Path(args.images)
    images = sorted(
        p for p in image_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}
    )
    if args.limit is not None:
        images = images[: args.limit]
    if not images:
        raise SystemExit(f'No images found in {image_dir}')
    if len(images) < 2:
        raise SystemExit('Need at least 2 images (first is discarded as warm-up)')
    _validate_images(images)
    megapixels = _image_megapixels(images[0])

    print(f'Images: {len(images)} (first is warm-up, excluded from timing)')
    print(
        f'Config: {args.config}  Device: {args.device}  Batch size: {args.batch_size}'
        f'  Compute units: {args.compute_units or "default"}'
    )
    print(f'Image size: {megapixels:.1f} MP')
    print(f'Modes: {", ".join(args.modes)}\n')

    results = {}
    for mode in args.modes:
        wall_s, count, phase_ns, per_worker = MODES[mode](images, args)
        mean_ms = (wall_s * 1000 / count) if count else float('nan')
        results[mode] = {
            'config': args.config,
            'device': args.device,
            'batch_size': args.batch_size,
            'compute_units': args.compute_units,
            'processes': args.processes if mode == 'multiprocess' else 1,
            'mean_ms_per_image': mean_ms,
            'images_per_s': count / wall_s if wall_s else float('nan'),
            'wall_s': wall_s,
            'images_timed': count,
            'phase_totals_ns': phase_ns,
            'memory': _summarise_memory(per_worker, megapixels),
        }

    base = results.get('sequential', {}).get('mean_ms_per_image')

    header = (
        f'  {"mode":<14} {"ms/img":>8} {"img/s":>6} {"speedup":>8}'
        f' {"fixed MB":>9} {"peak MB":>8} {"work MB":>8}'
        f' {"gpu fix":>8} {"gpu peak":>8}'
    )
    print(header)
    print('  ' + '-' * (len(header) - 2))
    for mode, r in results.items():
        ms = r['mean_ms_per_image']
        mem = r['memory']
        speedup = f'{base / ms:.2f}x' if base and ms else '-'
        print(
            f'  {mode:<14} {ms:>8.0f} {r["images_per_s"]:>6.2f} {speedup:>8}'
            f' {_mb(mem["fixed_rss_bytes"]):>9} {_mb(mem["peak_rss_bytes"]):>8}'
            f' {_mb(mem["working_set_rss_bytes"]):>8}'
            f' {_mb(mem["fixed_gpu_bytes"]):>8} {_mb(mem["peak_gpu_bytes"]):>8}'
        )

    print('\n  phase totals (timed runs, summed across all images/workers):')
    for mode, r in results.items():
        phase_bits = ', '.join(
            f'{name}={ns / 1e6:.1f}ms' for name, ns in r['phase_totals_ns'].items()
        )
        print(f'  {mode:<14} {phase_bits}')

    if args.summary_json is not None:
        Path(args.summary_json).write_text(
            json.dumps(results, indent=2, sort_keys=True) + '\n'
        )

    return results


if __name__ == '__main__':
    main()
