"""What a run can use, and the batch size / worker count that fits it.

``probe`` reads the memory, cores and GPU memory this process can actually use
(container and HPC limits included), and ``plan`` turns those plus the
measured per-worker costs in ``COSTS`` into a batch size and worker count.
Explicit user values are always honoured, with a warning when they exceed the
estimate; they are never quietly reduced. Kept private.
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

# Fraction of probed memory / GPU memory the planner leaves unused: the
# estimates come from two machines and two image sizes, other programs share the
# host, and on CUDA the caching allocator fragments.
HEADROOM = 0.2

# Image size the planner assumes when the first image's header can't be read:
# larger than any survey camera in use (BB25 is 60 MP), so it errs towards fitting.
ASSUMED_MEGAPIXELS = 100.0

# cgroup v1 reports "unlimited" as a page-rounded INT64_MAX.
_CGROUP_V1_UNLIMITED = 2**60


@dataclass(frozen=True)
class WorkerCost:
    """Measured cost of one inference worker on one backend (benchmark_concurrency)."""

    fixed_bytes: int  # model loaded and warmed, no image (RSS, plus unified GPU on Apple)
    per_mp_bytes: int  # image working set per megapixel (decode, tile views, merge)
    per_tile_bytes: int  # extra host/unified memory per tile in a batch
    gpu_fixed_bytes: int | None  # discrete GPU memory per worker (CUDA only)
    gpu_per_tile_bytes: int | None
    good_batch_sizes: tuple[int, ...]  # ascending; larger values stopped helping
    accelerator_cap: int  # more workers than this stopped raising throughput
    measured: str  # date and hardware the numbers came from

    def memory_bytes(self, batch_size: int, image_megapixels: float) -> int:
        return int(
            self.fixed_bytes
            + self.per_mp_bytes * image_megapixels
            + self.per_tile_bytes * batch_size
        )

    def gpu_bytes(self, batch_size: int) -> int | None:
        if self.gpu_fixed_bytes is None or self.gpu_per_tile_bytes is None:
            return None
        return self.gpu_fixed_bytes + self.gpu_per_tile_bytes * batch_size


# Per-backend costs, measured with benchmarks/benchmark_concurrency.py (see
# docs/development.rst to re-measure). A backend missing here has no measured
# costs: the planner keeps SAHI's historical one tile per call and one worker
# rather than borrow another backend's numbers.
_MB = 2**20
_APPLE_MEASURED = (
    '2026-12-01, M5 Pro (18 cores, 48 GB), macOS; v3 / v3-coreml on BB25 '
    '(60 MP) and scout.example (24 MP)'
)
COSTS: dict[str, WorkerCost] = {
    # MPS memory is unified, so a worker costs its RSS (650 MB) plus the MPS
    # driver's allocation (1.2 GB) plus ~120 MB per-image overhead. Per tile:
    # ~13 MB up to batch 8 (2.83 -> 2.92 GB per worker), but ~70 MB at 16 and
    # ~100-110 MB at 64-128. The planner only chooses 1 or 8, so the batch-8
    # figure is used; an explicit larger batch is under-estimated, and GPU
    # out-of-memory then halves it at run time.
    # Batch 8 gave nearly all the speed-up (6.14 -> 4.30 s/img at 60 MP); 16 was
    # no faster, and 32+ was slower at 24 MP (1.87 -> 2.76 s/img).
    'mps': WorkerCost(
        fixed_bytes=1970 * _MB,
        per_mp_bytes=15 * _MB,
        per_tile_bytes=15 * _MB,
        gpu_fixed_bytes=None,
        gpu_per_tile_bytes=None,
        good_batch_sizes=(1, 8),
        # 0.23 -> 0.31 img/s at 2 workers (batch 8, 60 MP); flat at 4, 0.21 at 8.
        accelerator_cap=2,
        measured=_APPLE_MEASURED,
    ),
    # scoutbot's CoreMLTileRunner on the Neural Engine (cpu_and_ne). Neural
    # Engine allocations are not visible in RSS, so this is the host side only.
    # Batch 32 took 1.69 -> 1.46 s/img at 60 MP; 128 was no faster and cost
    # ~500 MB more. Per tile: ~2 MB up to 32, ~4.5 MB at 128 (the larger is used).
    'coreml': WorkerCost(
        fixed_bytes=600 * _MB,
        per_mp_bytes=12 * _MB,
        per_tile_bytes=5 * _MB,
        gpu_fixed_bytes=None,
        gpu_per_tile_bytes=None,
        good_batch_sizes=(1, 8, 32),
        # 0.69 -> 0.82 / 0.87 / 0.89 img/s at 2 / 3 / 4 workers (batch 32):
        # the Neural Engine saturates near its raw ~0.93 img/s for 425 tiles.
        accelerator_cap=3,
        measured=_APPLE_MEASURED,
    ),
    # The runner on the GPU (cpu_and_gpu): ~100 MB more resident than on the
    # Neural Engine; Metal allocations may not all show in RSS. Batch 32 best
    # (0.65 / 0.68 / 0.69 img/s at 8 / 32 / 128).
    'coreml-gpu': WorkerCost(
        fixed_bytes=650 * _MB,
        per_mp_bytes=12 * _MB,
        per_tile_bytes=5 * _MB,
        gpu_fixed_bytes=None,
        gpu_per_tile_bytes=None,
        good_batch_sizes=(1, 8, 32),
        # 0.68 -> 0.82 / 0.86 / 0.85 img/s at 2 / 3 / 4 workers (batch 32, spawn).
        accelerator_cap=3,
        measured=_APPLE_MEASURED,
    ),
    # Workers alternate Neural Engine / GPU, so each is costed as the larger
    # (GPU) worker. The two accelerators run side by side.
    'coreml-mixed': WorkerCost(
        fixed_bytes=650 * _MB,
        per_mp_bytes=12 * _MB,
        per_tile_bytes=5 * _MB,
        gpu_fixed_bytes=None,
        gpu_per_tile_bytes=None,
        good_batch_sizes=(1, 8, 32),
        # 1.08 / 1.27 / 1.28 / 1.33 img/s at 2 / 4 / 6 / 8 workers (batch 32,
        # spawn): 2 Neural Engine + 2 GPU workers reach the plateau; 8 is
        # within noise of 4 at twice the memory.
        accelerator_cap=4,
        measured=_APPLE_MEASURED,
    ),
}


@dataclass(frozen=True)
class Resources:
    memory_bytes: int  # usable now: min(host available, cgroup headroom)
    cores: int  # CPUs this process may run on (affinity / Slurm aware)
    gpu_free_bytes: int | None  # free CUDA memory; None without a CUDA device
    sources: dict  # where each figure came from, for the run summary

    def as_dict(self) -> dict:
        return {
            'memory_bytes': self.memory_bytes,
            'cores': self.cores,
            'gpu_free_bytes': self.gpu_free_bytes,
            'sources': dict(self.sources),
        }


@dataclass
class Plan:
    processes: int
    batch_size: int
    backend: str
    estimate_memory_bytes: int | None = None  # all workers together
    estimate_gpu_bytes: int | None = None  # all workers together, CUDA only
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            'processes': self.processes,
            'batch_size': self.batch_size,
            'backend': self.backend,
            'estimate_memory_bytes': self.estimate_memory_bytes,
            'estimate_gpu_bytes': self.estimate_gpu_bytes,
            'reasons': list(self.reasons),
            'warnings': list(self.warnings),
        }


_COREML_BACKENDS = {
    None: 'coreml',
    'cpu_and_ne': 'coreml',
    'cpu_and_gpu': 'coreml-gpu',
    'mixed': 'coreml-mixed',
    'all': 'coreml-all',
    'cpu_only': 'coreml-cpu',
}


def backend_for(model_path, device, compute_units=None) -> str:
    """Cost-table key: coreml[-gpu|-mixed|-all|-cpu], mps, cuda or cpu."""
    if str(model_path).endswith('.mlpackage'):
        return _COREML_BACKENDS[compute_units]
    device = str(device)
    if device.startswith('cuda'):
        return 'cuda'
    if device.startswith('mps'):
        return 'mps'
    return 'cpu'


def default_batch_size(backend: str) -> int:
    """Batch size when no planner ran (a bare pipeline() call): no probing."""
    cost = COSTS.get(backend)
    return cost.good_batch_sizes[-1] if cost else 1


# --- probing ----------------------------------------------------------------


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None  # 'max' (v2 unlimited) -> None


def cgroup_memory_headroom(
    root: Path = Path('/sys/fs/cgroup'),
    proc_self_cgroup: Path = Path('/proc/self/cgroup'),
) -> int | None:
    """Memory left under this process's tightest cgroup limit, or None if unlimited.

    Walks from this process's own cgroup up to the root, because Slurm sets the
    limit on the job cgroup while tasks run in child step cgroups. Handles
    cgroup v2 (memory.max / memory.current) and v1 (memory.limit_in_bytes /
    memory.usage_in_bytes).
    """
    try:
        lines = proc_self_cgroup.read_text().splitlines()
    except OSError:
        return None
    if not root.exists():
        return None

    for line in lines:
        hierarchy, _, rest = line.partition(':')
        controllers, _, path = rest.partition(':')
        if hierarchy == '0' and controllers == '':
            base, limit_name, usage_name = root, 'memory.max', 'memory.current'
        elif 'memory' in controllers.split(','):
            base = root / 'memory'
            limit_name, usage_name = 'memory.limit_in_bytes', 'memory.usage_in_bytes'
        else:
            continue
        headrooms = []
        directory = base / path.lstrip('/')
        while True:
            limit = _read_int(directory / limit_name)
            usage = _read_int(directory / usage_name)
            if limit is not None and usage is not None and limit < _CGROUP_V1_UNLIMITED:
                headrooms.append(max(0, limit - usage))
            if directory == base or base not in directory.parents:
                break
            directory = directory.parent
        return min(headrooms) if headrooms else None
    return None


def _available_memory() -> int:
    import psutil

    return int(psutil.virtual_memory().available)


def _cuda_mem_get_info(device) -> int:
    import torch

    free, _total = torch.cuda.mem_get_info(torch.device(device))
    return int(free)


def _cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()  # counts devices; creates no CUDA context


def _has_forkserver() -> bool:
    import multiprocessing

    return 'forkserver' in multiprocessing.get_all_start_methods()


def _cuda_free_bytes_in_child(device) -> int:
    # Asking in a short-lived child keeps the parent free of a CUDA context,
    # which would otherwise hold GPU memory for the whole run. forkserver, the
    # same context family the workers use.
    import multiprocessing

    ctx = multiprocessing.get_context('forkserver')
    with ctx.Pool(1) as pool:
        return pool.apply(_cuda_mem_get_info, (device,))


def _usable_cores() -> tuple[int, str]:
    """CPUs this process may run on, honouring Slurm / taskset affinity, and the source."""
    if hasattr(os, 'process_cpu_count'):  # Python 3.13+
        return os.process_cpu_count() or 1, 'os.process_cpu_count'
    # Before 3.13, os.cpu_count() reports the whole host even inside a Slurm
    # allocation; the affinity set is what the job may use (Linux only).
    if hasattr(os, 'sched_getaffinity'):
        return len(os.sched_getaffinity(0)) or 1, 'os.sched_getaffinity'
    return os.cpu_count() or 1, 'os.cpu_count'


def probe(device) -> Resources:
    host = _available_memory()
    cgroup = cgroup_memory_headroom()  # None off Linux: no /proc/self/cgroup
    if cgroup is not None and cgroup < host:
        memory, memory_source = cgroup, 'cgroup'
    else:
        memory, memory_source = host, 'psutil'

    cores, cores_source = _usable_cores()

    gpu_free = None
    sources = {'memory': memory_source, 'cores': cores_source}
    if str(device).startswith('cuda'):
        if _cuda_available() and not _has_forkserver():
            # Windows: the probe child needs forkserver. Planning runs even for
            # --processes 1, so plan without a GPU budget instead of failing a
            # sequential run that works.
            log.warning(
                f'{device}: no forkserver start method on this platform, so free '
                'GPU memory is not probed; planning without a GPU budget'
            )
            sources['gpu'] = 'unavailable (no forkserver)'
        elif _cuda_available():
            gpu_free = _cuda_free_bytes_in_child(device)
            sources['gpu'] = 'torch.cuda.mem_get_info'
        else:
            # Inference will fail on this device anyway, with torch's own error.
            log.warning(f'{device} requested but CUDA is unavailable; no GPU budget')
            sources['gpu'] = 'unavailable'
    # Apple GPU and Neural Engine share system memory, so `memory` covers them.
    return Resources(
        memory_bytes=memory, cores=cores, gpu_free_bytes=gpu_free, sources=sources
    )


# --- planning ---------------------------------------------------------------


def _gb(value) -> str:
    return f'{value / 2**30:.1f} GB'


def _largest_fitting_batch(cost, workers, budget, gpu_budget, megapixels):
    for batch in reversed(cost.good_batch_sizes):
        if workers * cost.memory_bytes(batch, megapixels) > budget:
            continue
        gpu = cost.gpu_bytes(batch)
        if gpu_budget is not None and gpu is not None and workers * gpu > gpu_budget:
            continue
        return batch
    return None


def plan(
    resources: Resources,
    *,
    backend: str,
    image_megapixels: float | None,
    requested_processes,
    requested_batch_size: int | None,
    costs: dict | None = None,
) -> Plan:
    """Choose the worker count and batch size for this run.

    ``requested_processes`` is an int (used exactly) or ``'auto'``;
    ``requested_batch_size`` is an int (used exactly) or None. Under ``auto``
    the planner aims for min(cores - 1, the backend's accelerator cap) workers,
    gives each the largest measured-good batch fitting its share of memory, and
    drops a worker only when even batch size 1 would not fit.
    """
    costs = COSTS if costs is None else costs
    cost = costs.get(backend)
    auto = requested_processes == 'auto'
    reasons: list[str] = []
    warnings: list[str] = []

    if cost is None:
        chosen = Plan(
            processes=1 if auto else int(requested_processes),
            batch_size=requested_batch_size or 1,
            backend=backend,
            reasons=[
                f'no measured costs for {backend}: one tile per call and one '
                'worker unless set explicitly (re-measure with '
                'benchmarks/benchmark_concurrency.py)'
            ],
        )
        for reason in chosen.reasons:
            log.info(reason)
        return chosen

    if image_megapixels is None:
        image_megapixels = ASSUMED_MEGAPIXELS
        reasons.append(f'image size unknown: assumed {ASSUMED_MEGAPIXELS:.0f} MP')

    budget = resources.memory_bytes * (1 - HEADROOM)
    gpu_budget = (
        resources.gpu_free_bytes * (1 - HEADROOM)
        if resources.gpu_free_bytes is not None
        else None
    )
    budget_text = f'{_gb(budget)} of {_gb(resources.memory_bytes)} memory'
    if gpu_budget is not None:
        budget_text += f', {_gb(gpu_budget)} of {_gb(resources.gpu_free_bytes)} GPU'

    if auto and requested_batch_size is None:
        target = max(1, min(resources.cores - 1, cost.accelerator_cap))
        processes, batch = 1, None
        for workers in range(target, 0, -1):
            batch = _largest_fitting_batch(
                cost, workers, budget, gpu_budget, image_megapixels
            )
            if batch is not None:
                processes = workers
                break
        if batch is None:
            batch = 1
        reasons.append(
            f'{processes} workers x batch size {batch}: aims for '
            f'min(cores - 1 = {resources.cores - 1}, accelerator cap = '
            f'{cost.accelerator_cap}) workers, each with the largest measured-good '
            f'batch fitting {budget_text}'
        )
    elif auto:
        batch = int(requested_batch_size)  # type: ignore[arg-type]
        caps = {
            'memory': int(budget // cost.memory_bytes(batch, image_megapixels)),
            'cores - 1': resources.cores - 1,
            'accelerator cap': cost.accelerator_cap,
        }
        gpu = cost.gpu_bytes(batch)
        if gpu_budget is not None and gpu is not None:
            caps['GPU memory'] = int(gpu_budget // gpu)
        limit = min(caps, key=lambda name: caps[name])
        processes = max(1, caps[limit])
        reasons.append(f'batch size {batch} set explicitly')
        reasons.append(f'{processes} workers: limited by {limit} ({budget_text})')
    else:
        processes = int(requested_processes)
        reasons.append(f'{processes} workers set explicitly')
        if requested_batch_size is not None:
            batch = int(requested_batch_size)
            reasons.append(f'batch size {batch} set explicitly')
        else:
            fitted = _largest_fitting_batch(
                cost, processes, budget, gpu_budget, image_megapixels
            )
            batch = fitted or 1
            reasons.append(
                f'batch size {batch}: largest measured-good value fitting '
                f'{budget_text} across {processes} workers'
            )

    total = processes * cost.memory_bytes(batch, image_megapixels)
    gpu_each = cost.gpu_bytes(batch)
    gpu_total = processes * gpu_each if gpu_each is not None else None
    over_memory = total > budget
    over_gpu = gpu_budget is not None and gpu_total is not None and gpu_total > gpu_budget
    if over_memory or over_gpu:
        estimate = f'estimated {_gb(total)} memory'
        if gpu_total is not None:
            estimate += f', {_gb(gpu_total)} GPU'
        if not auto or requested_batch_size is not None:
            warnings.append(
                f'requested {processes} workers x batch size {batch} exceed the '
                f'estimate: {estimate} against {budget_text}; continuing as asked'
            )
        else:
            warnings.append(
                f'even 1 worker at batch size 1 does not fit: {estimate} against '
                f'{budget_text}; the run is likely to swap'
            )

    chosen = Plan(
        processes=processes,
        batch_size=batch,
        backend=backend,
        estimate_memory_bytes=total,
        estimate_gpu_bytes=gpu_total,
        reasons=reasons,
        warnings=warnings,
    )
    for reason in reasons:
        log.info(reason)
    for warning in warnings:
        log.warning(warning)
    return chosen


# --- run-summary record -----------------------------------------------------


def _swap_used() -> int:
    import psutil

    return int(psutil.swap_memory().used)


def start_record(resources: Resources, chosen: Plan) -> dict:
    """The summary's ``resources`` block, opened before the run starts."""
    return {
        'probed': resources.as_dict(),
        'plan': chosen.as_dict(),
        'swap_used_start_bytes': _swap_used(),
    }


def finish_record(record: dict) -> dict:
    """Close a ``start_record`` block: a swap increase shows an estimate was too optimistic."""
    finished = dict(record)
    finished['swap_used_end_bytes'] = _swap_used()
    finished['swap_used_delta_bytes'] = (
        finished['swap_used_end_bytes'] - record['swap_used_start_bytes']
    )
    return finished
