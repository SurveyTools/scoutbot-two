# -*- coding: utf-8 -*-
"""Tests for scoutbot._resources: resource probing and the batch/worker planner."""

import pytest

from scoutbot._resources import (
    Resources,
    WorkerCost,
    cgroup_memory_headroom,
    plan,
    probe,
)

GB = 2**30
MB = 2**20

# A synthetic cost table so the tests pin the planner's arithmetic, not today's
# measured numbers (those live in scoutbot._resources.COSTS).
FAKE_APPLE = WorkerCost(
    fixed_bytes=700 * MB,
    per_mp_bytes=15 * MB,
    per_tile_bytes=60 * MB,
    gpu_fixed_bytes=None,
    gpu_per_tile_bytes=None,
    good_batch_sizes=(1, 8, 16, 32, 64),
    accelerator_cap=6,
    measured='test fixture',
)
FAKE_CUDA = WorkerCost(
    fixed_bytes=1500 * MB,
    per_mp_bytes=15 * MB,
    per_tile_bytes=5 * MB,
    gpu_fixed_bytes=600 * MB,
    gpu_per_tile_bytes=40 * MB,
    good_batch_sizes=(1, 8, 16, 32, 64, 128),
    accelerator_cap=8,
    measured='test fixture',
)
COSTS = {'mps': FAKE_APPLE, 'cuda': FAKE_CUDA}


def _res(memory_gb, cores=18, gpu_free_gb=None):
    return Resources(
        memory_bytes=int(memory_gb * GB),
        cores=cores,
        gpu_free_bytes=None if gpu_free_gb is None else int(gpu_free_gb * GB),
        sources={},
    )


def _plan(resources, backend='mps', processes='auto', batch_size=None, mp=60.0):
    return plan(
        resources,
        backend=backend,
        image_megapixels=mp,
        requested_processes=processes,
        requested_batch_size=batch_size,
        costs=COSTS,
    )


class TestPlanner:
    def test_small_machine_gets_fewer_workers_and_smaller_batch(self):
        small = _plan(_res(8))
        large = _plan(_res(48))

        assert small.processes < large.processes
        assert small.batch_size < large.batch_size
        assert large.batch_size == 64  # largest measured-good value
        assert large.processes == 6  # accelerator cap

    def test_plan_fits_the_budget_with_headroom(self):
        chosen = _plan(_res(8))
        per_worker = FAKE_APPLE.memory_bytes(chosen.batch_size, 60.0)

        assert chosen.processes * per_worker <= 0.8 * 8 * GB

    def test_smaller_gpu_gets_smaller_cuda_batch(self):
        six = _plan(_res(64, gpu_free_gb=6), backend='cuda', processes=4)
        twelve = _plan(_res(64, gpu_free_gb=12), backend='cuda', processes=4)

        assert six.batch_size < twelve.batch_size

    def test_cuda_auto_workers_capped_by_gpu_memory(self):
        chosen = _plan(_res(256, gpu_free_gb=6), backend='cuda')
        gpu_per_worker = FAKE_CUDA.gpu_bytes(chosen.batch_size)

        assert chosen.processes * gpu_per_worker <= 0.8 * 6 * GB
        assert chosen.processes < 8

    def test_cpu_affinity_caps_auto_workers(self):
        chosen = _plan(_res(256, cores=4))

        assert chosen.processes == 3  # cores - 1

    def test_explicit_values_above_estimate_are_kept_with_a_warning(self, caplog):
        with caplog.at_level('WARNING'):
            chosen = _plan(_res(8), processes=8, batch_size=64)

        assert (chosen.processes, chosen.batch_size) == (8, 64)
        assert chosen.warnings
        assert 'exceed' in caplog.text

    def test_floor_when_nothing_fits(self, caplog):
        with caplog.at_level('WARNING'):
            chosen = _plan(_res(0.5))

        assert (chosen.processes, chosen.batch_size) == (1, 1)
        assert any('swap' in w for w in chosen.warnings)

    def test_unmeasured_backend_keeps_sahi_one_tile_and_one_worker(self):
        chosen = plan(
            _res(48),
            backend='cuda',
            image_megapixels=60.0,
            requested_processes='auto',
            requested_batch_size=None,
            costs={},
        )

        assert (chosen.processes, chosen.batch_size) == (1, 1)
        assert any('no measured costs' in r for r in chosen.reasons)

    def test_explicit_processes_one_is_not_planned_upward(self):
        chosen = _plan(_res(48), processes=1)

        assert chosen.processes == 1
        assert chosen.batch_size == 64

    def test_unknown_image_size_assumes_a_large_image(self):
        from scoutbot._resources import ASSUMED_MEGAPIXELS

        unknown = _plan(_res(16), mp=None)
        assumed = _plan(_res(16), mp=ASSUMED_MEGAPIXELS)

        assert (unknown.processes, unknown.batch_size) == (
            assumed.processes,
            assumed.batch_size,
        )
        assert any('assumed' in r for r in unknown.reasons)

    def test_as_dict_is_json_ready(self):
        import json

        chosen = _plan(_res(16))
        record = chosen.as_dict()

        json.dumps(record)
        assert record['processes'] == chosen.processes
        assert record['batch_size'] == chosen.batch_size
        assert record['reasons'] == chosen.reasons


def _cgroup_v2(tmp_path, chain):
    """Build a cgroup v2 tree; ``chain`` is [(relpath, max, current), ...] root-first."""
    root = tmp_path / 'cgroup'
    for rel, limit, current in chain:
        d = root / rel if rel else root
        d.mkdir(parents=True, exist_ok=True)
        if limit is not None:
            (d / 'memory.max').write_text(f'{limit}\n')
            (d / 'memory.current').write_text(f'{current}\n')
    leaf = chain[-1][0]
    proc = tmp_path / 'proc_self_cgroup'
    proc.write_text(f'0::/{leaf}\n')
    return root, proc


class TestCgroup:
    def test_v2_limit_minus_usage(self, tmp_path):
        root, proc = _cgroup_v2(tmp_path, [('', None, None), ('job', 8 * GB, 3 * GB)])

        assert cgroup_memory_headroom(root, proc) == 5 * GB

    def test_v2_takes_tightest_ancestor(self, tmp_path):
        # Slurm limits the job cgroup; the task runs in an unlimited child.
        root, proc = _cgroup_v2(
            tmp_path,
            [('', None, None), ('job', 8 * GB, 2 * GB), ('job/step', 'max', 2 * GB)],
        )

        assert cgroup_memory_headroom(root, proc) == 6 * GB

    def test_v2_unlimited_is_none(self, tmp_path):
        root, proc = _cgroup_v2(tmp_path, [('', None, None), ('svc', 'max', GB)])

        assert cgroup_memory_headroom(root, proc) is None

    def test_v1_limit_minus_usage(self, tmp_path):
        root = tmp_path / 'cgroup'
        d = root / 'memory' / 'slurm' / 'job_1'
        d.mkdir(parents=True)
        (d / 'memory.limit_in_bytes').write_text(f'{4 * GB}\n')
        (d / 'memory.usage_in_bytes').write_text(f'{GB}\n')
        proc = tmp_path / 'proc_self_cgroup'
        proc.write_text('5:cpu:/\n4:memory:/slurm/job_1\n')

        assert cgroup_memory_headroom(root, proc) == 3 * GB

    def test_v1_unlimited_sentinel_is_none(self, tmp_path):
        root = tmp_path / 'cgroup'
        d = root / 'memory'
        d.mkdir(parents=True)
        (d / 'memory.limit_in_bytes').write_text('9223372036854771712\n')
        (d / 'memory.usage_in_bytes').write_text(f'{GB}\n')
        proc = tmp_path / 'proc_self_cgroup'
        proc.write_text('4:memory:/\n')

        assert cgroup_memory_headroom(root, proc) is None

    def test_no_cgroup_fs_is_none(self, tmp_path):
        assert cgroup_memory_headroom(tmp_path / 'absent', tmp_path / 'absent2') is None


class TestProbe:
    def test_cgroup_limit_below_host_memory_wins(self, monkeypatch):
        from scoutbot import _resources

        monkeypatch.setattr(_resources, '_available_memory', lambda: 40 * GB)
        monkeypatch.setattr(_resources, 'cgroup_memory_headroom', lambda: 6 * GB)

        found = probe('cpu')

        assert found.memory_bytes == 6 * GB
        assert found.sources['memory'] == 'cgroup'
        assert found.gpu_free_bytes is None

    def test_host_memory_when_no_cgroup_limit(self, monkeypatch):
        from scoutbot import _resources

        monkeypatch.setattr(_resources, '_available_memory', lambda: 40 * GB)
        monkeypatch.setattr(_resources, 'cgroup_memory_headroom', lambda: None)

        found = probe('mps')

        assert found.memory_bytes == 40 * GB
        assert found.sources['memory'] == 'psutil'

    def test_cores_respect_affinity(self, monkeypatch):
        import os

        monkeypatch.setattr(os, 'process_cpu_count', lambda: 3, raising=False)

        assert probe('cpu').cores == 3

    def test_cores_respect_affinity_before_python_3_13(self, monkeypatch):
        # os.process_cpu_count is 3.13+; Slurm nodes often run 3.11/3.12, where
        # os.cpu_count() would report the whole node.
        import os

        monkeypatch.delattr(os, 'process_cpu_count', raising=False)
        monkeypatch.setattr(os, 'sched_getaffinity', lambda pid: {0, 1, 2}, raising=False)
        monkeypatch.setattr(os, 'cpu_count', lambda: 64)

        assert probe('cpu').cores == 3

    def test_cores_fall_back_to_cpu_count_without_affinity(self, monkeypatch):
        import os

        monkeypatch.delattr(os, 'process_cpu_count', raising=False)
        monkeypatch.delattr(os, 'sched_getaffinity', raising=False)  # macOS, Windows
        monkeypatch.setattr(os, 'cpu_count', lambda: 12)

        assert probe('cpu').cores == 12

    def test_cuda_free_memory_is_queried_out_of_process(self, monkeypatch):
        from scoutbot import _resources

        calls = []
        monkeypatch.setattr(
            _resources,
            '_cuda_free_bytes_in_child',
            lambda device: calls.append(device) or 7 * GB,
        )

        monkeypatch.setattr(_resources, '_cuda_available', lambda: True)
        # The child needs forkserver; pin it so this runs on Windows CI too.
        monkeypatch.setattr(_resources, '_has_forkserver', lambda: True)

        found = probe('cuda:0')

        assert calls == ['cuda:0']
        assert found.gpu_free_bytes == 7 * GB

    def test_cuda_device_without_cuda_skips_the_child(self, monkeypatch, caplog):
        from scoutbot import _resources

        monkeypatch.setattr(_resources, '_cuda_available', lambda: False)
        monkeypatch.setattr(
            _resources,
            '_cuda_free_bytes_in_child',
            lambda device: pytest.fail('must not start a CUDA child'),
        )

        with caplog.at_level('WARNING'):
            found = probe('cuda:0')

        assert found.gpu_free_bytes is None
        assert found.sources['gpu'] == 'unavailable'
        assert 'CUDA' in caplog.text

    def test_cuda_without_forkserver_skips_the_child(self, monkeypatch, caplog):
        # Windows has no forkserver; the probe must not stop a sequential CUDA
        # run that would otherwise work.
        import multiprocessing

        from scoutbot import _resources

        monkeypatch.setattr(_resources, '_cuda_available', lambda: True)
        monkeypatch.setattr(multiprocessing, 'get_all_start_methods', lambda: ['spawn'])
        monkeypatch.setattr(
            multiprocessing,
            'get_context',
            lambda method=None: pytest.fail(f'must not request a {method} context'),
        )

        with caplog.at_level('WARNING'):
            found = probe('cuda:0')

        assert found.gpu_free_bytes is None
        assert found.sources['gpu'] == 'unavailable (no forkserver)'
        assert 'forkserver' in caplog.text


@pytest.mark.parametrize(
    'model_path,device,expected',
    [
        ('/m/x.mlpackage', 'cpu', 'coreml'),
        ('/m/x.pt', 'mps', 'mps'),
        ('/m/x.pt', 'cuda:0', 'cuda'),
        ('/m/x.pt', 'cuda', 'cuda'),
        ('/m/x.pt', 'cpu', 'cpu'),
    ],
)
def test_backend_for(model_path, device, expected):
    from scoutbot._resources import backend_for

    assert backend_for(model_path, device) == expected


class TestMeasuredCostTable:
    """Sanity checks on the measured COSTS table (real numbers, not the fixture)."""

    def test_apple_backends_are_measured_and_cuda_is_not_borrowed(self):
        from scoutbot._resources import COSTS

        assert {'mps', 'coreml', 'coreml-gpu', 'coreml-mixed'} <= set(COSTS)
        for backend, cost in COSTS.items():
            assert cost.good_batch_sizes == tuple(sorted(cost.good_batch_sizes))
            assert cost.good_batch_sizes[0] == 1
            assert cost.accelerator_cap >= 1
            assert cost.measured, f'{backend} must say where its numbers came from'

    @pytest.mark.parametrize('backend', ['mps', 'coreml', 'coreml-gpu', 'coreml-mixed'])
    def test_auto_on_a_16_gb_mac_fits_and_uses_fewer_workers_than_48_gb(self, backend):
        from scoutbot._resources import COSTS

        def chosen(memory_gb):
            return plan(
                _res(memory_gb, cores=18),
                backend=backend,
                image_megapixels=60.2,
                requested_processes='auto',
                requested_batch_size=None,
            )

        small, large = chosen(16 * 0.6), chosen(48 * 0.8)  # typical free memory
        assert not small.warnings and not large.warnings
        assert small.processes <= large.processes <= COSTS[backend].accelerator_cap


@pytest.mark.parametrize(
    'compute_units,expected',
    [
        (None, 'coreml'),
        ('cpu_and_ne', 'coreml'),
        ('cpu_and_gpu', 'coreml-gpu'),
        ('mixed', 'coreml-mixed'),
        ('all', 'coreml-all'),
        ('cpu_only', 'coreml-cpu'),
    ],
)
def test_backend_for_coreml_compute_units(compute_units, expected):
    from scoutbot._resources import backend_for

    assert backend_for('/m/x.mlpackage', 'cpu', compute_units) == expected


def test_mixed_auto_on_a_large_mac_runs_two_of_each():
    chosen = plan(
        _res(48 * 0.6, cores=18),
        backend='coreml-mixed',
        image_megapixels=60.2,
        requested_processes='auto',
        requested_batch_size=None,
    )
    assert (chosen.processes, chosen.batch_size) == (4, 32)


def test_mps_on_a_16_gb_mac_batches_rather_than_falling_to_one_tile():
    # The planner only chooses MPS batch 1 or 8, so its per-tile cost must be
    # right at 8 (measured ~13 MB/tile), not the 64-128 slope.
    chosen = plan(
        _res(8, cores=10),
        backend='mps',
        image_megapixels=60.2,
        requested_processes='auto',
        requested_batch_size=None,
    )
    assert (chosen.processes, chosen.batch_size) == (2, 8)
