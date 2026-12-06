"""Tests for the multiprocess batch orchestration helpers."""

import json
import multiprocessing
import sys
from unittest.mock import MagicMock

import pytest

from scoutbot._batch_mp import (
    BatchWork,
    _effective_processes,
    _load_processed,
    _parse_result_timeout,
    make_mp_submit,
    plan_work,
    run_batch,
)


def _write_jsonl(path, records):
    path.write_text(''.join(json.dumps(r) + '\n' for r in records))


def test_load_processed_returns_non_error_filepaths(tmp_path):
    out = tmp_path / 'out.jsonl'
    _write_jsonl(
        out,
        [
            {'filepath': 'a.jpg', 'wic': 0.1, 'detections': []},
            {'filepath': 'b.jpg', 'error': 'boom'},  # error -> not processed
            {'filepath': 'c.jpg', 'wic': 0.2, 'detections': []},
        ],
    )
    assert _load_processed(out) == {'a.jpg', 'c.jpg'}


def test_load_processed_ignores_blank_and_malformed_lines(tmp_path):
    out = tmp_path / 'out.jsonl'
    out.write_text(
        '\n{not json}\n' + json.dumps({'filepath': 'a.jpg', 'wic': 0.1}) + '\n'
    )
    assert _load_processed(out) == {'a.jpg'}


def test_load_processed_missing_file_is_empty(tmp_path):
    assert _load_processed(tmp_path / 'nope.jsonl') == set()


def test_plan_work_filters_and_counts(tmp_path):
    out = tmp_path / 'out.jsonl'
    _write_jsonl(out, [{'filepath': 'a.jpg', 'wic': 0.1, 'detections': []}])
    work = plan_work(['a.jpg', 'b.jpg', 'c.jpg'], out)
    assert isinstance(work, BatchWork)
    assert work.remaining == ['b.jpg', 'c.jpg']
    assert work.skipped_count == 1
    assert work.total_count == 3


def test_parse_result_timeout_falls_back_on_invalid_value(monkeypatch):
    monkeypatch.setenv('SCOUTBOT_MP_RESULT_TIMEOUT', 'not-a-number')
    assert _parse_result_timeout() == 600.0


def test_parse_result_timeout_accepts_valid_value(monkeypatch):
    monkeypatch.setenv('SCOUTBOT_MP_RESULT_TIMEOUT', '42')
    assert _parse_result_timeout() == 42.0


def _meta(mode='multiprocess', processes=2):
    return {
        'mode': mode,
        'start_method': 'forkserver' if mode == 'multiprocess' else None,
        'processes': processes,
        'default_pid': 999,
        'base': {'name': 'batch_resumable', 'config': 'v3'},
    }


def _fake_submit(results):
    def submit(remaining):
        yield from results

    return submit


def test_run_batch_writes_completion_order_with_flush(tmp_path):
    out = tmp_path / 'out.jsonl'
    results = [
        (
            'b.jpg',
            {'filepath': 'b.jpg', 'wic': 0.2, 'detections': []},
            [
                {'name': 'pipeline', 'duration_ns': 2_000_000_000, 'worker_pid': 7},
                {
                    'name': 'perform_inference',
                    'duration_ns': 1_000_000_000,
                    'worker_pid': 7,
                },
            ],
        ),
        (
            'a.jpg',
            {'filepath': 'a.jpg', 'wic': 0.1, 'detections': []},
            [
                {'name': 'pipeline', 'duration_ns': 2_000_000_000, 'worker_pid': 8},
                {
                    'name': 'perform_inference',
                    'duration_ns': 1_000_000_000,
                    'worker_pid': 8,
                },
            ],
        ),
    ]
    work = BatchWork(remaining=['a.jpg', 'b.jpg'], skipped_count=0, total_count=2)
    summary = run_batch(work, out, _fake_submit(results), summary_meta=_meta())
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r['filepath'] for r in lines] == ['b.jpg', 'a.jpg']  # completion order
    assert summary['processed'] == 2 and summary['skipped'] == 0 and summary['total'] == 2
    assert summary['errors'] == 0


def test_run_batch_reflects_injected_counts(tmp_path):
    out = tmp_path / 'out.jsonl'
    work = BatchWork(remaining=['a.jpg'], skipped_count=3, total_count=4)
    results = [('a.jpg', {'filepath': 'a.jpg', 'wic': 0.1, 'detections': []}, [])]
    summary = run_batch(work, out, _fake_submit(results), summary_meta=_meta())
    assert summary['skipped'] == 3 and summary['total'] == 4 and summary['processed'] == 1


def test_run_batch_attaches_provenance(tmp_path):
    out = tmp_path / 'out.jsonl'
    work = BatchWork(remaining=['a.jpg'], skipped_count=0, total_count=1)
    results = [('a.jpg', {'filepath': 'a.jpg', 'wic': 0.1, 'detections': []}, [])]
    run_batch(
        work,
        out,
        _fake_submit(results),
        summary_meta=_meta(),
        provenance={'model_name': 'scoutbot-v3'},
    )
    rec = json.loads(out.read_text().splitlines()[0])
    assert rec['model'] == {'model_name': 'scoutbot-v3'}


def test_run_batch_counts_error_records(tmp_path):
    out = tmp_path / 'out.jsonl'
    work = BatchWork(remaining=['a.jpg', 'b.jpg'], skipped_count=0, total_count=2)
    results = [
        ('a.jpg', {'filepath': 'a.jpg', 'wic': 0.1, 'detections': []}, []),
        ('b.jpg', {'filepath': 'b.jpg', 'error': 'boom'}, []),
    ]
    summary = run_batch(
        work,
        out,
        _fake_submit(results),
        summary_meta=_meta(),
        provenance={'model_name': 'scoutbot-v3'},
    )
    assert summary['processed'] == 1 and summary['errors'] == 1
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert any('error' in r for r in lines)
    success_record = next(r for r in lines if 'error' not in r)
    error_record = next(r for r in lines if 'error' in r)
    # success record gets the provenance block ...
    assert success_record['model'] == {'model_name': 'scoutbot-v3'}
    # ... but an error record is NOT given a provenance block, even when set
    assert 'model' not in error_record


def test_run_batch_fail_fast_on_lost_worker(tmp_path):
    out = tmp_path / 'out.jsonl'
    work = BatchWork(
        remaining=['a.jpg', 'b.jpg', 'c.jpg'], skipped_count=0, total_count=3
    )

    class WorkerDied(Exception):
        pass

    def submit(remaining):
        yield ('a.jpg', {'filepath': 'a.jpg', 'wic': 0.1, 'detections': []}, [])
        raise WorkerDied('worker 2 exited')

    with pytest.raises(WorkerDied):
        run_batch(work, out, submit, summary_meta=_meta())
    # partial output intact and flushed: the one completed result survived
    lines = out.read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])['filepath'] == 'a.jpg'


class _FakeAsyncResultIter:
    """Stand-in for ``multiprocessing.pool.IMapUnorderedIterator``.

    ``submit`` only ever calls ``.next(timeout=...)`` on the real iterator, so
    that is the only method this fake needs. Items are yielded in order;
    an item that is an ``Exception`` instance is raised instead of returned,
    which lets a test script a mid-stream ``TimeoutError``.
    """

    def __init__(self, items):
        self._items = list(items)
        self._idx = 0

    def next(self, timeout=None):
        if self._idx >= len(self._items):
            raise StopIteration
        item = self._items[self._idx]
        self._idx += 1
        if isinstance(item, Exception):
            raise item
        return item


def _fake_ctx(fake_iter):
    """A MagicMock standing in for multiprocessing.get_context('forkserver').

    Satisfies ``ctx.set_forkserver_preload(...)``, the ``with ctx.Pool(...) as
    pool:`` context-manager protocol, and ``pool.imap_unordered(...)``
    returning the caller-supplied fake iterator -- no real pool/process is
    ever created.
    """
    pool = MagicMock()
    pool.imap_unordered.return_value = fake_iter
    pool_cm = MagicMock()
    pool_cm.__enter__.return_value = pool
    pool_cm.__exit__.return_value = False
    ctx = MagicMock()
    ctx.Pool.return_value = pool_cm
    return ctx


def _make_submit(monkeypatch, fake_iter):
    ctx = _fake_ctx(fake_iter)
    monkeypatch.setattr(
        'scoutbot._batch_mp.multiprocessing.get_context', lambda name: ctx
    )
    return make_mp_submit(
        model_path='/fake',
        effective_run_config={},
        config_name='v3',
        backend_device='cpu',
        processes=2,
    )


def test_mp_submit_yields_results_in_completion_order(monkeypatch):
    results = [
        ('a.jpg', {'filepath': 'a.jpg', 'wic': 0.1, 'detections': []}, []),
        ('b.jpg', {'filepath': 'b.jpg', 'wic': 0.2, 'detections': []}, []),
    ]
    submit = _make_submit(monkeypatch, _FakeAsyncResultIter(results))
    assert list(submit(['a.jpg', 'b.jpg'])) == results


def test_mp_submit_converts_result_timeout_to_fail_fast_runtime_error(monkeypatch):
    # One good result, then a stalled/dead worker signaled by TimeoutError.
    items = [
        ('a.jpg', {'filepath': 'a.jpg', 'wic': 0.1, 'detections': []}, []),
        multiprocessing.TimeoutError(),
    ]
    submit = _make_submit(monkeypatch, _FakeAsyncResultIter(items))
    with pytest.raises(RuntimeError, match='deadline'):
        list(submit(['a.jpg', 'b.jpg']))


@pytest.mark.slow
@pytest.mark.skipif(sys.platform != 'linux', reason='forkserver path is Linux/CUDA-first')
def test_mp_submit_end_to_end_over_examples(sample_image, tmp_path):
    from scoutbot import model_store

    out = tmp_path / 'out.jsonl'
    model_path = model_store.fetch(config='v3')
    effective = {
        'confidence_threshold': 0.45,
        'slice_height': 512,
        'slice_width': 512,
        'overlap_height_ratio': 0.25,
        'overlap_width_ratio': 0.25,
        'perform_standard_pred': False,
        'postprocess_class_agnostic': True,
    }
    submit = make_mp_submit(
        model_path=model_path,
        effective_run_config=effective,
        config_name='v3',
        backend_device='cpu',
        processes=2,
    )
    work = plan_work([sample_image, sample_image], out)
    meta = {
        'mode': 'multiprocess',
        'start_method': 'forkserver',
        'processes': 2,
        'default_pid': 0,
        'base': {'name': 'batch_resumable', 'config': 'v3'},
    }
    summary = run_batch(work, out, submit, summary_meta=meta)
    assert summary['processed'] >= 1
    assert out.read_text().strip() != ''


_RUN_CONFIG = {
    'confidence_threshold': 0.45,
    'slice_height': 512,
    'slice_width': 512,
    'overlap_height_ratio': 0.25,
    'overlap_width_ratio': 0.25,
    'perform_standard_pred': False,
    'postprocess_class_agnostic': True,
}


def _platform_model():
    """(config, device, model_path) for a real multiprocess run on this host."""
    from scoutbot import model_store

    if sys.platform == 'darwin':
        cfg = model_store.CONFIGS['v3-coreml']
        path = model_store.CACHE_DIR / str(cfg['name'])
        if not path.exists():
            pytest.skip('v3-coreml bundle absent (run: scoutbot export-coreml)')
        return 'v3-coreml', 'cpu', str(path)
    return 'v3', 'cpu', model_store.fetch(config='v3')


@pytest.mark.slow
@pytest.mark.skipif(sys.platform != 'darwin', reason='Core ML runs only on macOS')
def test_mp_submit_end_to_end_coreml_on_darwin(real_image):
    image = real_image
    config, device, model_path = _platform_model()
    submit = make_mp_submit(
        model_path=model_path,
        effective_run_config=_RUN_CONFIG,
        config_name=config,
        backend_device=device,
        processes=2,
    )

    results = list(submit([image, image]))

    assert len(results) == 2
    for filepath, record, events in results:
        assert filepath == image
        assert 'error' not in record, record
        assert set(record) >= {'filepath', 'wic', 'detections', 'timestamp', 'config'}
        assert record['config'] == 'v3-coreml'
        assert any(e['name'] == 'perform_inference' for e in events)


@pytest.mark.slow
@pytest.mark.skipif(sys.platform != 'darwin', reason='MPS runs only on macOS')
def test_mp_submit_end_to_end_mps_on_darwin(real_image):
    # Regression: Metal cannot compile pipelines in forkserver children, so every
    # MPS worker failed until start_method_for() chose spawn for MPS.
    import torch

    from scoutbot import model_store

    if not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    submit = make_mp_submit(
        model_path=model_store.fetch(config='v3'),
        effective_run_config=_RUN_CONFIG,
        config_name='v3',
        backend_device='mps',
        processes=2,
    )

    results = list(submit([real_image, real_image]))

    assert [r[1].get('error') for r in results] == [None, None]


@pytest.mark.slow
@pytest.mark.skipif(sys.platform == 'win32', reason='forkserver is unavailable')
def test_closing_submit_early_leaves_no_child_processes(real_image):
    image = real_image
    config, device, model_path = _platform_model()
    submit = make_mp_submit(
        model_path=model_path,
        effective_run_config=_RUN_CONFIG,
        config_name=config,
        backend_device=device,
        processes=2,
    )

    stream = submit([image] * 4)
    next(stream)
    stream.close()  # what batch() does via contextlib.closing on an error record

    for child in multiprocessing.active_children():
        child.join(timeout=10)
    assert multiprocessing.active_children() == []


def test_effective_processes_falls_back_when_forkserver_unavailable(monkeypatch, caplog):
    # Spawn-only platform (e.g. Windows): forkserver is absent, so a >1 request
    # must clamp to sequential and warn rather than crash later in get_context.
    monkeypatch.setattr(multiprocessing, 'get_all_start_methods', lambda: ['spawn'])
    with caplog.at_level('WARNING'):
        assert _effective_processes(4) == 1
    assert 'forkserver' in caplog.text


def test_effective_processes_keeps_count_when_forkserver_available(monkeypatch, caplog):
    monkeypatch.setattr(
        multiprocessing,
        'get_all_start_methods',
        lambda: ['fork', 'spawn', 'forkserver'],
    )
    with caplog.at_level('WARNING'):
        assert _effective_processes(4) == 4
    assert 'forkserver' not in caplog.text


def test_effective_processes_sequential_request_never_warns(monkeypatch, caplog):
    # processes=1 is already sequential; no platform probe, no warning.
    monkeypatch.setattr(multiprocessing, 'get_all_start_methods', lambda: ['spawn'])
    with caplog.at_level('WARNING'):
        assert _effective_processes(1) == 1
    assert 'forkserver' not in caplog.text


@pytest.mark.parametrize(
    'device,expected',
    [('mps', 'spawn'), ('cpu', 'forkserver'), ('cuda:0', 'forkserver')],
)
def test_start_method_for_device(device, expected):
    from scoutbot._batch_mp import start_method_for

    assert start_method_for(device) == expected


@pytest.mark.parametrize('device', ['mps', 'cpu'])
def test_mp_submit_uses_the_device_start_method(monkeypatch, device):
    from scoutbot._batch_mp import start_method_for

    ctx = _fake_ctx(_FakeAsyncResultIter([]))
    requested = []

    def get_context(name):
        requested.append(name)
        return ctx

    monkeypatch.setattr('scoutbot._batch_mp.multiprocessing.get_context', get_context)
    submit = make_mp_submit(
        model_path='/fake',
        effective_run_config={},
        config_name='v3',
        backend_device=device,
        processes=2,
    )
    list(submit(['a.jpg']))

    assert requested == [start_method_for(device)]
    # Preloading is a forkserver feature; spawn workers import afresh.
    assert ctx.set_forkserver_preload.called == (requested[0] == 'forkserver')


def test_mp_init_passes_batch_size_to_the_model(monkeypatch):
    from scoutbot import _batch_mp

    built = {}

    class FakeModel:
        def __init__(self, **kwargs):
            built.update(kwargs)

    monkeypatch.setattr('scoutbot.tile_batched.Yolov8DetectionModel', FakeModel)
    _batch_mp._mp_init('/fake.pt', {'confidence_threshold': 0.45}, 'v3', 'cpu', 24)

    assert built['batch_size'] == 24


class _FakeCounter:
    """Stands in for ctx.Value('i', 0): a lock plus a mutable value."""

    def __init__(self):
        import threading

        self.value = 0
        self._lock = threading.Lock()

    def get_lock(self):
        return self._lock


class TestWorkerOverrides:
    def _init(self, monkeypatch, overrides, counter, times):
        from scoutbot import _batch_mp

        built = []

        class FakeModel:
            def __init__(self, **kwargs):
                built.append(kwargs)

        monkeypatch.setattr('scoutbot.tile_batched.Yolov8DetectionModel', FakeModel)
        for _ in range(times):
            _batch_mp._mp_init(
                '/fake.mlpackage', {}, 'v3-coreml', 'cpu', 32, overrides, counter
            )
        return built

    def test_successive_workers_cycle_through_the_overrides(self, monkeypatch):
        overrides = [{'compute_units': 'cpu_and_ne'}, {'compute_units': 'cpu_and_gpu'}]

        built = self._init(monkeypatch, overrides, _FakeCounter(), 3)

        assert [b['compute_units'] for b in built] == [
            'cpu_and_ne',
            'cpu_and_gpu',
            'cpu_and_ne',
        ]

    def test_no_overrides_pass_no_extra_arguments(self, monkeypatch):
        built = self._init(monkeypatch, None, _FakeCounter(), 1)

        assert 'compute_units' not in built[0]

    def test_events_carry_the_worker_overrides(self, monkeypatch):
        from scoutbot import _batch_mp

        overrides = [{'compute_units': 'cpu_and_gpu'}]
        self._init(monkeypatch, overrides, _FakeCounter(), 1)

        def fake_pipeline(*args, observer=None, **kwargs):
            observer.emit({'name': 'pipeline', 'duration_ns': 1})
            return 0.5, []

        monkeypatch.setattr('scoutbot.pipeline', fake_pipeline)
        _, record, events = _batch_mp._worker_process_image('a.jpg')

        assert 'error' not in record
        assert events and all(
            e['worker_overrides'] == {'compute_units': 'cpu_and_gpu'} for e in events
        )

    def test_counter_and_pool_come_from_one_context(self, monkeypatch):
        ctx = _fake_ctx(_FakeAsyncResultIter([]))
        contexts = []

        def get_context(name):
            contexts.append(name)
            return ctx

        monkeypatch.setattr('scoutbot._batch_mp.multiprocessing.get_context', get_context)
        overrides = [{'compute_units': 'cpu_and_ne'}, {'compute_units': 'cpu_and_gpu'}]
        submit = make_mp_submit(
            model_path='/fake',
            effective_run_config={},
            config_name='v3-coreml',
            backend_device='cpu',
            processes=2,
            worker_overrides=overrides,
        )
        list(submit(['a.jpg']))

        assert len(contexts) == 1, 'one context for every primitive'
        ctx.Value.assert_called_once_with('i', 0)
        initargs = ctx.Pool.call_args.kwargs['initargs']
        assert initargs[-2] == overrides
        assert initargs[-1] is ctx.Value.return_value


def test_summary_records_per_worker_overrides():
    from scoutbot._observability import build_batch_summary

    events = [
        {
            'name': 'pipeline',
            'duration_ns': 1,
            'worker_pid': 11,
            'worker_overrides': {'compute_units': 'cpu_and_ne'},
        },
        {
            'name': 'pipeline',
            'duration_ns': 1,
            'worker_pid': 12,
            'worker_overrides': {'compute_units': 'cpu_and_gpu'},
        },
    ]
    s = build_batch_summary(
        events,
        wall_ns=1,
        processes=2,
        mode='multiprocess',
        start_method='forkserver',
        processed=2,
        skipped=0,
        errors=0,
        total=2,
        default_pid=0,
        base={},
    )
    assert s['per_worker_overrides'] == {
        11: {'compute_units': 'cpu_and_ne'},
        12: {'compute_units': 'cpu_and_gpu'},
    }


def test_summary_omits_overrides_when_none():
    from scoutbot._observability import build_batch_summary

    s = build_batch_summary(
        [{'name': 'pipeline', 'duration_ns': 1, 'worker_pid': 11}],
        wall_ns=1,
        processes=1,
        mode='multiprocess',
        start_method='forkserver',
        processed=1,
        skipped=0,
        errors=0,
        total=1,
        default_pid=0,
        base={},
    )
    assert 'per_worker_overrides' not in s


@pytest.mark.parametrize(
    'overrides,expected',
    [
        (None, 'forkserver'),
        ([{'compute_units': 'cpu_and_ne'}], 'forkserver'),
        ([{'compute_units': 'cpu_only'}], 'forkserver'),
        ([{'compute_units': 'cpu_and_gpu'}], 'spawn'),
        ([{'compute_units': 'all'}], 'spawn'),
        ([{'compute_units': 'cpu_and_ne'}, {'compute_units': 'cpu_and_gpu'}], 'spawn'),
    ],
)
def test_metal_compute_units_need_spawn(overrides, expected):
    # Core ML on the GPU uses Metal, which fails intermittently in forked
    # workers ("Unable to reach MTLCompilerService"), exactly as MPS does.
    from scoutbot._batch_mp import start_method_for

    assert start_method_for('cpu', overrides) == expected


def test_mp_submit_spawns_for_gpu_overrides(monkeypatch):
    ctx = _fake_ctx(_FakeAsyncResultIter([]))
    requested = []
    monkeypatch.setattr(
        'scoutbot._batch_mp.multiprocessing.get_context',
        lambda name: requested.append(name) or ctx,
    )
    submit = make_mp_submit(
        model_path='/fake',
        effective_run_config={},
        config_name='v3-coreml',
        backend_device='cpu',
        processes=2,
        worker_overrides=[
            {'compute_units': 'cpu_and_ne'},
            {'compute_units': 'cpu_and_gpu'},
        ],
    )
    list(submit(['a.jpg']))

    assert requested == ['spawn']
    assert not ctx.set_forkserver_preload.called


@pytest.mark.slow
@pytest.mark.skipif(sys.platform != 'darwin', reason='Core ML runs only on macOS')
def test_mixed_coreml_workers_end_to_end_on_darwin(real_image):
    # Regression: GPU workers aborted in forkserver children (Metal); mixed runs
    # must spawn, and both kinds of worker must actually serve images.
    config, device, model_path = _platform_model()
    submit = make_mp_submit(
        model_path=model_path,
        effective_run_config=_RUN_CONFIG,
        config_name=config,
        backend_device=device,
        processes=2,
        batch_size=32,
        worker_overrides=[
            {'compute_units': 'cpu_and_ne'},
            {'compute_units': 'cpu_and_gpu'},
        ],
    )

    results = list(submit([real_image] * 6))

    assert [r[1].get('error') for r in results] == [None] * 6
    units = {
        e['worker_overrides']['compute_units'] for _, _, events in results for e in events
    }
    assert units == {'cpu_and_ne', 'cpu_and_gpu'}
