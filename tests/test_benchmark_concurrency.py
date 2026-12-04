# -*- coding: utf-8 -*-
"""Unit tests for the memory accounting in benchmarks/benchmark_concurrency.py."""

import importlib.util
import sys
from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture(scope='module')
def bench():
    path = (
        Path(__file__).resolve().parent.parent / 'benchmarks' / 'benchmark_concurrency.py'
    )
    spec = importlib.util.spec_from_file_location('benchmark_concurrency', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['benchmark_concurrency'] = mod
    spec.loader.exec_module(mod)
    return mod


def test_peak_rss_normalised_to_bytes(bench, monkeypatch):
    class Usage:
        ru_maxrss = 2048

    class FakeResource:  # the real module is absent on Windows
        RUSAGE_SELF = 0

        @staticmethod
        def getrusage(who):
            return Usage

    monkeypatch.setattr(bench, 'resource', FakeResource)
    monkeypatch.setattr(bench.sys, 'platform', 'linux')
    assert bench._peak_rss_bytes() == 2048 * 1024  # Linux reports KiB
    monkeypatch.setattr(bench.sys, 'platform', 'darwin')
    assert bench._peak_rss_bytes() == 2048  # macOS reports bytes


def test_summarise_memory_takes_worst_worker_and_scales_per_megapixel(bench):
    workers = {
        101: {'fixed_rss': 1000, 'peak_rss': 1600, 'fixed_gpu': 300, 'peak_gpu': 700},
        102: {'fixed_rss': 1100, 'peak_rss': 1500, 'fixed_gpu': 350, 'peak_gpu': 650},
    }

    summary = bench._summarise_memory(workers, image_megapixels=20.0)

    assert summary['workers'] == 2
    assert summary['fixed_rss_bytes'] == 1100
    assert summary['peak_rss_bytes'] == 1600
    assert summary['working_set_rss_bytes'] == 600  # worst peak - fixed of one worker
    assert summary['working_set_rss_bytes_per_mp'] == 30.0
    assert summary['fixed_gpu_bytes'] == 350
    assert summary['peak_gpu_bytes'] == 700
    assert summary['working_set_gpu_bytes'] == 400


def test_summarise_memory_without_gpu(bench):
    workers = {1: {'fixed_rss': 10, 'peak_rss': 30, 'fixed_gpu': None, 'peak_gpu': None}}

    summary = bench._summarise_memory(workers, image_megapixels=2.0)

    assert summary['fixed_gpu_bytes'] is None
    assert summary['working_set_gpu_bytes'] is None
    assert summary['working_set_rss_bytes_per_mp'] == 10.0


def test_image_megapixels_reads_header(bench, tmp_path):
    path = tmp_path / 'a.png'
    Image.new('RGB', (2000, 1500)).save(path)
    assert bench._image_megapixels(path) == 3.0


def test_cli_accepts_config_batch_size_and_limit(bench):
    args = bench._parse_args(
        ['--config', 'v3-coreml', '--batch-size', '32', '--limit', '5', '--images', 'x']
    )
    assert (args.config, args.batch_size, args.limit) == ('v3-coreml', 32, 5)


def test_cli_accepts_compute_units(bench):
    args = bench._parse_args(['--compute-units', 'mixed'])
    assert args.compute_units == 'mixed'
    with pytest.raises(SystemExit):
        bench._parse_args(['--compute-units', 'npu'])


@pytest.mark.parametrize(
    'choice,slot,expected',
    [
        (None, 0, None),
        ('ane', 3, 'cpu_and_ne'),
        ('gpu', 0, 'cpu_and_gpu'),
        ('all', 0, 'all'),
        ('cpu', 0, 'cpu_only'),
        ('mixed', 0, 'cpu_and_ne'),
        ('mixed', 1, 'cpu_and_gpu'),
        ('mixed', 2, 'cpu_and_ne'),
    ],
)
def test_worker_compute_units(bench, choice, slot, expected):
    assert bench._worker_compute_units(choice, slot) == expected


@pytest.mark.parametrize(
    'device,units,expected',
    [
        ('cpu', None, 'forkserver'),
        ('cpu', 'ane', 'forkserver'),
        ('cpu', 'gpu', 'spawn'),
        ('cpu', 'mixed', 'spawn'),
        ('mps', None, 'spawn'),
    ],
)
def test_benchmark_start_method(bench, device, units, expected):
    assert bench._start_method(device, units) == expected
