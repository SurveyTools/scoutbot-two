# -*- coding: utf-8 -*-
"""Shared pytest fixtures for ScoutBot tests."""

import logging
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest


@pytest.fixture(autouse=True, scope='session')
def shutdown_logging():
    yield
    logging.shutdown()


@pytest.fixture
def sample_image():
    """Return path to a bundled test image (from examples/)."""
    repo_root = Path(__file__).resolve().parent.parent
    img_path = repo_root / 'examples' / '0d4e4df2-7b69-91b1-1985-c8421f2f3253.jpg'
    assert img_path.exists(), f'Test image not found: {img_path}'
    return str(img_path)


@pytest.fixture
def real_image(sample_image):
    """A real JPEG to infer on: the bundled example unless it is a Git LFS pointer."""
    from scoutbot.registry.paths import get_examples_dir

    for candidate in (Path(sample_image), get_examples_dir() / 'scout.example.jpg'):
        if candidate.exists() and candidate.read_bytes()[:3] == b'\xff\xd8\xff':
            return str(candidate)
    pytest.skip('no real JPEG available (examples/ are Git LFS pointers)')


@pytest.fixture
def temp_output(tmp_path):
    """Provide a temporary output file path."""
    return tmp_path / 'output.jsonl'


@pytest.fixture
def temp_json_output(tmp_path):
    """Provide a temporary JSON output file path."""
    return tmp_path / 'output.json'


@pytest.fixture
def ultralytics_stub(monkeypatch):
    """Keep tests from importing the real ultralytics package.

    The suite patches ``ultralytics.YOLO`` in multiple places. Importing the real
    package pulls in optional platform-specific dependencies that are not needed for
    these unit tests, so replace it with a minimal stub module.
    """
    module = ModuleType('ultralytics')
    module.YOLO = MagicMock(name='YOLO')
    monkeypatch.setitem(sys.modules, 'ultralytics', module)
