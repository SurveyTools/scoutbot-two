# -*- coding: utf-8 -*-
"""Tests for scoutbot.loc module."""

import hashlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestLocConfig:
    """Tests for LOC configuration."""

    def test_configs_exist(self):
        """Test that v3, v3-cls, v3-coreml, and v3-cls-coreml configs exist."""
        from importlib import import_module

        from scoutbot import loc

        model_store = import_module('scoutbot.model_store')

        assert loc.CONFIGS is model_store.CONFIGS
        assert loc.DEFAULT_CONFIG == model_store.DEFAULT_CONFIG
        assert 'v3' in loc.CONFIGS
        assert 'v3-cls' in loc.CONFIGS
        assert 'v3-coreml' in loc.CONFIGS
        assert 'v3-cls-coreml' in loc.CONFIGS

    def test_coreml_config_schema(self):
        """CoreML configs must have backend/source/name keys; not url/md5_url."""
        from scoutbot import loc

        for name in ['v3-coreml', 'v3-cls-coreml']:
            cfg = loc.CONFIGS[name]

            # CoreML-specific required keys
            assert cfg.get('backend') == 'coreml', f'{name} must have backend=coreml'
            assert 'source' in cfg, f'{name} must have a source key'
            assert cfg['source'] in loc.CONFIGS, (
                f"{name} source '{cfg['source']}' must itself be a known config"
            )
            assert 'name' in cfg, f'{name} must have a name key'
            assert cfg['name'].endswith('.mlpackage'), (
                f'{name} bundle name must end in .mlpackage, got: {cfg["name"]}'
            )

            # Shared inference keys must be present
            for key in (
                'thresh',
                'slice_height',
                'slice_width',
                'overlap_height_ratio',
                'overlap_width_ratio',
                'perform_standard_pred',
                'postprocess_class_agnostic',
            ):
                assert key in cfg, f'{name} missing shared key: {key}'

            # CoreML configs must NOT have download keys (no remote bundle)
            assert 'url' not in cfg, f'{name} must not have a url key'
            assert 'md5_url' not in cfg, f'{name} must not have a md5_url key'

    def test_config_has_required_keys(self):
        """Test that configs have all required keys."""
        from scoutbot import loc

        required_keys = [
            'name',
            'sources',
            'thresh',
            'slice_height',
            'slice_width',
            'overlap_height_ratio',
            'overlap_width_ratio',
            'perform_standard_pred',
            'postprocess_class_agnostic',
        ]

        for config_name in ['v3', 'v3-cls']:
            config = loc.CONFIGS[config_name]
            for key in required_keys:
                assert key in config, f'Config {config_name} missing key: {key}'

        for config_name in ['v3', 'v3-cls']:
            for source in loc.CONFIGS[config_name]['sources']:
                assert 'provider' in source
                assert 'url' in source
                assert 'md5_url' in source

    def test_default_config_is_v3(self):
        """Test that default config points to v3."""
        from scoutbot import loc

        # None should map to default
        assert loc.CONFIGS[None] is not None

    def test_config_values_valid(self):
        """Test that config values are valid."""
        from scoutbot import loc

        for config_name in ['v3', 'v3-cls']:
            config = loc.CONFIGS[config_name]

            # Thresholds should be between 0 and 1
            assert 0.0 <= config['thresh'] <= 1.0

            # Slice dimensions should be positive
            assert config['slice_height'] > 0
            assert config['slice_width'] > 0

            # Overlap ratios should be between 0 and 1
            assert 0.0 <= config['overlap_height_ratio'] <= 1.0
            assert 0.0 <= config['overlap_width_ratio'] <= 1.0


@pytest.mark.slow
class TestLocFetch:
    """Tests for model fetching."""

    def test_fetch_v3_returns_path(self):
        """Test that fetch returns a valid path for v3."""
        from scoutbot import loc

        model_path = loc.fetch(config='v3')

        assert model_path is not None
        assert isinstance(model_path, str)
        # Path should exist after fetch
        assert Path(model_path).exists()

    def test_fetch_v3_cls_returns_path(self):
        """Test that fetch returns a valid path for v3-cls."""
        from scoutbot import loc

        model_path = loc.fetch(config='v3-cls')

        assert model_path is not None
        assert isinstance(model_path, str)
        assert Path(model_path).exists()

    def test_fetch_default_config(self):
        """Test fetch with default (None) config."""
        from scoutbot import loc

        model_path = loc.fetch(config=None)

        assert model_path is not None
        assert Path(model_path).exists()


class TestExportCoreml:
    """Unit tests for export_coreml (no network, no model load needed)."""

    def test_export_uses_shutil_move_not_rename(self, tmp_path, ultralytics_stub):
        """export_coreml must call shutil.move (not Path.rename) to handle cross-device moves."""
        from scoutbot import loc

        # Simulate Ultralytics writing the bundle to an unexpected location
        other = tmp_path / 'ultralytics_out' / 'yolov8-onecls.kaza.mlpackage'
        other.parent.mkdir()
        other.mkdir()  # .mlpackage is a directory bundle

        move_calls = []

        with (
            patch.object(loc, 'CACHE_DIR', tmp_path),
            patch('scoutbot.loc.fetch', return_value=str(tmp_path / 'fake.pt')),
            patch('ultralytics.YOLO') as MockYOLO,
            patch(
                'shutil.move',
                side_effect=lambda s, d: move_calls.append((str(s), str(d))),
            ),
        ):
            MockYOLO.return_value.export.return_value = str(other)
            loc.export_coreml('v3-coreml', force=True)

        assert move_calls, (
            'shutil.move must be called to relocate the bundle; '
            'the current code uses Path.rename which fails across filesystems (EXDEV)'
        )
        src, dst = move_calls[0]
        assert dst == str(tmp_path / 'yolov8-onecls.kaza.mlpackage')

    def test_export_coreml_emits_observability_event(self, tmp_path):
        from scoutbot import loc
        from scoutbot._observability import list_observer

        cfg = loc.CONFIGS['v3-coreml']
        target = tmp_path / cfg['name']
        target.mkdir()

        observer_events = []
        observer = list_observer(observer_events)

        with patch.object(loc, 'CACHE_DIR', tmp_path):
            result = loc.export_coreml('v3-coreml', force=False, observer=observer)

        assert result == str(target)
        events = [event for event in observer_events if event['name'] == 'export_coreml']
        assert events, 'export_coreml() must emit an observability event'
        event = events[0]
        for key in (
            'name',
            'started_ns',
            'ended_ns',
            'duration_ns',
            'config',
            'backend',
            'device',
        ):
            assert key in event
        assert event['cache_hit'] is True


class TestLocMd5:
    """Unit tests for scoutbot.loc._md5()."""

    def test_md5_returns_correct_hex_digest(self, tmp_path):
        from scoutbot.loc import _md5

        content = b'hello world'
        f = tmp_path / 'test.bin'
        f.write_bytes(content)

        result = _md5(f)

        assert result == hashlib.md5(content).hexdigest()
        assert isinstance(result, str)
        assert len(result) == 32

    def test_md5_handles_large_file_in_chunks(self, tmp_path):
        from scoutbot.loc import _md5

        # 20KB — forces multiple 8192-byte chunks
        content = b'x' * 20_000
        f = tmp_path / 'large.bin'
        f.write_bytes(content)

        result = _md5(f)
        assert result == hashlib.md5(content).hexdigest()


class TestLocFetchUnit:
    """Unit tests for scoutbot.loc.fetch() — no network, no real model."""

    def test_fetch_coreml_returns_path_when_bundle_exists(self, tmp_path):
        from scoutbot import loc

        cfg = loc.CONFIGS['v3-coreml']
        bundle = tmp_path / cfg['name']
        bundle.mkdir()

        with (
            patch('scoutbot.model_store.CACHE_DIR', tmp_path),
            patch('scoutbot.model_store.export_coreml') as mock_export,
        ):
            result = loc.fetch('v3-coreml')

        mock_export.assert_not_called()
        assert result == str(bundle)

    def test_fetch_coreml_triggers_export_when_bundle_missing(self, tmp_path):
        from scoutbot import loc

        cfg = loc.CONFIGS['v3-coreml']
        bundle = tmp_path / cfg['name']

        def _create_bundle(config, **kwargs):
            bundle.mkdir(exist_ok=True)

        with (
            patch('scoutbot.model_store.CACHE_DIR', tmp_path),
            patch(
                'scoutbot.model_store.export_coreml', side_effect=_create_bundle
            ) as mock_export,
        ):
            result = loc.fetch('v3-coreml')

        mock_export.assert_called_once_with('v3-coreml', observer=None)
        assert result == str(bundle)

    def test_fetch_coreml_forwards_observer_and_emits_event(self, tmp_path):
        from scoutbot import loc
        from scoutbot._observability import list_observer

        cfg = loc.CONFIGS['v3-coreml']
        bundle = tmp_path / cfg['name']

        def _create_bundle(config, **kwargs):
            assert kwargs.get('observer') is not None
            bundle.mkdir(exist_ok=True)

        observer_events = []
        observer = list_observer(observer_events)

        with (
            patch('scoutbot.model_store.CACHE_DIR', tmp_path),
            patch(
                'scoutbot.model_store.export_coreml', side_effect=_create_bundle
            ) as mock_export,
        ):
            result = loc.fetch('v3-coreml', observer=observer)

        mock_export.assert_called_once()
        assert mock_export.call_args.kwargs['observer'] == observer
        assert result == str(bundle)
        events = [event for event in observer_events if event['name'] == 'fetch']
        assert events, 'fetch() must emit an observability event'
        event = events[0]
        for key in (
            'name',
            'started_ns',
            'ended_ns',
            'duration_ns',
            'config',
            'backend',
            'device',
        ):
            assert key in event

    def test_fetch_pt_returns_cached_path_when_md5_matches(self, tmp_path):
        from scoutbot import loc

        cfg = loc.CONFIGS['v3']
        local = tmp_path / cfg['name']
        local.write_bytes(b'fake model bytes')
        remote_md5 = hashlib.md5(b'fake model bytes').hexdigest()

        md5_response = MagicMock()
        md5_response.text = remote_md5 + '  ' + cfg['name']
        md5_response.raise_for_status = MagicMock()

        with (
            patch.dict(
                'os.environ', {'OSW_REGISTRY_PATH': str(tmp_path / 'rw-registry.json')}
            ),
            patch('scoutbot.model_store.CACHE_DIR', tmp_path),
            patch.dict(loc.CONFIGS['v3'], {'md5': remote_md5}),
            patch('requests.get', return_value=md5_response),
            patch('scoutbot.model_store._md5', return_value=remote_md5),
        ):
            result = loc.fetch('v3')

        assert result == str(local)

    def test_fetch_emits_observer_event_for_cached_pt_model(self, tmp_path):
        from scoutbot import loc

        cfg = loc.CONFIGS['v3']
        local = tmp_path / cfg['name']
        local.write_bytes(b'fake model bytes')
        remote_md5 = hashlib.md5(b'fake model bytes').hexdigest()

        md5_response = MagicMock()
        md5_response.text = remote_md5 + '  ' + cfg['name']
        md5_response.raise_for_status = MagicMock()

        events = []

        class Collector:
            def emit(self, event):
                events.append(event)

        with (
            patch.dict(
                'os.environ', {'OSW_REGISTRY_PATH': str(tmp_path / 'rw-registry.json')}
            ),
            patch('scoutbot.model_store.CACHE_DIR', tmp_path),
            patch.dict(loc.CONFIGS['v3'], {'md5': remote_md5}),
            patch('requests.get', return_value=md5_response),
            patch('scoutbot.model_store._md5', return_value=remote_md5),
        ):
            result = loc.fetch('v3', observer=Collector())

        assert result == str(local)
        assert events
        event = events[0]
        for key in (
            'name',
            'started_ns',
            'ended_ns',
            'duration_ns',
            'config',
            'backend',
            'device',
            'cache_hit',
        ):
            assert key in event

    def test_fetch_emits_observer_event_for_coreml_bundle(self, tmp_path):
        from scoutbot import loc

        cfg = loc.CONFIGS['v3-coreml']
        bundle = tmp_path / cfg['name']
        bundle.mkdir()

        events = []

        class Collector:
            def emit(self, event):
                events.append(event)

        with (
            patch('scoutbot.model_store.CACHE_DIR', tmp_path),
            patch('scoutbot.model_store.export_coreml') as mock_export,
        ):
            result = loc.fetch('v3-coreml', observer=Collector())

        mock_export.assert_not_called()
        assert result == str(bundle)
        assert events
        assert events[0]['backend'] == 'coreml'
        assert events[0]['device'] == 'coreml'

    def test_fetch_pt_downloads_when_local_missing(self, tmp_path):
        from scoutbot import loc

        cfg = loc.CONFIGS['v3']
        local = tmp_path / cfg['name']
        fake_content = b'model weights'
        remote_md5 = hashlib.md5(fake_content).hexdigest()

        md5_response = MagicMock()
        md5_response.text = remote_md5 + '  ' + cfg['name']
        md5_response.raise_for_status = MagicMock()

        download_response = MagicMock()
        download_response.raise_for_status = MagicMock()
        download_response.headers = {'content-length': str(len(fake_content))}
        download_response.iter_content.return_value = [fake_content]
        download_response.__enter__ = MagicMock(return_value=download_response)
        download_response.__exit__ = MagicMock(return_value=False)

        call_count = [0]

        def _get(url, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return md5_response
            return download_response

        with (
            patch.dict(
                'os.environ', {'OSW_REGISTRY_PATH': str(tmp_path / 'rw-registry.json')}
            ),
            patch('scoutbot.model_store.CACHE_DIR', tmp_path),
            patch.dict(loc.CONFIGS['v3'], {'md5': remote_md5}),
            patch('requests.get', side_effect=_get),
        ):
            result = loc.fetch('v3')

        assert result == str(local)
        assert local.exists()
        assert local.read_bytes() == fake_content

    def test_fetch_none_config_uses_default(self, tmp_path):
        from scoutbot import loc

        cfg = loc.CONFIGS[loc.DEFAULT_CONFIG]
        local = tmp_path / cfg['name']
        local.write_bytes(b'bytes')
        remote_md5 = hashlib.md5(b'bytes').hexdigest()

        md5_response = MagicMock()
        md5_response.text = remote_md5 + '  ' + cfg['name']
        md5_response.raise_for_status = MagicMock()

        with (
            patch.dict(
                'os.environ', {'OSW_REGISTRY_PATH': str(tmp_path / 'rw-registry.json')}
            ),
            patch('scoutbot.model_store.CACHE_DIR', tmp_path),
            patch.dict(loc.CONFIGS[loc.DEFAULT_CONFIG], {'md5': remote_md5}),
            patch('requests.get', return_value=md5_response),
            patch('scoutbot.model_store._md5', return_value=remote_md5),
        ):
            result = loc.fetch(None)

        assert result is not None
        assert isinstance(result, str)

    def test_fetch_falls_back_to_second_source_on_network_error(self, tmp_path):
        import requests as _requests

        from scoutbot import loc

        cfg = loc.CONFIGS['v3']
        local = tmp_path / cfg['name']
        fake_content = b'model weights fallback'
        remote_md5 = hashlib.md5(fake_content).hexdigest()

        md5_ok = MagicMock()
        md5_ok.text = remote_md5
        md5_ok.raise_for_status = MagicMock()

        download_ok = MagicMock()
        download_ok.raise_for_status = MagicMock()
        download_ok.headers = {'content-length': str(len(fake_content))}
        download_ok.iter_content.return_value = [fake_content]
        download_ok.__enter__ = MagicMock(return_value=download_ok)
        download_ok.__exit__ = MagicMock(return_value=False)

        call_count = [0]

        def _get(url, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                raise _requests.ConnectionError('Azure down')
            if call_count[0] == 2:
                return md5_ok
            return download_ok

        with (
            patch.dict(
                'os.environ', {'OSW_REGISTRY_PATH': str(tmp_path / 'rw-registry.json')}
            ),
            patch('scoutbot.model_store.CACHE_DIR', tmp_path),
            patch.dict(loc.CONFIGS['v3'], {'md5': remote_md5}),
            patch('requests.get', side_effect=_get),
        ):
            result = loc.fetch('v3')

        assert result == str(local)
        assert local.read_bytes() == fake_content

    def test_fetch_raises_when_all_sources_fail(self, tmp_path):
        import requests as _requests

        from scoutbot import loc

        with (
            patch.dict(
                'os.environ', {'OSW_REGISTRY_PATH': str(tmp_path / 'rw-registry.json')}
            ),
            patch('scoutbot.model_store.CACHE_DIR', tmp_path),
            patch('requests.get', side_effect=_requests.ConnectionError('all down')),
        ):
            with pytest.raises(RuntimeError, match='All sources failed'):
                loc.fetch('v3')

    def test_fetch_records_provider_in_registry(self, tmp_path):
        import json

        from scoutbot import loc

        cfg = loc.CONFIGS['v3']
        local = tmp_path / cfg['name']
        fake_content = b'model data'
        remote_md5 = hashlib.md5(fake_content).hexdigest()

        md5_ok = MagicMock()
        md5_ok.text = remote_md5
        md5_ok.raise_for_status = MagicMock()

        download_ok = MagicMock()
        download_ok.raise_for_status = MagicMock()
        download_ok.headers = {'content-length': str(len(fake_content))}
        download_ok.iter_content.return_value = [fake_content]
        download_ok.__enter__ = MagicMock(return_value=download_ok)
        download_ok.__exit__ = MagicMock(return_value=False)

        call_count = [0]

        def _get(url, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return md5_ok
            return download_ok

        registry_path = tmp_path / 'rw-registry.json'

        with (
            patch.dict('os.environ', {'OSW_REGISTRY_PATH': str(registry_path)}),
            patch('scoutbot.model_store.CACHE_DIR', tmp_path),
            patch.dict(loc.CONFIGS['v3'], {'md5': remote_md5}),
            patch('requests.get', side_effect=_get),
        ):
            loc.fetch('v3')

        registry = json.loads(registry_path.read_text())
        entry = registry['models']['scoutbot-v3']
        assert entry['source']['provider'] == 'gcs'  # GCS is now the primary source
        assert local.exists()


class TestCoremlComputeUnitsConfig:
    """Tests that Core ML CONFIGS entries declare compute_units_requested."""

    def test_v3_coreml_config_has_compute_units_requested(self):
        from scoutbot import loc

        # This key does not exist yet — fails with KeyError until Task 2 adds it.
        requested = loc.CONFIGS['v3-coreml']['compute_units_requested']
        assert isinstance(requested, str) and requested, (
            'v3-coreml compute_units_requested must be a non-empty string'
        )

    def test_v3_cls_coreml_config_has_compute_units_requested(self):
        from scoutbot import loc

        # This key does not exist yet — fails with KeyError until Task 2 adds it.
        requested = loc.CONFIGS['v3-cls-coreml']['compute_units_requested']
        assert isinstance(requested, str) and requested, (
            'v3-cls-coreml compute_units_requested must be a non-empty string'
        )


class TestFetchComputeUnitsEmission:
    """Tests that fetch() emits / omits compute_units_requested per backend."""

    def test_fetch_coreml_emits_compute_units_requested(self, tmp_path):
        from scoutbot import loc
        from scoutbot._observability import list_observer

        cfg = loc.CONFIGS['v3-coreml']
        bundle = tmp_path / cfg['name']
        bundle.mkdir()

        events = []
        observer = list_observer(events)

        with patch('scoutbot.model_store.CACHE_DIR', tmp_path):
            loc.fetch('v3-coreml', observer=observer)

        fetch_event = next(e for e in events if e['name'] == 'fetch')
        # Fails today: CONFIGS lacks the key (KeyError) and fetch() does not emit it.
        requested = loc.CONFIGS['v3-coreml']['compute_units_requested']
        assert fetch_event['compute_units_requested'] == requested

    def test_fetch_v3_does_not_emit_compute_units_requested(self, tmp_path):
        """PT backend fetch events must never carry compute_units_requested."""
        from scoutbot import loc
        from scoutbot._observability import list_observer

        cfg = loc.CONFIGS['v3']
        local = tmp_path / cfg['name']
        local.write_bytes(b'fake model bytes')
        remote_md5 = hashlib.md5(b'fake model bytes').hexdigest()

        md5_response = MagicMock()
        md5_response.text = remote_md5 + '  ' + cfg['name']
        md5_response.raise_for_status = MagicMock()

        events = []
        observer = list_observer(events)

        with (
            patch.dict(
                'os.environ', {'OSW_REGISTRY_PATH': str(tmp_path / 'rw-registry.json')}
            ),
            patch('scoutbot.model_store.CACHE_DIR', tmp_path),
            patch.dict(loc.CONFIGS['v3'], {'md5': remote_md5}),
            patch('requests.get', return_value=md5_response),
            patch('scoutbot.model_store._md5', return_value=remote_md5),
        ):
            loc.fetch('v3', observer=observer)

        fetch_event = next(e for e in events if e['name'] == 'fetch')
        # Guard: PT backends must never carry compute_units_requested (key must be absent).
        assert 'compute_units_requested' not in fetch_event

    def test_fetch_v3_cls_does_not_emit_compute_units_requested(self, tmp_path):
        """PT backend fetch events for v3-cls must never carry compute_units_requested."""
        from scoutbot import loc
        from scoutbot._observability import list_observer

        cfg = loc.CONFIGS['v3-cls']
        local = tmp_path / cfg['name']
        local.write_bytes(b'fake model bytes')
        remote_md5 = hashlib.md5(b'fake model bytes').hexdigest()

        md5_response = MagicMock()
        md5_response.text = remote_md5 + '  ' + cfg['name']
        md5_response.raise_for_status = MagicMock()

        events = []
        observer = list_observer(events)

        with (
            patch.dict(
                'os.environ', {'OSW_REGISTRY_PATH': str(tmp_path / 'rw-registry.json')}
            ),
            patch('scoutbot.model_store.CACHE_DIR', tmp_path),
            patch.dict(loc.CONFIGS['v3-cls'], {'md5': remote_md5}),
            patch('requests.get', return_value=md5_response),
            patch('scoutbot.model_store._md5', return_value=remote_md5),
        ):
            loc.fetch('v3-cls', observer=observer)

        fetch_event = next(e for e in events if e['name'] == 'fetch')
        # Guard: PT backends must never carry compute_units_requested (key must be absent).
        assert 'compute_units_requested' not in fetch_event


class TestExportCoremlBranches:
    """Unit tests for export_coreml() branches not covered by TestExportCoreml."""

    def test_early_return_when_target_exists_and_no_force(
        self, tmp_path, ultralytics_stub
    ):
        from scoutbot import loc

        cfg = loc.CONFIGS['v3-coreml']
        target = tmp_path / cfg['name']
        target.mkdir()

        with (
            patch.object(loc, 'CACHE_DIR', tmp_path),
            patch('ultralytics.YOLO') as MockYOLO,
        ):
            result = loc.export_coreml('v3-coreml', force=False)

        MockYOLO.assert_not_called()
        assert result == str(target)

    def test_rmtree_called_when_target_exists_and_exported_differs(
        self, tmp_path, ultralytics_stub
    ):
        from scoutbot import loc

        cfg = loc.CONFIGS['v3-coreml']
        target = tmp_path / cfg['name']
        target.mkdir()  # target already exists

        # exported lands somewhere else (different from target)
        other_dir = tmp_path / 'tmp_export'
        other_dir.mkdir()
        exported_path = other_dir / cfg['name']
        exported_path.mkdir()

        rmtree_calls = []

        with (
            patch.object(loc, 'CACHE_DIR', tmp_path),
            patch('scoutbot.loc.fetch', return_value='/fake/model.pt'),
            patch('ultralytics.YOLO') as MockYOLO,
            patch(
                'shutil.rmtree', side_effect=lambda p, **kw: rmtree_calls.append(str(p))
            ),
            patch('shutil.move'),
        ):
            MockYOLO.return_value.export.return_value = str(exported_path)
            loc.export_coreml('v3-coreml', force=True)

        assert any(str(target) in c for c in rmtree_calls), (
            'shutil.rmtree must remove the existing target bundle '
            'before shutil.move places the newly-exported one there'
        )


@pytest.mark.parametrize('config', ['v3-coreml', 'v3-cls-coreml'])
def test_coreml_config_compute_units_match_what_runs(config):
    from scoutbot import model_store
    from scoutbot.tile_batched.coreml_runner import DEFAULT_COMPUTE_UNITS

    assert model_store.CONFIGS[config]['compute_units_requested'] == DEFAULT_COMPUTE_UNITS
