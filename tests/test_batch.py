# -*- coding: utf-8 -*-
"""Tests for scoutbot.batch() and scoutbot.batch_resumable() functions."""

import json
import json as _json
import shutil
from unittest.mock import MagicMock, patch

import pytest


def _empty_sahi_result():
    class _Result:
        object_prediction_list = []

    return _Result()


@pytest.mark.slow
class TestBatch:
    """Tests for batch processing."""

    def test_batch_returns_lists(self, sample_image):
        """Test that batch returns two lists."""
        import scoutbot

        wic_list, detects_list = scoutbot.batch(
            [sample_image],
            config='v3',
            show_progress=False,
        )

        assert isinstance(wic_list, list)
        assert isinstance(detects_list, list)
        assert len(wic_list) == 1
        assert len(detects_list) == 1

    def test_batch_multiple_images(self, sample_image, tmp_path):
        """Test batch with multiple images."""
        import scoutbot

        # Create a copy of the sample image
        img2 = tmp_path / 'img2.jpg'
        shutil.copy(sample_image, img2)

        wic_list, detects_list = scoutbot.batch(
            [sample_image, str(img2)],
            config='v3',
            show_progress=False,
        )

        assert len(wic_list) == 2
        assert len(detects_list) == 2

    def test_batch_progress_disabled(self, sample_image):
        """Test that progress bar can be disabled."""
        import scoutbot

        # Should not raise an error
        wic_list, detects_list = scoutbot.batch(
            [sample_image],
            config='v3',
            show_progress=False,
        )

        assert len(wic_list) == 1

    def test_batch_forwards_observer_and_emits_event(self, sample_image):
        import scoutbot
        from scoutbot._observability import list_observer

        observer_events = []
        observer = list_observer(observer_events)
        mock_model = MagicMock()

        with (
            patch(
                'scoutbot.model_store.fetch', return_value='/fake/model.pt'
            ) as mock_fetch,
            patch(
                'scoutbot.tile_batched.Yolov8DetectionModel',
                return_value=mock_model,
            ),
            patch('scoutbot.pipeline', return_value=(0.5, [])) as mock_pipeline,
        ):
            scoutbot.batch(
                [sample_image], config='v3', show_progress=False, observer=observer
            )

        mock_fetch.assert_called_once_with(config='v3', observer=observer)
        mock_pipeline.assert_called_once()
        assert mock_pipeline.call_args.kwargs['observer'] == observer

        batch_events = [event for event in observer_events if event['name'] == 'batch']
        assert batch_events, 'batch() must emit an observability event'
        event = batch_events[0]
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


@pytest.mark.slow
class TestBatchResumable:
    """Tests for resumable batch processing."""

    def test_batch_resumable_creates_jsonl(self, sample_image, temp_output):
        """Test that batch_resumable creates a JSONL file."""
        import scoutbot

        scoutbot.batch_resumable(
            [sample_image],
            temp_output,
            config='v3',
            show_progress=False,
        )

        assert temp_output.exists()

        # Read and verify content
        with open(temp_output, 'r') as f:
            lines = f.readlines()

        assert len(lines) == 1

        record = json.loads(lines[0])
        assert 'filepath' in record
        assert 'wic' in record
        assert 'detections' in record
        assert 'timestamp' in record
        assert 'config' in record

    def test_batch_resumable_returns_summary(self, sample_image, temp_output):
        """Test that batch_resumable returns a summary dict."""
        import scoutbot

        summary = scoutbot.batch_resumable(
            [sample_image],
            temp_output,
            config='v3',
            show_progress=False,
        )

        assert isinstance(summary, dict)
        assert 'processed' in summary
        assert 'skipped' in summary
        assert 'errors' in summary
        assert 'total' in summary

        assert summary['processed'] == 1
        assert summary['skipped'] == 0
        assert summary['errors'] == 0
        assert summary['total'] == 1

    def test_batch_resumable_skips_processed(self, sample_image, temp_output):
        """Test that resume skips already-processed files."""
        import scoutbot

        # Process once
        scoutbot.batch_resumable(
            [sample_image],
            temp_output,
            config='v3',
            show_progress=False,
        )

        # Count lines
        with open(temp_output, 'r') as f:
            lines_before = len(f.readlines())

        # Process again (should skip)
        summary = scoutbot.batch_resumable(
            [sample_image],
            temp_output,
            config='v3',
            show_progress=False,
        )

        # Count lines again
        with open(temp_output, 'r') as f:
            lines_after = len(f.readlines())

        # Should not have added new lines
        assert lines_after == lines_before
        assert summary['processed'] == 0
        assert summary['skipped'] == 1

    def test_batch_resumable_continues_partial(self, sample_image, temp_output, tmp_path):
        """Test that processing can resume after partial completion."""
        import scoutbot

        # Create a second test image
        img2 = tmp_path / 'img2.jpg'
        shutil.copy(sample_image, img2)

        # Process first image only
        scoutbot.batch_resumable(
            [sample_image],
            temp_output,
            config='v3',
            show_progress=False,
        )

        # Now add second image to batch (simulating resume)
        summary = scoutbot.batch_resumable(
            [sample_image, str(img2)],
            temp_output,
            config='v3',
            show_progress=False,
        )

        # Should have processed only the new image
        assert summary['processed'] == 1
        assert summary['skipped'] == 1

        # Should have 2 results total
        with open(temp_output, 'r') as f:
            lines = f.readlines()

        assert len(lines) == 2

    def test_batch_resumable_all_processed_returns_early(self, sample_image, temp_output):
        """Test that all-processed state returns immediately."""
        import scoutbot

        # Process once
        scoutbot.batch_resumable(
            [sample_image],
            temp_output,
            config='v3',
            show_progress=False,
        )

        # Process again
        summary = scoutbot.batch_resumable(
            [sample_image],
            temp_output,
            config='v3',
            show_progress=False,
        )

        assert summary['processed'] == 0
        assert summary['skipped'] == 1
        assert summary['total'] == 1

    def test_batch_resumable_forwards_observer_and_emits_event(
        self, sample_image, temp_output
    ):
        import scoutbot
        from scoutbot._observability import list_observer

        observer_events = []
        observer = list_observer(observer_events)

        with (
            patch(
                'scoutbot.model_store.fetch', return_value='/fake/model.pt'
            ) as mock_fetch,
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', return_value=(0.5, [])) as mock_pipeline,
        ):
            scoutbot.batch_resumable(
                [sample_image],
                temp_output,
                config='v3',
                show_progress=False,
                observer=observer,
            )

        mock_fetch.assert_called_once_with(config='v3', observer=observer)
        assert mock_pipeline.call_args.kwargs['observer'] == observer

        events = [
            event for event in observer_events if event['name'] == 'batch_resumable'
        ]
        assert events, 'batch_resumable() must emit an observability event'
        event = events[0]
        # batch_resumable emits a build_batch_summary event whose timing key is
        # wall_ns (not the started_ns/ended_ns/duration_ns span shape used by the
        # per-operation batch/pipeline events).
        for key in (
            'name',
            'wall_ns',
            'config',
            'backend',
            'device',
        ):
            assert key in event


class TestBatchResumableProgressBar:
    """Unit tests for batch_resumable progress bar behaviour (no model/network needed)."""

    def _fake_tqdm(self, captured):
        """Return a tqdm stand-in that records the disable kwarg."""

        def factory(iterable, **kwargs):
            captured.update(kwargs)

            class FakePbar:
                def __iter__(self):
                    return iter(iterable)

                def set_postfix(self, **kw):
                    pass

            return FakePbar()

        return factory

    def test_progress_shown_when_show_progress_true(self, tmp_path):
        """show_progress=True must not be suppressed by the QUIET module constant."""
        import scoutbot

        assert scoutbot.QUIET is True, (
            'QUIET must be True (VERBOSE env var unset) for this test to prove the regression'
        )

        captured = {}

        with (
            patch('tqdm.tqdm', self._fake_tqdm(captured)),
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', return_value=(0.5, [])),
        ):
            scoutbot.batch_resumable(
                filepaths=['fake.jpg'],
                output_path=str(tmp_path / 'out.jsonl'),
                show_progress=True,
            )

        assert captured.get('disable') is False, (
            'progress bar must be enabled when show_progress=True; '
            'check that QUIET is not short-circuiting the disable flag in batch_resumable'
        )

    def test_progress_hidden_when_show_progress_false(self, tmp_path):
        """show_progress=False must suppress the progress bar regardless of QUIET."""
        import scoutbot

        captured = {}

        with (
            patch('tqdm.tqdm', self._fake_tqdm(captured)),
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', return_value=(0.5, [])),
        ):
            scoutbot.batch_resumable(
                filepaths=['fake.jpg'],
                output_path=str(tmp_path / 'out.jsonl'),
                show_progress=False,
            )

        assert captured.get('disable') is True


class TestBatchResumableErrorResume:
    """Unit tests for resume-on-error behaviour (no model/network needed)."""

    def test_errored_files_retried_on_resume(self, tmp_path):
        """A file that errored previously must be retried, not silently skipped."""
        import scoutbot

        output = tmp_path / 'out.jsonl'

        # Seed JSONL: one success record, one error record
        with open(output, 'w') as f:
            f.write(
                json.dumps(
                    {
                        'filepath': 'good.jpg',
                        'wic': 0.5,
                        'detections': [],
                        'config': 'v3',
                    }
                )
                + '\n'
            )
            f.write(
                json.dumps(
                    {
                        'filepath': 'bad.jpg',
                        'error': 'some transient error',
                        'config': 'v3',
                    }
                )
                + '\n'
            )

        processed = []

        def mock_pipeline(filepath, *args, **kwargs):
            processed.append(filepath)
            return 0.0, []

        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', side_effect=mock_pipeline),
        ):
            summary = scoutbot.batch_resumable(
                filepaths=['good.jpg', 'bad.jpg'],
                output_path=str(output),
                show_progress=False,
            )

        assert 'good.jpg' not in processed, 'successfully completed file must be skipped'
        assert 'bad.jpg' in processed, 'previously errored file must be retried'
        assert summary['skipped'] == 1
        assert summary['processed'] == 1

    def test_successful_files_still_skipped_on_resume(self, tmp_path):
        """Files completed successfully must continue to be skipped on resume."""
        import scoutbot

        output = tmp_path / 'out.jsonl'

        with open(output, 'w') as f:
            f.write(
                json.dumps(
                    {
                        'filepath': 'done.jpg',
                        'wic': 0.9,
                        'detections': [],
                        'config': 'v3',
                    }
                )
                + '\n'
            )

        processed = []

        def mock_pipeline(filepath, *args, **kwargs):
            processed.append(filepath)
            return 0.0, []

        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', side_effect=mock_pipeline),
        ):
            summary = scoutbot.batch_resumable(
                filepaths=['done.jpg'],
                output_path=str(output),
                show_progress=False,
            )

        assert 'done.jpg' not in processed
        assert summary['skipped'] == 1
        assert summary['processed'] == 0


class TestApiEnvVarConfig:
    """LOC_CONFIG/CONFIG env vars must be respected by public API functions."""

    def test_fetch_uses_loc_default_config_when_no_config_given(self):
        """scoutbot.fetch() with no args must delegate to loc.DEFAULT_CONFIG."""
        import scoutbot
        from scoutbot import loc

        with (
            patch.object(loc, 'DEFAULT_CONFIG', 'v3-cls'),
            patch('scoutbot.loc.fetch', return_value='/fake/model.pt') as mock_fetch,
        ):
            scoutbot.fetch()

        mock_fetch.assert_called_with(config='v3-cls')

    def test_get_classes_uses_loc_default_config_when_no_config_given(self):
        """scoutbot.get_classes() with no args must delegate to loc.DEFAULT_CONFIG."""
        from unittest.mock import MagicMock

        import scoutbot
        from scoutbot import loc

        mock_model = MagicMock()
        mock_model.category_names = ['animal']

        with (
            patch.object(loc, 'DEFAULT_CONFIG', 'v3-cls'),
            patch('scoutbot.loc.fetch', return_value='/fake/model.pt'),
            patch('scoutbot.tile_batched.Yolov8DetectionModel', return_value=mock_model),
        ):
            result = scoutbot.get_classes()

        assert result == ['animal']


class TestBatchUnit:
    """Unit tests for scoutbot.batch() — no model or network."""

    def test_batch_returns_wic_and_detects_lists(self, tmp_path):
        import scoutbot

        fake_imgs = [str(tmp_path / f'{i}.jpg') for i in range(3)]
        for p in fake_imgs:
            open(p, 'wb').close()

        fake_wic = 0.75
        fake_detects = [{'l': 'animal', 'c': 0.75, 'x': 0, 'y': 0, 'w': 10, 'h': 10}]

        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', return_value=(fake_wic, fake_detects)),
        ):
            wic_list, detects_list = scoutbot.batch(
                fake_imgs, config='v3', show_progress=False
            )

        assert len(wic_list) == 3
        assert len(detects_list) == 3
        assert all(w == fake_wic for w in wic_list)

    def test_batch_none_config_uses_default(self, tmp_path):
        import scoutbot

        fake_img = str(tmp_path / 'img.jpg')
        open(fake_img, 'wb').close()

        with (
            patch(
                'scoutbot.model_store.fetch', return_value='/fake/model.pt'
            ) as mock_fetch,
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', return_value=(0.0, [])),
            patch('scoutbot.loc.DEFAULT_CONFIG', 'v3'),
        ):
            scoutbot.batch([fake_img], config=None, show_progress=False)

        mock_fetch.assert_called_once()
        assert mock_fetch.call_args.kwargs.get('config') == 'v3'

    def test_batch_emits_observer_events(self, tmp_path):
        import scoutbot

        fake_imgs = [str(tmp_path / f'{i}.jpg') for i in range(2)]
        for p in fake_imgs:
            open(p, 'wb').close()

        events = []

        class Collector:
            def emit(self, event):
                events.append(event)

        def _fake_pipeline(filepath, *args, observer=None, **kwargs):
            if observer is not None:
                observer.emit(
                    {
                        'name': 'pipeline',
                        'started_ns': 1,
                        'ended_ns': 2,
                        'duration_ns': 1,
                        'config': kwargs.get('config', 'v3'),
                        'backend': 'pt',
                        'device': kwargs.get('backend_device', 'cpu'),
                    }
                )
            return 0.5, []

        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', side_effect=_fake_pipeline),
        ):
            scoutbot.batch(
                fake_imgs, config='v3', show_progress=False, observer=Collector()
            )

        names = [event['name'] for event in events]
        assert 'batch' in names
        assert names.count('pipeline') == 2
        assert all('started_ns' in event for event in events)


class TestBatchResumableUnit:
    """Unit tests for scoutbot.batch_resumable() — no model or network."""

    def test_all_already_processed_returns_early(self, tmp_path):
        import scoutbot

        output = tmp_path / 'output.jsonl'
        filepaths = [str(tmp_path / 'a.jpg'), str(tmp_path / 'b.jpg')]

        # Write records for both filepaths as already done
        with open(output, 'w') as f:
            for fp in filepaths:
                f.write(json.dumps({'filepath': fp, 'wic': 0.5, 'detections': []}) + '\n')

        with patch('scoutbot.model_store.fetch') as mock_fetch:
            summary = scoutbot.batch_resumable(
                filepaths=filepaths,
                output_path=str(output),
                config='v3',
                show_progress=False,
            )

        mock_fetch.assert_not_called()
        assert summary['processed'] == 0
        assert summary['skipped'] == 2
        assert summary['total'] == 2

    def test_jsonl_parser_skips_blank_lines_and_bad_json(self, tmp_path):
        """Lines 316 (blank) and 321-322 (JSONDecodeError) of batch_resumable."""
        import scoutbot

        output = tmp_path / 'output.jsonl'
        fake_img = str(tmp_path / 'img.jpg')
        open(fake_img, 'wb').close()

        with open(output, 'w') as f:
            f.write('\n')  # blank line → hits line 316
            f.write('not valid json\n')  # bad JSON → hits lines 321-322
            f.write(json.dumps({'bad': 'record'}) + '\n')  # valid JSON, no filepath key

        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', return_value=(0.0, [])),
        ):
            summary = scoutbot.batch_resumable(
                filepaths=[fake_img],
                output_path=str(output),
                config='v3',
                show_progress=False,
            )

        # img.jpg was not in processed set (no valid completed record for it)
        assert summary['processed'] == 1
        assert summary['errors'] == 0

    def test_batch_resumable_runs_and_writes_jsonl(self, tmp_path):
        import scoutbot

        output = tmp_path / 'output.jsonl'
        fake_imgs = [str(tmp_path / f'{i}.jpg') for i in range(2)]
        for p in fake_imgs:
            open(p, 'wb').close()

        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch(
                'scoutbot.pipeline',
                return_value=(
                    0.85,
                    [{'l': 'animal', 'c': 0.85, 'x': 0, 'y': 0, 'w': 5, 'h': 5}],
                ),
            ),
        ):
            summary = scoutbot.batch_resumable(
                filepaths=fake_imgs,
                output_path=str(output),
                config='v3',
                show_progress=False,
            )

        assert summary['processed'] == 2
        assert summary['errors'] == 0
        assert summary['skipped'] == 0
        assert summary['total'] == 2
        assert output.exists()
        lines = [
            json.loads(line) for line in output.read_text().splitlines() if line.strip()
        ]
        assert len(lines) == 2
        for rec in lines:
            assert 'filepath' in rec
            assert 'wic' in rec
            assert 'detections' in rec
            assert 'config' in rec

    def test_batch_resumable_resumes_from_partial_output(self, tmp_path):
        import scoutbot

        output = tmp_path / 'output.jsonl'
        img_a = str(tmp_path / 'a.jpg')
        img_b = str(tmp_path / 'b.jpg')
        open(img_a, 'wb').close()
        open(img_b, 'wb').close()

        # Pre-populate with img_a already done
        with open(output, 'w') as f:
            f.write(json.dumps({'filepath': img_a, 'wic': 0.5, 'detections': []}) + '\n')

        pipeline_calls = []

        def _fake_pipeline(fp, *args, **kwargs):
            pipeline_calls.append(fp)
            return (0.9, [])

        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', side_effect=_fake_pipeline),
        ):
            summary = scoutbot.batch_resumable(
                filepaths=[img_a, img_b],
                output_path=str(output),
                config='v3',
                show_progress=False,
            )

        # Only img_b should have been processed
        assert pipeline_calls == [img_b]
        assert summary['processed'] == 1
        assert summary['skipped'] == 1

    def test_batch_resumable_writes_error_record_on_pipeline_failure(self, tmp_path):
        """Covers lines 392-402: except Exception path writes an error record."""
        import scoutbot

        output = tmp_path / 'output.jsonl'
        fake_img = str(tmp_path / 'img.jpg')
        open(fake_img, 'wb').close()

        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', side_effect=RuntimeError('inference exploded')),
        ):
            summary = scoutbot.batch_resumable(
                filepaths=[fake_img],
                output_path=str(output),
                config='v3',
                show_progress=False,
            )

        assert summary['errors'] == 1
        assert summary['processed'] == 0
        assert output.exists()
        lines = [
            json.loads(line) for line in output.read_text().splitlines() if line.strip()
        ]
        assert len(lines) == 1
        assert lines[0]['filepath'] == fake_img
        assert 'error' in lines[0]
        assert 'inference exploded' in lines[0]['error']

    def test_batch_resumable_emits_observer_events(self, tmp_path):
        import scoutbot

        output = tmp_path / 'output.jsonl'
        fake_img = str(tmp_path / 'img.jpg')
        open(fake_img, 'wb').close()

        events = []

        class Collector:
            def emit(self, event):
                events.append(event)

        def _fake_pipeline(filepath, *args, observer=None, **kwargs):
            if observer is not None:
                observer.emit(
                    {
                        'name': 'pipeline',
                        'started_ns': 1,
                        'ended_ns': 2,
                        'duration_ns': 1,
                        'config': kwargs.get('config', 'v3'),
                        'backend': 'pt',
                        'device': kwargs.get('backend_device', 'cpu'),
                    }
                )
            return 0.5, []

        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', side_effect=_fake_pipeline),
        ):
            scoutbot.batch_resumable(
                filepaths=[fake_img],
                output_path=str(output),
                config='v3',
                show_progress=False,
                observer=Collector(),
            )

        names = [event['name'] for event in events]
        assert 'batch_resumable' in names
        assert names.count('pipeline') == 1
        pipeline_events = [event for event in events if event['name'] == 'pipeline']
        assert all('started_ns' in event for event in pipeline_events)
        # the batch_resumable summary event uses the shared build_batch_summary
        # schema (wall_ns), not the started_ns/ended_ns/duration_ns span shape.
        summary_event = next(
            event for event in events if event['name'] == 'batch_resumable'
        )
        assert 'wall_ns' in summary_event


class TestBatchResumableMultiprocess:
    @pytest.fixture(autouse=True)
    def _force_forkserver_available(self, monkeypatch):
        # These tests exercise the Linux/CUDA-first multiprocess *routing*, which is
        # gated on the forkserver start method. Simulate a forkserver-capable platform
        # so they stay meaningful on spawn-only CI (Windows), where batch_resumable
        # otherwise clamps processes>1 to the sequential path (covered separately by
        # test_effective_processes_*). processes<=1 tests here are unaffected.
        import multiprocessing

        monkeypatch.setattr(
            multiprocessing,
            'get_all_start_methods',
            lambda: ['fork', 'spawn', 'forkserver'],
        )

    def test_processes_gt_1_uses_run_batch(self, tmp_path):
        import scoutbot

        out = tmp_path / 'out.jsonl'

        def fake_submit(remaining):
            for fp in remaining:
                yield (
                    fp,
                    {'filepath': fp, 'wic': 0.5, 'detections': [], 'config': 'v3'},
                    [],
                )

        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot._batch_mp.make_mp_submit', return_value=fake_submit) as mk,
        ):
            summary = scoutbot.batch_resumable(
                ['a.jpg', 'b.jpg'],
                output_path=str(out),
                config='v3',
                processes=4,
                show_progress=False,
            )
        assert mk.called
        assert summary['processed'] == 2 and summary['total'] == 2
        lines = [_json.loads(x) for x in out.read_text().splitlines()]
        assert {r['filepath'] for r in lines} == {'a.jpg', 'b.jpg'}

    def test_processes_1_still_sequential(self, tmp_path):
        import scoutbot

        out = tmp_path / 'out.jsonl'
        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', return_value=(0.5, [])),
            patch('scoutbot._batch_mp.make_mp_submit') as mk,
        ):
            scoutbot.batch_resumable(
                ['a.jpg'],
                output_path=str(out),
                config='v3',
                processes=1,
                show_progress=False,
            )
        assert not mk.called  # sequential path must not build a pool

    def test_summary_json_written(self, tmp_path):
        import scoutbot

        out = tmp_path / 'out.jsonl'
        sj = tmp_path / 'summary.json'

        def fake_submit(remaining):
            for fp in remaining:
                yield (
                    fp,
                    {'filepath': fp, 'wic': 0.5, 'detections': [], 'config': 'v3'},
                    [],
                )

        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot._batch_mp.make_mp_submit', return_value=fake_submit),
        ):
            scoutbot.batch_resumable(
                ['a.jpg'],
                output_path=str(out),
                config='v3',
                processes=2,
                summary_json=str(sj),
                show_progress=False,
            )
        assert sj.exists()
        data = _json.loads(sj.read_text())
        assert data['mode'] == 'multiprocess' and data['processes'] == 2
        assert data['start_method'] == 'forkserver'

    def test_summary_records_spawn_for_mps(self, tmp_path):
        import scoutbot

        out = tmp_path / 'out.jsonl'
        sj = tmp_path / 'summary.json'

        def fake_submit(remaining):
            for fp in remaining:
                yield fp, {'filepath': fp, 'wic': 0.5, 'detections': []}, []

        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot._batch_mp.make_mp_submit', return_value=fake_submit),
        ):
            scoutbot.batch_resumable(
                ['a.jpg'],
                output_path=str(out),
                config='v3',
                backend_device='mps',
                processes=2,
                summary_json=str(sj),
                show_progress=False,
            )
        assert _json.loads(sj.read_text())['start_method'] == 'spawn'

    def test_summary_json_written_sequential(self, tmp_path):
        import scoutbot

        out = tmp_path / 'out.jsonl'
        sj = tmp_path / 'summary.json'
        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', return_value=(0.5, [])),
        ):
            scoutbot.batch_resumable(
                ['a.jpg'],
                output_path=str(out),
                config='v3',
                processes=1,
                summary_json=str(sj),
                show_progress=False,
            )
        data = _json.loads(sj.read_text())
        assert data['mode'] == 'sequential' and data['processes'] == 1

    def test_processes_less_than_1_rejected(self, tmp_path):
        import pytest

        import scoutbot

        out = tmp_path / 'out.jsonl'
        with pytest.raises(ValueError):
            scoutbot.batch_resumable(
                ['a.jpg'],
                output_path=str(out),
                config='v3',
                processes=0,
                show_progress=False,
            )

    def test_model_name_provenance_preserved_on_mp_path(self, tmp_path):
        import scoutbot

        out = tmp_path / 'out.jsonl'
        provenance = {'model_name': 'scoutbot-v3', 'md5': 'abc'}
        effective = {
            'confidence_threshold': 0.45,
            'slice_height': 512,
            'slice_width': 512,
            'overlap_height_ratio': 0.25,
            'overlap_width_ratio': 0.25,
            'perform_standard_pred': False,
            'postprocess_class_agnostic': True,
        }

        def fake_submit(remaining):
            for fp in remaining:
                yield (
                    fp,
                    {'filepath': fp, 'wic': 0.5, 'detections': [], 'config': 'v3'},
                    [],
                )

        with (
            patch(
                'scoutbot._resolve_model',
                return_value=('/fake/model.pt', effective, provenance),
            ) as rm,
            patch('scoutbot._batch_mp.make_mp_submit', return_value=fake_submit),
        ):
            scoutbot.batch_resumable(
                ['a.jpg'],
                output_path=str(out),
                model_name='scoutbot-v3',
                processes=2,
                show_progress=False,
            )
        assert rm.called  # registry resolution used on the mp path
        rec = _json.loads(out.read_text().splitlines()[0])
        assert rec['model'] == provenance  # provenance attached to written record


def test_batch_resumable_falls_back_to_sequential_without_forkserver(
    tmp_path, monkeypatch, caplog
):
    """On spawn-only platforms (e.g. Windows) processes>1 runs sequentially with a
    warning, never building a pool. Module-level so the class fixture that forces
    forkserver-available does not apply here."""
    import multiprocessing

    import scoutbot

    monkeypatch.setattr(multiprocessing, 'get_all_start_methods', lambda: ['spawn'])
    out = tmp_path / 'out.jsonl'
    with (
        patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
        patch('scoutbot.tile_batched.Yolov8DetectionModel'),
        patch('scoutbot.pipeline', return_value=(0.5, [])),
        patch('scoutbot._batch_mp.make_mp_submit') as mk,
    ):
        with caplog.at_level('WARNING'):
            scoutbot.batch_resumable(
                ['a.jpg'],
                output_path=str(out),
                config='v3',
                processes=4,
                show_progress=False,
            )
    assert not mk.called  # no pool built on a spawn-only platform
    assert 'forkserver' in caplog.text  # user is warned about the fallback


def _fake_mp_submit(log, *, reverse=True, error_on=None):
    """A make_mp_submit stand-in: completes out of order and records submission/closure."""

    def submit(remaining):
        log['submitted'] = list(remaining)
        log['closed'] = False
        order = list(reversed(remaining)) if reverse else list(remaining)
        try:
            for fp in order:
                if fp == error_on:
                    record = {'filepath': fp, 'error': 'boom', 'config': 'v3'}
                else:
                    record = {
                        'filepath': fp,
                        'wic': float(len(fp)),
                        'detections': [{'l': fp}],
                        'config': 'v3',
                    }
                yield fp, record, [{'name': 'pipeline', 'filepath': fp}]
        except GeneratorExit:
            log['closed'] = True
            raise

    return submit


class TestBatchMultiprocess:
    @pytest.fixture(autouse=True)
    def _force_forkserver_available(self, monkeypatch):
        # Simulate a forkserver-capable platform so the routing stays testable on
        # spawn-only CI; the fallback is covered by a test below that undoes this.
        import multiprocessing

        monkeypatch.setattr(
            multiprocessing,
            'get_all_start_methods',
            lambda: ['fork', 'spawn', 'forkserver'],
        )

    def _run(self, filepaths, log, **kwargs):
        import scoutbot

        submit_kwargs = {k: kwargs.pop(k) for k in ('error_on',) if k in kwargs}
        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch(
                'scoutbot._batch_mp.make_mp_submit',
                return_value=_fake_mp_submit(log, **submit_kwargs),
            ) as mk,
        ):
            result = scoutbot.batch(
                filepaths, config='v3', show_progress=False, processes=3, **kwargs
            )
        return result, mk

    def test_out_of_order_completion_returned_in_input_order(self):
        log: dict = {}
        (wic_list, detects_list), mk = self._run(['a.jpg', 'bb.jpg', 'ccc.jpg'], log)

        assert mk.call_args.kwargs['processes'] == 3
        assert wic_list == [5.0, 6.0, 7.0]
        assert [d[0]['l'] for d in detects_list] == ['a.jpg', 'bb.jpg', 'ccc.jpg']

    def test_duplicates_get_a_result_each_but_are_submitted_once(self):
        log: dict = {}
        (wic_list, detects_list), _ = self._run(['a.jpg', 'bb.jpg', 'a.jpg'], log)

        assert log['submitted'] == ['a.jpg', 'bb.jpg']
        assert wic_list == [5.0, 6.0, 5.0]
        assert len(detects_list) == 3

    def test_error_record_raises_and_closes_the_stream(self):
        log: dict = {}
        with pytest.raises(RuntimeError, match='Failed to process bb.jpg: boom'):
            self._run(['a.jpg', 'bb.jpg', 'ccc.jpg'], log, error_on='bb.jpg')

        assert log['closed'], 'submit generator must be closed so the pool shuts down'

    def test_emits_batch_event_and_forwards_worker_events(self):
        from scoutbot._observability import list_observer

        events: list = []
        log: dict = {}
        self._run(['a.jpg', 'bb.jpg'], log, observer=list_observer(events))

        names = [e['name'] for e in events]
        assert names.count('pipeline') == 2
        batch_event = next(e for e in events if e['name'] == 'batch')
        assert batch_event['status'] == 'ok'
        assert batch_event['processed'] == 2

    def test_processes_zero_rejected(self):
        import scoutbot

        with pytest.raises(ValueError, match='processes'):
            scoutbot.batch(['a.jpg'], config='v3', show_progress=False, processes=0)


def test_batch_falls_back_to_sequential_without_forkserver(monkeypatch, caplog):
    import multiprocessing

    import scoutbot

    monkeypatch.setattr(multiprocessing, 'get_all_start_methods', lambda: ['spawn'])
    with (
        patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
        patch('scoutbot.tile_batched.Yolov8DetectionModel'),
        patch('scoutbot.pipeline', return_value=(0.5, [])) as pl,
        patch('scoutbot._batch_mp.make_mp_submit') as mk,
    ):
        with caplog.at_level('WARNING'):
            wic_list, _ = scoutbot.batch(
                ['a.jpg'], config='v3', show_progress=False, processes=4
            )
    assert not mk.called
    assert pl.called and wic_list == [0.5]
    assert 'forkserver' in caplog.text


@pytest.mark.slow
class TestExampleSlow:
    """Integration test for scoutbot.example() — downloads from network."""

    def test_example_runs_without_error(self):
        import scoutbot

        fake_response = MagicMock()
        fake_response.iter_content.return_value = [b'fake-image-bytes']
        fake_response.raise_for_status = MagicMock()
        fake_response.__enter__ = MagicMock(return_value=fake_response)
        fake_response.__exit__ = MagicMock(return_value=False)

        with (
            patch('requests.get', return_value=fake_response),
            patch('scoutbot.pipeline', return_value=(0.5, [])),
        ):
            scoutbot.example()


def test_example_caches_image_under_osw_home(tmp_path, monkeypatch):
    """example() caches the demo image under the OSW home, not legacy ~/.cache/scoutbot."""
    import scoutbot

    monkeypatch.setenv('OSW_HOME', str(tmp_path / 'osw-home'))

    fake_response = MagicMock()
    fake_response.iter_content.return_value = [b'fake-image-bytes']
    fake_response.raise_for_status = MagicMock()
    fake_response.__enter__ = MagicMock(return_value=fake_response)
    fake_response.__exit__ = MagicMock(return_value=False)

    with (
        patch('requests.get', return_value=fake_response),
        patch('scoutbot.pipeline', return_value=(0.5, [])),
    ):
        scoutbot.example()

    assert (tmp_path / 'osw-home' / 'examples' / 'scout.example.jpg').exists()


def test_example_surfaces_wic_and_returns_result(tmp_path, monkeypatch, capsys):
    """example() prints the WIC score + detection count and returns (wic, detections)."""
    import scoutbot

    monkeypatch.setenv('OSW_HOME', str(tmp_path / 'osw-home'))

    fake_response = MagicMock()
    fake_response.iter_content.return_value = [b'fake-image-bytes']
    fake_response.raise_for_status = MagicMock()
    fake_response.__enter__ = MagicMock(return_value=fake_response)
    fake_response.__exit__ = MagicMock(return_value=False)

    det = {'l': 'animal', 'c': 0.9, 'x': 1, 'y': 2, 'w': 3, 'h': 4}
    with (
        patch('requests.get', return_value=fake_response),
        patch('scoutbot.pipeline', return_value=(0.83, [det])),
    ):
        result = scoutbot.example()

    assert result == (0.83, [det])
    out = capsys.readouterr().out
    assert '0.83' in out  # WIC score surfaced, not just detections
    assert '1 detection' in out  # detection count surfaced


def _fake_plan(processes, batch_size):
    from scoutbot._resources import Plan

    return Plan(
        processes=processes,
        batch_size=batch_size,
        backend='mps',
        reasons=[f'test plan: {processes} x {batch_size}'],
    )


def _fake_resources():
    from scoutbot._resources import Resources

    return Resources(
        memory_bytes=16 * 2**30, cores=8, gpu_free_bytes=None, sources={'memory': 'test'}
    )


class TestResourcePlanning:
    @pytest.fixture(autouse=True)
    def _forkserver_and_probe(self, monkeypatch):
        import multiprocessing

        monkeypatch.setattr(
            multiprocessing,
            'get_all_start_methods',
            lambda: ['fork', 'spawn', 'forkserver'],
        )
        monkeypatch.setattr('scoutbot._resources.probe', lambda device: _fake_resources())

    def test_batch_auto_reaches_the_planner_and_workers(self):
        import scoutbot

        log: dict = {}
        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot._resources.plan', return_value=_fake_plan(3, 16)) as pl,
            patch(
                'scoutbot._batch_mp.make_mp_submit', return_value=_fake_mp_submit(log)
            ) as mk,
        ):
            scoutbot.batch(
                ['a.jpg', 'bb.jpg'], config='v3', show_progress=False, processes='auto'
            )

        assert pl.call_args.kwargs['requested_processes'] == 'auto'
        assert mk.call_args.kwargs['processes'] == 3
        assert mk.call_args.kwargs['batch_size'] == 16

    def test_batch_sequential_model_gets_planned_batch_size(self):
        import scoutbot

        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot._resources.plan', return_value=_fake_plan(1, 32)),
            patch('scoutbot.tile_batched.Yolov8DetectionModel') as model_cls,
            patch('scoutbot.pipeline', return_value=(0.5, [])),
        ):
            scoutbot.batch(['a.jpg'], config='v3', show_progress=False)

        assert model_cls.call_args.kwargs['batch_size'] == 32

    def test_batch_event_records_resources(self):
        import scoutbot
        from scoutbot._observability import list_observer

        events: list = []
        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot._resources.plan', return_value=_fake_plan(1, 32)),
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', return_value=(0.5, [])),
        ):
            scoutbot.batch(
                ['a.jpg'],
                config='v3',
                show_progress=False,
                observer=list_observer(events),
            )

        resources = next(e for e in events if e['name'] == 'batch')['resources']
        assert resources['plan']['batch_size'] == 32
        assert resources['probed']['memory_bytes'] == 16 * 2**30
        assert 'swap_used_delta_bytes' in resources

    def test_detector_batch_size_env_is_an_explicit_request(self, monkeypatch):
        import scoutbot

        monkeypatch.setattr('scoutbot.tile_batched.main.DETECTOR_BATCH_SIZE', 8)
        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot._resources.plan', return_value=_fake_plan(1, 8)) as pl,
            patch('scoutbot.tile_batched.Yolov8DetectionModel'),
            patch('scoutbot.pipeline', return_value=(0.5, [])),
        ):
            scoutbot.batch(['a.jpg'], config='v3', show_progress=False)

        assert pl.call_args.kwargs['requested_batch_size'] == 8

    def test_batch_resumable_auto_and_summary_resources(self, tmp_path):
        import scoutbot

        out, sj = tmp_path / 'out.jsonl', tmp_path / 'summary.json'

        def fake_submit(remaining):
            for fp in remaining:
                yield fp, {'filepath': fp, 'wic': 0.5, 'detections': []}, []

        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot._resources.plan', return_value=_fake_plan(4, 64)),
            patch('scoutbot._batch_mp.make_mp_submit', return_value=fake_submit) as mk,
        ):
            scoutbot.batch_resumable(
                ['a.jpg', 'b.jpg'],
                output_path=str(out),
                config='v3',
                processes='auto',
                summary_json=str(sj),
                show_progress=False,
            )

        assert mk.call_args.kwargs['processes'] == 4
        assert mk.call_args.kwargs['batch_size'] == 64
        summary = _json.loads(sj.read_text())
        assert summary['processes'] == 4
        assert summary['resources']['plan']['reasons'] == ['test plan: 4 x 64']
        assert 'swap_used_delta_bytes' in summary['resources']

    def test_batch_resumable_sequential_summary_resources(self, tmp_path):
        import scoutbot

        out, sj = tmp_path / 'out.jsonl', tmp_path / 'summary.json'
        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
            patch('scoutbot._resources.plan', return_value=_fake_plan(1, 32)),
            patch('scoutbot.tile_batched.Yolov8DetectionModel') as model_cls,
            patch('scoutbot.pipeline', return_value=(0.5, [])),
        ):
            scoutbot.batch_resumable(
                ['a.jpg'],
                output_path=str(out),
                config='v3',
                summary_json=str(sj),
                show_progress=False,
            )

        assert model_cls.call_args.kwargs['batch_size'] == 32
        assert _json.loads(sj.read_text())['resources']['plan']['batch_size'] == 32

    @pytest.mark.parametrize('bad', [0, -1, 'many'])
    def test_bad_processes_rejected(self, bad):
        import scoutbot

        with pytest.raises(ValueError, match='processes'):
            scoutbot.batch(['a.jpg'], config='v3', show_progress=False, processes=bad)

    @pytest.mark.parametrize('done', [True, False], ids=['all_done', 'empty_input'])
    def test_batch_resumable_auto_with_no_work_writes_summary(self, tmp_path, done):
        # Nothing to run, so 'auto' is never planned; the summary must still be
        # numeric rather than crash on the literal string.
        import scoutbot

        out, sj = tmp_path / 'out.jsonl', tmp_path / 'summary.json'
        filepaths = ['a.jpg'] if done else []
        if done:
            out.write_text(_json.dumps({'filepath': 'a.jpg', 'wic': 0.5}) + '\n')

        result = scoutbot.batch_resumable(
            filepaths,
            output_path=str(out),
            config='v3',
            processes='auto',
            summary_json=str(sj),
            show_progress=False,
        )

        assert result['processed'] == 0
        assert result['skipped'] == len(filepaths)
        summary = _json.loads(sj.read_text())
        assert summary['processes'] == 1
        assert summary['mode'] == 'sequential'
        assert summary['inference_duty_per_worker'] == 0.0


def test_sequential_summary_counts_batch_size_reductions(tmp_path, monkeypatch):
    import os

    import scoutbot

    monkeypatch.setattr('scoutbot._resources.probe', lambda device: _fake_resources())
    out, sj = tmp_path / 'out.jsonl', tmp_path / 'summary.json'
    with (
        patch('scoutbot.model_store.fetch', return_value='/fake/model.pt'),
        patch('scoutbot._resources.plan', return_value=_fake_plan(1, 64)),
        patch('scoutbot.tile_batched.Yolov8DetectionModel') as model_cls,
        patch('scoutbot.pipeline', return_value=(0.5, [])),
    ):
        model_cls.return_value.batch_size_reductions = 2
        scoutbot.batch_resumable(
            ['a.jpg'],
            output_path=str(out),
            config='v3',
            summary_json=str(sj),
            show_progress=False,
        )
    summary = _json.loads(sj.read_text())
    assert summary['batch_size_reductions'] == {str(os.getpid()): 2}


class TestComputeUnits:
    @pytest.fixture(autouse=True)
    def _forkserver_and_probe(self, monkeypatch):
        import multiprocessing

        monkeypatch.setattr(
            multiprocessing,
            'get_all_start_methods',
            lambda: ['fork', 'spawn', 'forkserver'],
        )
        monkeypatch.setattr('scoutbot._resources.probe', lambda device: _fake_resources())

    def _batch(self, plan, model_path='/fake/model.mlpackage', **kwargs):
        import scoutbot

        log: dict = {}
        with (
            patch('scoutbot.model_store.fetch', return_value=model_path),
            patch('scoutbot._resources.plan', return_value=plan) as pl,
            patch(
                'scoutbot._batch_mp.make_mp_submit', return_value=_fake_mp_submit(log)
            ) as mk,
            patch('scoutbot.tile_batched.Yolov8DetectionModel') as model_cls,
            patch('scoutbot.pipeline', return_value=(0.5, [])),
        ):
            scoutbot.batch(
                ['a.jpg', 'bb.jpg'], config='v3-coreml', show_progress=False, **kwargs
            )
        return pl, mk, model_cls

    def test_mixed_expands_to_alternating_worker_overrides(self):
        pl, mk, _ = self._batch(_fake_plan(4, 32), compute_units='mixed', processes=4)

        assert mk.call_args.kwargs['worker_overrides'] == [
            {'compute_units': 'cpu_and_ne'},
            {'compute_units': 'cpu_and_gpu'},
        ]
        assert pl.call_args.kwargs['backend'] == 'coreml-mixed'

    def test_single_unit_applies_to_every_worker(self):
        _, mk, _ = self._batch(
            _fake_plan(2, 32), compute_units='cpu_and_gpu', processes=2
        )

        assert mk.call_args.kwargs['worker_overrides'] == [
            {'compute_units': 'cpu_and_gpu'}
        ]

    def test_sequential_model_gets_compute_units(self):
        _, mk, model_cls = self._batch(_fake_plan(1, 32), compute_units='cpu_and_gpu')

        assert not mk.called
        assert model_cls.call_args.kwargs['compute_units'] == 'cpu_and_gpu'

    def test_no_compute_units_passes_no_overrides(self):
        _, mk, _ = self._batch(_fake_plan(2, 32), processes=2)

        assert mk.call_args.kwargs['worker_overrides'] is None

    def test_compute_units_with_a_pt_model_raises(self):
        with pytest.raises(ValueError, match='Core ML'):
            self._batch(
                _fake_plan(1, 8), model_path='/fake/model.pt', compute_units='all'
            )

    def test_unknown_compute_units_raise(self):
        with pytest.raises(ValueError, match='compute_units'):
            self._batch(_fake_plan(1, 8), compute_units='npu')

    def test_mixed_with_one_process_raises(self):
        with pytest.raises(ValueError, match='mixed.*2'):
            self._batch(_fake_plan(1, 32), compute_units='mixed', processes=1)

    def test_mixed_auto_that_fits_only_one_worker_raises(self):
        with pytest.raises(ValueError, match='mixed.*1 worker'):
            self._batch(_fake_plan(1, 32), compute_units='mixed', processes='auto')

    def test_batch_resumable_forwards_mixed(self, tmp_path):
        import scoutbot

        def fake_submit(remaining):
            for fp in remaining:
                yield fp, {'filepath': fp, 'wic': 0.5, 'detections': []}, []

        sj = tmp_path / 's.json'
        with (
            patch('scoutbot.model_store.fetch', return_value='/fake/model.mlpackage'),
            patch('scoutbot._resources.plan', return_value=_fake_plan(2, 32)),
            patch('scoutbot._batch_mp.make_mp_submit', return_value=fake_submit) as mk,
        ):
            scoutbot.batch_resumable(
                ['a.jpg'],
                output_path=str(tmp_path / 'o.jsonl'),
                config='v3-coreml',
                processes=2,
                compute_units='mixed',
                summary_json=str(sj),
                show_progress=False,
            )
        assert len(mk.call_args.kwargs['worker_overrides']) == 2
        assert _json.loads(sj.read_text())['compute_units'] == 'mixed'


def test_pipeline_passes_compute_units_to_the_model(tmp_path):
    import scoutbot

    with (
        patch('scoutbot.loc.fetch', return_value='/fake/model.mlpackage'),
        patch('scoutbot.tile_batched.Yolov8DetectionModel') as model_cls,
        patch('scoutbot.tile_batched.sliced.sliced_predict') as sp,
    ):
        sp.return_value.object_prediction_list = []
        scoutbot.pipeline('a.jpg', config='v3-coreml', compute_units='cpu_and_gpu')

    assert model_cls.call_args.kwargs['compute_units'] == 'cpu_and_gpu'
