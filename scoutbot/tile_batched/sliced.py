"""Batched sliced prediction: SAHI's get_sliced_prediction, many tiles per call.

SAHI 0.11.36 hard-codes ``num_batch = 1``, so the detector only ever sees one
tile per call and ``DETECTOR_BATCH_SIZE`` has no effect. This mirrors
``get_sliced_prediction`` for the arguments scoutbot uses (GREEDYNMM / IOS /
0.5, ``merge_buffer_length=None``, no class exclusions) and reuses SAHI's own
geometry, conversion and merge code; only the tile loop changes. The
equivalence suite in tests/test_sliced.py pins it to SAHI's output, so a SAHI
bump must pass that suite.
"""

import numpy as np
from sahi.models.ultralytics import UltralyticsDetectionModel
from sahi.postprocess.combine import (
    GreedyNMMPostprocess,
    NMSPostprocess,
    PostprocessPredictions,
)
from sahi.predict import get_prediction
from sahi.prediction import PredictionResult
from sahi.slicing import get_slice_bboxes
from sahi.utils.cv import read_image_as_pil


def sliced_predict(
    image,
    detection_model,
    *,
    slice_height: int,
    slice_width: int,
    overlap_height_ratio: float,
    overlap_width_ratio: float,
    perform_standard_pred: bool,
    postprocess_class_agnostic: bool,
    batch_size: int,
) -> PredictionResult:
    if batch_size < 1:
        raise ValueError(f'batch_size must be >= 1, got {batch_size}')

    image_pil = read_image_as_pil(image)  # EXIF transpose, as slice_image does
    width, height = image_pil.size
    if not (width != 0 and height != 0):
        raise RuntimeError(f"invalid image size: {image_pil.size} for 'slice_image'.")
    slice_bboxes = get_slice_bboxes(
        image_height=height,
        image_width=width,
        slice_height=slice_height,
        slice_width=slice_width,
        overlap_height_ratio=overlap_height_ratio,
        overlap_width_ratio=overlap_width_ratio,
    )
    # SAHI shifts edge tiles inward (or clips every tile when the image is
    # smaller than a slice), so one image's tiles share a shape. Ultralytics
    # letterboxes a uniform batch exactly like a single tile but pads a mixed
    # one to a square, so a mixed batch would quietly change boxes.
    if len({(x2 - x1, y2 - y1) for x1, y1, x2, y2 in slice_bboxes}) > 1:
        raise RuntimeError('SAHI produced tiles of different shapes for one image')

    if isinstance(detection_model, UltralyticsDetectionModel) and detection_model.is_obb:
        postprocess_class: type[PostprocessPredictions] = (
            NMSPostprocess  # SAHI supports only NMS for OBB output
        )
    else:
        postprocess_class = GreedyNMMPostprocess
    postprocess = postprocess_class(
        match_threshold=0.5,
        match_metric='IOS',
        class_agnostic=postprocess_class_agnostic,
    )

    image_arr = np.asarray(image_pil)
    full_shape = [height, width]
    object_prediction_list = []
    for start in range(0, len(slice_bboxes), batch_size):
        chunk = slice_bboxes[start : start + batch_size]
        # Views into the decoded image: a chunk's tiles are copied only by the
        # model's own preprocessing, so extra memory scales with batch_size.
        tiles = [image_arr[y1:y2, x1:x2] for x1, y1, x2, y2 in chunk]
        if batch_size == 1:
            # SAHI's own call shape (one array, one shift), so detectors that
            # never batch, such as SAHI's UltralyticsDetectionModel, still work.
            x1, y1, _, _ = chunk[0]
            detection_model.perform_inference(tiles[0])
            detection_model.convert_original_predictions(
                shift_amount=[x1, y1], full_shape=full_shape
            )
        else:
            detection_model.perform_inference(tiles)
            detection_model.convert_original_predictions(
                shift_amount=[[x1, y1] for x1, y1, _, _ in chunk],
                full_shape=[full_shape] * len(chunk),
            )
        for tile_predictions in detection_model.object_prediction_list_per_image:
            for object_prediction in tile_predictions:
                if object_prediction:
                    object_prediction_list.append(
                        object_prediction.get_shifted_object_prediction()
                    )

    if len(slice_bboxes) > 1 and perform_standard_pred:
        standard = get_prediction(
            image=image_pil,
            detection_model=detection_model,
            shift_amount=[0, 0],
            full_shape=full_shape,
            postprocess=None,
        )
        object_prediction_list.extend(standard.object_prediction_list)

    if len(object_prediction_list) > 1:
        object_prediction_list = postprocess(object_prediction_list)

    # Pass the decoded image: SAHI's own get_sliced_prediction hands
    # PredictionResult the file path, which decodes the whole image a second time.
    return PredictionResult(
        image=image_pil,
        object_prediction_list=object_prediction_list,
        durations_in_seconds={},
    )
