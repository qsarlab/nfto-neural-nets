"""Padding, preprocessing and (when the weights are present) the model itself.

The tests that need the 122 MB weights file skip themselves when it is absent,
so the suite still runs on a clone made without Git LFS.
"""

from __future__ import annotations

import numpy as np
import pytest

from batseg import config, inference

WEIGHTS = inference.resolve_model_path()
needs_weights = pytest.mark.skipif(
    not WEIGHTS.exists() or WEIGHTS.stat().st_size < 1_000_000,
    reason="segmentation weights not available (run 'git lfs pull')",
)


# ----------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------
def test_preprocess_matches_imagenet_torch_mode():
    image = np.full((4, 4, 3), 200, np.uint8)
    result = inference.preprocess(image)

    expected = [
        (200 / 255 - m) / s for m, s in zip(config.IMAGENET_MEAN, config.IMAGENET_STD)
    ]
    np.testing.assert_allclose(result[0, 0], expected, rtol=1e-6)


def test_preprocess_is_a_per_channel_affine_map():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    result = inference.preprocess(image)

    for channel, (mean, std) in enumerate(zip(config.IMAGENET_MEAN, config.IMAGENET_STD)):
        np.testing.assert_allclose(
            result[..., channel],
            (image[..., channel] / 255.0 - mean) / std,
            # The implementation works in float32; the reference here is float64.
            rtol=1e-5,
        )


# ----------------------------------------------------------------------
# Padding
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "shape",
    [(512, 488), (300, 300), (513, 700), (1024, 1024), (37, 41), (600, 900)],
)
def test_padding_reaches_a_valid_input_size(shape):
    image = np.zeros((*shape, 3), np.uint8)
    padded, box = inference.pad_to_valid(image)

    height, width = padded.shape[:2]
    assert height % config.SIZE_DIVISOR == 0
    assert width % config.SIZE_DIVISOR == 0
    assert height >= config.MIN_INPUT_SIZE and width >= config.MIN_INPUT_SIZE
    assert height >= shape[0] and width >= shape[1]
    assert (box.height, box.width) == shape


def test_crop_undoes_padding_exactly():
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, (512, 488), dtype=np.uint8)
    padded, box = inference.pad_to_valid(image)

    np.testing.assert_array_equal(box.crop(padded), image)


def test_padding_is_centred_like_the_training_transform():
    image = np.zeros((512, 488), np.uint8)
    _, box = inference.pad_to_valid(image)
    # 512 - 488 = 24, split 12 / 12.
    assert (box.top, box.left) == (0, 12)


def test_already_valid_image_is_untouched():
    image = np.zeros((512, 512, 3), np.uint8)
    padded, box = inference.pad_to_valid(image)
    assert padded.shape == image.shape
    assert (box.top, box.left) == (0, 0)


# ----------------------------------------------------------------------
# Thresholding
# ----------------------------------------------------------------------
def test_binarise_produces_a_zero_or_255_uint8_mask():
    probability = np.array([[0.0, 0.49], [0.51, 1.0]], np.float32)
    mask = inference.binarise(probability, 0.5)

    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})
    np.testing.assert_array_equal(mask, [[0, 0], [255, 255]])


# ----------------------------------------------------------------------
# The padding must be cropped away before anything is measured
# ----------------------------------------------------------------------
class BrightnessModel:
    """Stand-in for the U-Net: predicts 1.0 wherever the input is bright.

    ``_forward`` only ever calls ``model.predict(batch, verbose=0)`` and expects
    ``(1, H, W, 1)`` back, so this exercises the whole pad / predict / crop path
    deterministically and without the 122 MB weights file.
    """

    def predict(self, batch, verbose=0):
        # The batch is already ImageNet-standardised; +1.0 sits between the
        # standardised values of a black and a white pixel.
        bright = (batch.mean(axis=-1) > 1.0).astype(np.float32)
        return bright[..., None]


def test_the_probability_map_is_cropped_before_thresholding():
    """Crop first, threshold second. Reversing the two reintroduces the padding."""
    image = np.zeros((300, 250, 3), np.uint8)
    model = BrightnessModel()

    probability = inference.predict_probability(model, image)
    mask = inference.binarise(probability, 0.5)

    # 300x250 is padded up to 512x512, so a map that had not been cropped would
    # be more than three times the size of the image it is supposed to describe.
    assert probability.shape == (300, 250)
    assert mask.shape == image.shape[:2]


def test_no_particle_comes_from_the_mirrored_padding():
    """BORDER_REFLECT duplicates edge content; those copies must never be measured.

    A single blob is placed hard against the top edge of a 300x250 image. Padding
    to 512x512 mirrors it upward, creating a second blob that exists only inside
    the padding.
    """
    from batseg import morphometry

    image = np.zeros((300, 250, 3), np.uint8)
    image[0:20, 100:140] = 255  # one blob, flush with the top edge

    padded, box = inference.pad_to_valid(image)
    # Padding is centred, so the blob's columns are offset by box.left.
    reflected = padded[: box.top, box.left + 100 : box.left + 140, 0]
    assert reflected.size and reflected.max() == 255, "the blob was not mirrored"

    mask = inference.binarise(inference.predict_probability(BrightnessModel(), image), 0.5)
    frame, labels = morphometry.analyse(mask, morphometry.AnalysisSettings(min_area_px=4))

    assert len(frame) == 1
    assert frame["area"].iloc[0] == pytest.approx(20 * 40, rel=0.05)
    # Every measured pixel lies inside the original field of view.
    assert labels.shape == image.shape[:2]
    assert (frame["centroid_y"] >= 0).all() and (frame["centroid_y"] < 300).all()
    assert (frame["centroid_x"] >= 0).all() and (frame["centroid_x"] < 250).all()


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
def test_missing_weights_raise_an_actionable_error():
    with pytest.raises(inference.ModelLoadError, match="git lfs"):
        inference.load_segmenter("definitely-not-here.keras")


@needs_weights
def test_model_loads_without_segmentation_models():
    import sys

    model = inference.load_segmenter()
    assert model.input_shape == (None, None, None, 3)
    assert model.output_shape == (None, None, None, 1)
    # The legacy dependency chain must not be needed to get this far.
    assert "segmentation_models" not in sys.modules


@needs_weights
def test_prediction_is_a_probability_map_of_the_original_size():
    model = inference.load_segmenter()
    rng = np.random.default_rng(2)
    image = rng.integers(0, 256, (512, 488, 3), dtype=np.uint8)

    probability = inference.predict_probability(model, image)

    assert probability.shape == (512, 488)
    assert probability.dtype == np.float32
    assert probability.min() >= 0.0 and probability.max() <= 1.0


@needs_weights
def test_non_multiple_of_32_input_does_not_crash():
    """The unpadded U-Net cannot concatenate these shapes; padding must fix it."""
    model = inference.load_segmenter()
    image = np.zeros((600, 431, 3), np.uint8)

    probability = inference.predict_probability(model, image)
    assert probability.shape == (600, 431)
