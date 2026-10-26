"""Decoding and intensity-conversion behaviour."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from batseg import config, imaging


def encode(array: np.ndarray, suffix: str = ".png") -> bytes:
    ok, buffer = cv2.imencode(suffix, array)
    assert ok
    return buffer.tobytes()


def test_sixteen_bit_depth_is_detected_not_truncated():
    source = np.linspace(13000, 29700, 512 * 488, dtype=np.uint16).reshape(512, 488)
    loaded = imaging.load(encode(source), "slice.png", mode="minmax")

    assert loaded.bit_depth == 16
    assert loaded.rgb.dtype == np.uint8
    assert loaded.rgb.shape == (512, 488, 3)
    # The occupied range is stretched across the full 8-bit span.
    assert loaded.display.min() == 0
    assert loaded.display.max() == 255
    assert loaded.original_range == (13000.0, 29700.0)


def test_decoder_preserves_the_source_bit_depth_before_any_conversion():
    """Stage 1 must not lose information, whatever stage 2 later does with it.

    Checked at the decoder rather than through load(), so it holds independently
    of which conversion mode happens to be the default.
    """
    source = np.linspace(0, 65535, 64 * 64, dtype=np.uint16).reshape(64, 64)
    array, bit_depth, channels = imaging.decode(encode(source))

    assert array.dtype == np.uint16
    assert bit_depth == 16
    assert channels == 1
    assert array.max() > 255  # i.e. nothing was narrowed on the way in
    np.testing.assert_array_equal(array, source)


def test_legacy_8bit_reproduces_the_original_right_shift():
    source = np.linspace(13000, 29700, 512 * 488, dtype=np.uint16).reshape(512, 488)
    loaded = imaging.load(encode(source), "slice.png", mode="legacy_8bit")

    np.testing.assert_array_equal(loaded.display, (source >> 8).astype(np.uint8))
    # Which is exactly what cv2.IMREAD_COLOR does, i.e. the original training
    # pipeline's path -- this must stay bit-exact for the current weights.
    legacy = cv2.imdecode(np.frombuffer(encode(source), np.uint8), cv2.IMREAD_COLOR)
    np.testing.assert_array_equal(loaded.display, legacy[:, :, 0])


def test_legacy_8bit_maps_known_values_to_known_results():
    """Regression vector, so the conversion cannot drift to v * 255 / 65535."""
    source = np.array([[0, 255, 256, 257, 32768, 65535]], dtype=np.uint16)
    expected = np.array([[0, 0, 1, 1, 128, 255]], dtype=np.uint8)

    eight_bit, _ = imaging.normalise(source, mode="legacy_8bit")

    np.testing.assert_array_equal(eight_bit, expected)


def test_legacy_8bit_is_deterministic():
    rng = np.random.default_rng(7)
    source = rng.integers(0, 65535, (96, 96), dtype=np.uint16)
    payload = encode(source)

    first = imaging.load(payload, "s.png", mode="legacy_8bit")
    second = imaging.load(payload, "s.png", mode="legacy_8bit")

    np.testing.assert_array_equal(first.display, second.display)
    np.testing.assert_array_equal(first.rgb, second.rgb)
    assert first.window == second.window


def test_the_default_mode_is_the_legacy_conversion():
    source = np.linspace(13000, 29700, 128 * 128, dtype=np.uint16).reshape(128, 128)
    loaded = imaging.load(encode(source), "slice.png")  # no mode= argument

    assert loaded.mode == config.DEFAULT_NORMALISATION == "legacy_8bit"
    np.testing.assert_array_equal(loaded.display, (source >> 8).astype(np.uint8))


def test_choosing_another_mode_takes_a_different_preprocessing_path():
    source = np.linspace(13000, 29700, 128 * 128, dtype=np.uint16).reshape(128, 128)
    payload = encode(source)

    legacy = imaging.load(payload, "s.png", mode="legacy_8bit")
    stretched = imaging.load(payload, "s.png", mode="minmax")

    assert not np.array_equal(legacy.display, stretched.display)
    assert legacy.window != stretched.window
    # The legacy path keeps the whole dtype range; min-max fits the occupied one.
    assert legacy.window == (0.0, 65535.0)
    assert stretched.window == (13000.0, 29700.0)
    assert legacy.display.max() < 255 and stretched.display.max() == 255


def test_eight_bit_input_passes_through_min_max():
    source = np.zeros((64, 64), np.uint8)
    source[16:48, 16:48] = 200
    loaded = imaging.load(encode(source), "flat.png", mode="minmax")

    assert loaded.bit_depth == 8
    assert loaded.display.min() == 0
    assert loaded.display.max() == 255


def test_rgb_input_is_collapsed_to_one_channel():
    source = np.dstack(
        [np.full((32, 32), 10, np.uint8), np.full((32, 32), 120, np.uint8), np.full((32, 32), 240, np.uint8)]
    )
    loaded = imaging.load(encode(source), "colour.png", mode="legacy_8bit")

    assert loaded.channels == 3
    assert loaded.display.ndim == 2
    # OpenCV hands back BGR, so luminance = .114*10 + .587*120 + .299*240.
    assert loaded.display[0, 0] == pytest.approx(0.114 * 10 + 0.587 * 120 + 0.299 * 240, abs=1)


def test_all_three_output_channels_are_identical():
    source = np.random.default_rng(0).integers(0, 65535, (48, 48), dtype=np.uint16)
    loaded = imaging.load(encode(source), "noise.png", mode="minmax")

    np.testing.assert_array_equal(loaded.rgb[:, :, 0], loaded.rgb[:, :, 1])
    np.testing.assert_array_equal(loaded.rgb[:, :, 1], loaded.rgb[:, :, 2])


def test_percentile_window_clips_hot_pixels():
    source = np.full((64, 64), 1000, np.uint16)
    source[0, 0] = 60000  # a single hot pixel

    stretched = imaging.load(encode(source), "hot.png", mode="minmax")
    clipped = imaging.load(encode(source), "hot.png", mode="percentile",
                           low_percentile=1.0, high_percentile=99.0)

    # Min-max lets one bad pixel compress everything else to black.
    assert stretched.display[32, 32] == 0
    # The percentile window rejects it, so the bulk keeps its dynamic range.
    assert clipped.window[1] < 60000


def test_flat_image_does_not_divide_by_zero():
    source = np.full((32, 32), 7, np.uint16)
    loaded = imaging.load(encode(source), "flat.png", mode="minmax")
    assert np.isfinite(loaded.display).all()


def test_undecodable_payload_raises_a_clear_error():
    with pytest.raises(imaging.ImageDecodeError):
        imaging.load(b"this is not an image", "bogus.txt")

    with pytest.raises(imaging.ImageDecodeError):
        imaging.load(b"", "empty.png")


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        imaging.normalise(np.zeros((8, 8), np.uint8), mode="sharpen")


def test_intensity_histogram_covers_every_pixel():
    source = np.linspace(13000, 29700, 256 * 256, dtype=np.uint16).reshape(256, 256)
    loaded = imaging.load(encode(source), "s.png", mode="minmax")

    centres, counts = imaging.intensity_histogram(loaded.raw, bins=64)

    assert centres.shape == counts.shape == (64,)
    assert counts.sum() == source.size
    # A min-max window spans the whole occupied range, so nothing is clipped.
    low, high = loaded.window
    within = (centres >= low) & (centres <= high)
    assert counts[within].sum() == source.size


def test_percentile_window_excludes_part_of_the_histogram():
    rng = np.random.default_rng(0)
    source = rng.integers(10000, 30000, (128, 128), dtype=np.uint16)
    loaded = imaging.load(encode(source), "s.png", mode="percentile",
                          low_percentile=5.0, high_percentile=95.0)

    centres, counts = imaging.intensity_histogram(loaded.raw, bins=64)
    low, high = loaded.window
    within = (centres >= low) & (centres <= high)

    assert 0.80 < counts[within].sum() / counts.sum() < 1.0


def test_dominant_value_finds_a_reconstruction_fill_constant():
    """A disc of sample data in a square raster: the corners are one constant.

    That constant is about a quarter of the frame and dwarfs everything else in
    the intensity histogram, so Figure 3 labels it rather than letting it read
    as a real population.
    """
    rng = np.random.default_rng(0)
    plane = np.full((512, 488), 19736, np.uint16)
    yy, xx = np.ogrid[:512, :488]
    disc = (xx - 243) ** 2 + (yy - 255) ** 2 <= 238 ** 2
    plane[disc] = rng.integers(13000, 29700, int(disc.sum()), dtype=np.uint16)

    found = imaging.dominant_value(plane)

    assert found is not None
    value, fraction = found
    assert value == 19736
    assert 0.20 < fraction < 0.35  # the corners of a square around a disc


def test_dominant_value_ignores_a_smoothly_spread_distribution():
    """A genuine mode spans many adjacent values and must not be flagged."""
    rng = np.random.default_rng(1)
    plane = rng.integers(13000, 29700, (512, 488), dtype=np.uint16)

    assert imaging.dominant_value(plane) is None


def test_dominant_value_handles_degenerate_input():
    assert imaging.dominant_value(np.full((32, 32), 7, np.uint16)) == (7.0, 1.0)
    assert imaging.dominant_value(np.zeros((0, 0), np.uint16)) is None


def test_dominant_value_threshold_is_respected():
    plane = np.arange(100, dtype=np.uint16).reshape(10, 10)
    plane[0, :] = 5  # 10 % of the image on one value

    assert imaging.dominant_value(plane, min_fraction=0.05) == (5.0, pytest.approx(0.10))
    assert imaging.dominant_value(plane, min_fraction=0.5) is None


def test_provenance_records_the_window():
    source = np.linspace(0, 60000, 32 * 32, dtype=np.uint16).reshape(32, 32)
    loaded = imaging.load(encode(source), "s.png", mode="minmax")
    record = loaded.provenance()

    assert record["source_bit_depth"] == 16
    assert record["normalisation"] == "minmax"
    assert record["height_px"] == 32 and record["width_px"] == 32
    assert record["window_low"] == loaded.window[0]


def test_provenance_separates_decoding_from_intensity_conversion():
    """The two are different claims and an export must not conflate them."""
    source = np.linspace(0, 60000, 32 * 32, dtype=np.uint16).reshape(32, 32)
    record = imaging.load(encode(source), "s.png", mode="legacy_8bit").provenance()

    assert record["decoding"] == "cv2.IMREAD_UNCHANGED"
    assert record["source_bit_depth"] == 16
    assert record["normalisation"] == "legacy_8bit"
    assert record["normalisation_label"] == config.NORMALISATION_MODES["legacy_8bit"]
