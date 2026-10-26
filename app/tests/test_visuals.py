"""Renderers must always hand back a displayable uint8 RGB image."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from batseg import morphometry, visuals
from batseg.morphometry import AnalysisSettings


@pytest.fixture
def scene():
    """A grey field with three discs, plus its label image and particle table."""
    grey = np.full((200, 240), 60, np.uint8)
    mask = np.zeros((200, 240), np.uint8)
    yy, xx = np.ogrid[:200, :240]
    for cy, cx, r in [(60, 60, 25), (130, 140, 35), (40, 210, 30)]:
        blob = (yy - cy) ** 2 + (xx - cx) ** 2 <= r**2
        mask[blob] = 255
        grey[blob] = 190

    settings = AnalysisSettings(min_area_px=10)
    frame, labels = morphometry.analyse(mask, settings)
    return grey, mask, labels, frame, settings


def assert_displayable(image, shape):
    assert image.dtype == np.uint8
    assert image.shape == (*shape, 3)


def test_overlay_mask_tints_only_the_mask(scene):
    grey, mask, _, _, _ = scene
    out = visuals.overlay_mask(grey, mask, alpha=0.5)

    assert_displayable(out, grey.shape)
    background = mask == 0
    # Outside the mask the greyscale is untouched.
    np.testing.assert_array_equal(out[background][:, 0], grey[background])
    # Inside it, the tint has shifted the pixels.
    assert not np.array_equal(out[mask > 0][:, 0], grey[mask > 0])


def test_outline_overlay_draws_a_thin_boundary(scene):
    grey, _, labels, _, _ = scene
    out = visuals.outline_overlay(grey, labels)

    assert_displayable(out, grey.shape)
    changed = (out != cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB)).any(axis=2)
    # Outlines touch a small minority of pixels, not whole particles.
    assert 0 < changed.sum() < 0.15 * changed.size


def test_label_overlay_gives_each_particle_its_own_colour(scene):
    grey, _, labels, _, _ = scene
    out = visuals.label_overlay(grey, labels)

    assert_displayable(out, grey.shape)
    colours = {tuple(out[labels == i].mean(axis=0).round().astype(int)) for i in (1, 2, 3)}
    assert len(colours) == 3


def test_qualitative_colours_are_distinct_and_bounded():
    colours = visuals.qualitative_colors(64)
    assert colours.shape == (64, 3)
    assert colours.dtype == np.uint8
    # Golden-ratio hue stepping must not repeat a colour within the run.
    assert len({tuple(c) for c in colours}) > 55


def test_qualitative_colours_handle_the_empty_case():
    assert visuals.qualitative_colors(0).shape == (0, 3)


def test_property_map_spans_the_value_range(scene):
    _, _, labels, frame, _ = scene
    painted, (low, high) = visuals.property_map(labels, frame, "area")

    assert_displayable(painted, labels.shape)
    assert low == pytest.approx(frame["area"].min())
    assert high == pytest.approx(frame["area"].max())
    # The three particles must not all land on the same colour.
    assert len({tuple(painted[labels == i][0]) for i in (1, 2, 3)}) == 3


def test_property_map_on_an_empty_table_returns_the_background(scene):
    import pandas as pd

    _, _, labels, frame, _ = scene
    painted, _ = visuals.property_map(labels, frame.iloc[0:0], "area")
    assert_displayable(painted, labels.shape)
    assert len(np.unique(painted.reshape(-1, 3), axis=0)) == 1


def test_annotate_ranks_writes_only_the_requested_number(scene):
    grey, _, labels, frame, _ = scene
    base = visuals.outline_overlay(grey, labels)

    none = visuals.annotate_ranks(base, frame, limit=0)
    np.testing.assert_array_equal(none, base)

    some = visuals.annotate_ranks(base, frame, limit=2)
    assert (some != base).any()


def test_annotate_ranks_maps_calibrated_centroids_back_to_pixels():
    """With a pixel size set, centroids are in micrometres and must be rescaled."""
    mask = np.zeros((120, 120), np.uint8)
    mask[50:70, 50:70] = 255

    settings = AnalysisSettings(min_area_px=10, pixel_size_um=0.5)
    frame, labels = morphometry.analyse(mask, settings)
    canvas = np.zeros((120, 120, 3), np.uint8)

    out = visuals.annotate_ranks(canvas, frame, pixel_scale=settings.scale, limit=1)
    written = np.argwhere(out.any(axis=2))
    # The glyph must land on the particle (centre 60, 60), not at 30, 30.
    assert 45 <= written[:, 0].mean() <= 75
    assert 45 <= written[:, 1].mean() <= 75


def test_probability_heatmap_maps_zero_and_one_to_the_ramp_ends():
    probability = np.array([[0.0, 0.5], [1.0, 0.25]], np.float32)
    out = visuals.probability_heatmap(probability)

    assert out.shape == (2, 2, 3)
    assert out.dtype == np.uint8
    assert not np.array_equal(out[0, 0], out[1, 0])


def test_colorbar_strip_is_a_horizontal_gradient():
    strip = visuals.colorbar_strip(width=64, height=8)
    assert strip.shape == (8, 64, 3)
    # Constant down each column, varying across the row.
    assert (strip[0] == strip[-1]).all()
    assert not np.array_equal(strip[0, 0], strip[0, -1])


@pytest.mark.parametrize("name", list(visuals.COLORMAPS))
def test_every_named_colormap_resolves(name):
    cmap = visuals.resolve_colormap(name)
    assert len(cmap(0.5)) == 4


def test_scale_bar_is_only_drawn_when_calibrated():
    canvas = np.zeros((300, 400, 3), np.uint8)

    assert np.array_equal(visuals.add_scale_bar(canvas, 0.0), canvas)

    marked = visuals.add_scale_bar(canvas, 0.05)
    assert (marked != canvas).any()
    # It belongs in the lower-right quadrant.
    written = np.argwhere(marked.any(axis=2))
    assert written[:, 0].min() > 150
    assert written[:, 1].max() > 200


def test_png_round_trip_preserves_pixels(scene):
    grey, _, labels, _, _ = scene
    rendered = visuals.outline_overlay(grey, labels)

    payload = visuals.to_png_bytes(rendered)
    assert payload[:8] == b"\x89PNG\r\n\x1a\n"

    decoded = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    np.testing.assert_array_equal(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), rendered)


def test_png_round_trip_handles_a_single_channel_mask(scene):
    _, mask, _, _, _ = scene
    payload = visuals.to_png_bytes(mask)
    decoded = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_GRAYSCALE)
    np.testing.assert_array_equal(decoded, mask)


def test_renderers_survive_an_empty_label_image():
    grey = np.full((64, 64), 50, np.uint8)
    empty = np.zeros((64, 64), np.int32)

    assert_displayable(visuals.outline_overlay(grey, empty), grey.shape)
    assert_displayable(visuals.label_overlay(grey, empty), grey.shape)
    assert_displayable(visuals.overlay_mask(grey, empty), grey.shape)
