"""Analytic checks on the shape descriptors.

Each test builds a synthetic object whose descriptors are known in closed form,
so a regression in the measurement code fails here rather than silently
shifting published numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

from batseg import morphometry
from batseg.morphometry import AnalysisSettings


def disc(radius: int, canvas: int = 200) -> np.ndarray:
    """A filled circle centred on a square canvas."""
    yy, xx = np.ogrid[:canvas, :canvas]
    centre = canvas // 2
    mask = (yy - centre) ** 2 + (xx - centre) ** 2 <= radius**2
    return (mask * 255).astype(np.uint8)


def rectangle(height: int, width: int, canvas: int = 200) -> np.ndarray:
    mask = np.zeros((canvas, canvas), np.uint8)
    top, left = (canvas - height) // 2, (canvas - width) // 2
    mask[top : top + height, left : left + width] = 255
    return mask


@pytest.fixture
def settings() -> AnalysisSettings:
    return AnalysisSettings(min_area_px=4)


# ----------------------------------------------------------------------
# Area and diameter
# ----------------------------------------------------------------------
def test_disc_area_matches_pi_r_squared(settings):
    radius = 40
    frame, _ = morphometry.analyse(disc(radius), settings)

    assert len(frame) == 1
    assert frame.loc[0, "area"] == pytest.approx(np.pi * radius**2, rel=0.01)
    assert frame.loc[0, "equivalent_diameter"] == pytest.approx(2 * radius, rel=0.01)


def test_rectangle_area_is_exact_pixel_count(settings):
    frame, _ = morphometry.analyse(rectangle(30, 50), settings)
    assert frame.loc[0, "area"] == pytest.approx(30 * 50, rel=1e-9)


# ----------------------------------------------------------------------
# Shape descriptors
# ----------------------------------------------------------------------
def test_disc_is_circular_and_not_eccentric(settings):
    frame, _ = morphometry.analyse(disc(45), settings)
    row = frame.loc[0]

    # A circle has eccentricity 0 -- the old code reported b/a = 1 here.
    assert row["eccentricity"] == pytest.approx(0.0, abs=0.05)
    assert row["circularity"] == pytest.approx(1.0, abs=0.05)
    assert row["solidity"] == pytest.approx(1.0, abs=0.02)
    assert row["convexity"] == pytest.approx(1.0, abs=0.03)
    assert row["aspect_ratio"] == pytest.approx(1.0, abs=0.02)


def test_eccentricity_follows_the_ellipse_definition(settings):
    """A 2:1 ellipse has eccentricity sqrt(1 - (1/2)^2) = 0.866."""
    canvas = 240
    yy, xx = np.ogrid[:canvas, :canvas]
    centre = canvas // 2
    mask = ((yy - centre) / 30.0) ** 2 + ((xx - centre) / 60.0) ** 2 <= 1.0

    frame, _ = morphometry.analyse((mask * 255).astype(np.uint8), settings)
    row = frame.loc[0]

    assert row["eccentricity"] == pytest.approx(np.sqrt(1 - 0.25), abs=0.02)
    assert row["aspect_ratio"] == pytest.approx(2.0, rel=0.03)


def lobed(amplitude: float, lobes: int, base: float = 70.0, canvas: int = 240) -> np.ndarray:
    """A disc whose radius is modulated sinusoidally with polar angle."""
    yy, xx = np.mgrid[:canvas, :canvas]
    centre = canvas // 2
    radius = np.hypot(yy - centre, xx - centre)
    angle = np.arctan2(yy - centre, xx - centre)
    mask = radius <= (base + amplitude * np.cos(lobes * angle))
    return (mask * 255).astype(np.uint8)


def test_convexity_and_solidity_measure_different_things(settings):
    """A finely crenellated disc is nearly convex in *area* but not in *perimeter*.

    Its boundary wanders, so the hull perimeter is much shorter than the traced
    perimeter (low convexity), while the enclosed area is almost the hull area
    (high solidity). The previous implementation defined both as
    area / hull-area, so it reported the same number twice and could not tell
    a rough particle from a concave one.
    """
    frame, _ = morphometry.analyse(lobed(amplitude=2, lobes=60), settings)
    row = frame.loc[0]

    assert row["solidity"] > 0.93, "a shallow-ripple disc encloses nearly its hull"
    assert row["convexity"] < 0.75, "but its outline is far longer than the hull's"
    assert row["solidity"] - row["convexity"] > 0.15


def test_star_shape_is_deficient_in_both_measures(settings):
    """Deep lobes reduce area *and* perimeter convexity, by different amounts."""
    frame, _ = morphometry.analyse(lobed(amplitude=28, lobes=6, base=55, canvas=220), settings)
    row = frame.loc[0]

    assert row["solidity"] < 0.95
    assert row["convexity"] < 0.95
    assert row["solidity"] != pytest.approx(row["convexity"], abs=0.01)


def test_square_extent_is_one(settings):
    frame, _ = morphometry.analyse(rectangle(40, 40), settings)
    assert frame.loc[0, "extent"] == pytest.approx(1.0, abs=1e-6)


# ----------------------------------------------------------------------
# Orientation
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("height", "width", "expected"),
    [(20, 90, 0.0), (90, 20, 90.0)],
)
def test_orientation_is_measured_from_the_horizontal(height, width, expected, settings):
    frame, _ = morphometry.analyse(rectangle(height, width), settings)
    angle = frame.loc[0, "orientation"]
    # 0 and 180 name the same axis.
    assert min(abs(angle - expected), abs(angle - expected - 180)) < 2.0


def test_orientation_stays_within_half_turn(settings):
    canvas = 240
    yy, xx = np.mgrid[:canvas, :canvas]
    for degrees in (15, 40, 65, 120, 155):
        theta = np.radians(degrees)
        u = (xx - 120) * np.cos(theta) + (yy - 120) * np.sin(theta)
        v = -(xx - 120) * np.sin(theta) + (yy - 120) * np.cos(theta)
        mask = (u / 60.0) ** 2 + (v / 20.0) ** 2 <= 1.0

        frame, _ = morphometry.analyse((mask * 255).astype(np.uint8), settings)
        angle = frame.loc[0, "orientation"]
        assert 0.0 <= angle < 180.0
        # The image y-axis points down, so a mathematically anticlockwise
        # rotation appears clockwise; the axis itself must still match.
        expected = (-degrees) % 180
        assert min(abs(angle - expected), 180 - abs(angle - expected)) < 3.0


# ----------------------------------------------------------------------
# Labelling behaviour
# ----------------------------------------------------------------------
def test_min_area_filter_drops_speckle(settings):
    mask = rectangle(40, 40)
    mask[5, 5] = 255           # one-pixel speck
    mask[10:12, 10:12] = 255   # four-pixel speck

    strict = AnalysisSettings(min_area_px=100)
    frame, _ = morphometry.analyse(mask, strict)
    assert len(frame) == 1


def test_border_particles_are_flagged_and_optionally_removed():
    mask = np.zeros((120, 120), np.uint8)
    mask[0:20, 40:70] = 255     # touches the top edge
    mask[50:80, 50:80] = 255    # fully interior

    keep = AnalysisSettings(min_area_px=10, exclude_border=False)
    frame, _ = morphometry.analyse(mask, keep)
    assert len(frame) == 2
    assert frame["touches_border"].sum() == 1

    drop = AnalysisSettings(min_area_px=10, exclude_border=True)
    frame, _ = morphometry.analyse(mask, drop)
    assert len(frame) == 1
    assert not frame["touches_border"].any()


def test_holes_are_filled_or_counted():
    mask = rectangle(60, 60)
    mask[95:105, 95:105] = 0    # punch a hole in the middle

    filled = AnalysisSettings(min_area_px=10, fill_holes=True)
    frame, _ = morphometry.analyse(mask, filled)
    assert frame.loc[0, "area"] == pytest.approx(3600, rel=1e-9)
    assert frame.loc[0, "holes"] == 0

    kept = AnalysisSettings(min_area_px=10, fill_holes=False)
    frame, _ = morphometry.analyse(mask, kept)
    assert frame.loc[0, "area"] == pytest.approx(3600 - 100, rel=1e-9)
    assert frame.loc[0, "holes"] == 1


def test_watershed_splits_two_touching_discs():
    canvas = 260
    yy, xx = np.ogrid[:canvas, :canvas]
    left = (yy - 130) ** 2 + (xx - 105) ** 2 <= 45**2
    right = (yy - 130) ** 2 + (xx - 185) ** 2 <= 45**2
    mask = ((left | right) * 255).astype(np.uint8)

    merged = AnalysisSettings(min_area_px=50, separate_touching=False)
    frame, _ = morphometry.analyse(mask, merged)
    assert len(frame) == 1

    split = AnalysisSettings(min_area_px=50, separate_touching=True,
                             separation_sigma=2.0, separation_min_distance=20)
    frame, _ = morphometry.analyse(mask, split)
    assert len(frame) == 2


def test_particles_are_ranked_largest_first(settings):
    mask = np.zeros((200, 200), np.uint8)
    mask[10:30, 10:30] = 255     # 400 px
    mask[60:120, 60:120] = 255   # 3600 px
    mask[150:160, 150:160] = 255 # 100 px

    frame, _ = morphometry.analyse(mask, settings)
    assert list(frame["rank"]) == [1, 2, 3]
    assert list(frame["area"]) == sorted(frame["area"], reverse=True)


# ----------------------------------------------------------------------
# Calibration
# ----------------------------------------------------------------------
def test_pixel_size_scales_lengths_and_areas():
    mask = rectangle(40, 40)
    pixels = AnalysisSettings(min_area_px=10, pixel_size_um=0.0)
    microns = AnalysisSettings(min_area_px=10, pixel_size_um=0.25)

    a, _ = morphometry.analyse(mask, pixels)
    b, _ = morphometry.analyse(mask, microns)

    assert b.loc[0, "area"] == pytest.approx(a.loc[0, "area"] * 0.25**2)
    assert b.loc[0, "perimeter"] == pytest.approx(a.loc[0, "perimeter"] * 0.25)
    assert b.loc[0, "equivalent_diameter"] == pytest.approx(a.loc[0, "equivalent_diameter"] * 0.25)
    # Dimensionless descriptors must be unaffected by calibration.
    assert b.loc[0, "circularity"] == pytest.approx(a.loc[0, "circularity"])
    assert b.loc[0, "eccentricity"] == pytest.approx(a.loc[0, "eccentricity"])


def test_empty_mask_returns_an_empty_but_typed_frame(settings):
    frame, labels = morphometry.analyse(np.zeros((64, 64), np.uint8), settings)
    assert frame.empty
    assert "area" in frame.columns
    assert labels.max() == 0

    summary = morphometry.summarise(frame, labels, settings)
    assert summary["count"] == 0
    assert summary["area_fraction"] == 0.0
