"""Particle labelling and shape descriptors.

Descriptors are computed with ``scikit-image``'s ``regionprops``, the reference
implementation used throughout the microscopy and materials-science
literature. That matters for three quantities the previous OpenCV-contour
implementation got wrong:

* **Area** was the polygon area of the traced contour rather than the pixel
  count, and interior holes were never subtracted or reported.
* **Eccentricity** was reported as the axis ratio ``b/a``. Eccentricity is
  ``sqrt(1 - (b/a)^2)`` -- a circle is 0, not 1.
* **Convexity** was defined identically to solidity (``area / hull area``), so
  the two columns were always equal. Convexity is a *perimeter* ratio,
  ``hull perimeter / perimeter``, and measures boundary roughness instead.

Orientation is derived from the second central moments and reported in
``[0, 180)`` degrees measured anticlockwise from the horizontal axis, which is
well defined regardless of how the fitted ellipse's axes happen to be ordered.

Every descriptor is measured on the *same* binary region, so area, moments and
perimeter always refer to one consistent object -- hole filling, if requested,
happens once, before labelling.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from skimage import measure, segmentation

from . import config


@dataclass
class AnalysisSettings:
    """Everything that influences the particle table, recorded for provenance."""

    min_area_px: int = config.DEFAULT_MIN_AREA_PX
    connectivity: int = 2                 # 2 = 8-connected foreground (ImageJ default)
    fill_holes: bool = True
    exclude_border: bool = False
    separate_touching: bool = False
    separation_sigma: float = 2.0
    separation_min_distance: int = 7
    pixel_size_um: float = 0.0

    @property
    def scale(self) -> float:
        """Micrometres per pixel, or 1.0 when results stay in pixels."""
        return self.pixel_size_um if self.pixel_size_um > 0 else 1.0

    @property
    def calibrated(self) -> bool:
        return self.pixel_size_um > 0

    @property
    def length_unit(self) -> str:
        return "um" if self.calibrated else "px"

    @property
    def area_unit(self) -> str:
        return "um2" if self.calibrated else "px2"

    def provenance(self) -> dict[str, object]:
        return asdict(self)


# --------------------------------------------------------------------------
# Mask conditioning
# --------------------------------------------------------------------------
def _separate(binary: np.ndarray, sigma: float, min_distance: int) -> np.ndarray:
    """Split touching particles with a distance-transform watershed.

    Electrode particles are frequently in contact, and a purely
    connectivity-based labelling merges them into one implausibly large
    region. Seeding a watershed at the maxima of the smoothed Euclidean
    distance transform cuts them along the narrow necks between grains.
    ``watershed_line=True`` leaves a one-pixel gap *between basins only*, so
    the outer boundary of each particle is preserved.
    """
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max

    distance = ndi.distance_transform_edt(binary)
    if sigma > 0:
        distance = ndi.gaussian_filter(distance, sigma)

    coordinates = peak_local_max(
        distance,
        labels=binary,
        min_distance=max(int(min_distance), 1),
        exclude_border=False,
    )
    if len(coordinates) == 0:
        return binary

    seeds = np.zeros(distance.shape, dtype=bool)
    seeds[tuple(coordinates.T)] = True
    markers, _ = ndi.label(seeds)

    basins = segmentation.watershed(-distance, markers, mask=binary, watershed_line=True)
    return basins > 0


def clean_mask(mask: np.ndarray, settings: AnalysisSettings) -> np.ndarray:
    """Apply hole filling and optional watershed separation to a binary mask."""
    from scipy import ndimage as ndi

    binary = np.asarray(mask) > 0

    if settings.fill_holes:
        binary = ndi.binary_fill_holes(binary)

    if settings.separate_touching:
        binary = _separate(binary, settings.separation_sigma, settings.separation_min_distance)

    return binary


def _drop_small(labels: np.ndarray, min_area: int) -> np.ndarray:
    """Zero out components with fewer than ``min_area`` pixels.

    Implemented directly rather than via ``morphology.remove_small_objects``:
    that function's ``min_size`` parameter is deprecated in scikit-image 0.26
    in favour of ``max_size`` with inclusive semantics, and a bincount is both
    version-proof and unambiguous about the boundary case.
    """
    if min_area <= 0:
        return labels
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return np.where(counts[labels] >= min_area, labels, 0)


def label_mask(mask: np.ndarray, settings: AnalysisSettings) -> np.ndarray:
    """Clean, label and size-filter a binary mask. Returns an int label image."""
    binary = clean_mask(mask, settings)
    labels = measure.label(binary, connectivity=settings.connectivity)
    labels = _drop_small(labels, settings.min_area_px)

    if settings.exclude_border:
        labels = segmentation.clear_border(labels)

    # Renumber so identifiers are contiguous starting at 1.
    return measure.label(labels > 0, connectivity=settings.connectivity)


# --------------------------------------------------------------------------
# Descriptors
# --------------------------------------------------------------------------
def _orientation_degrees(theta: float) -> float:
    """Convert scikit-image's row-referenced angle to degrees from horizontal.

    ``regionprops.orientation`` is the angle in ``[-pi/2, pi/2]`` between the
    image row axis and the major axis. Remapping to ``[0, 180)`` gives
    0 deg = horizontal and 90 deg = vertical.

    The sign is chosen so the angle increases *anticlockwise as displayed*:
    image rows run downwards, so a particle leaning up-to-the-right reads as an
    acute positive angle, the way an angle would be read off a plot. An axis has
    no direction, hence the half-turn range.
    """
    return float((np.degrees(theta) - 90.0) % 180.0)


def measure_particles(labels: np.ndarray, settings: AnalysisSettings) -> pd.DataFrame:
    """Compute the descriptor table for a label image."""
    height, width = labels.shape
    scale = settings.scale
    records = []

    for prop in measure.regionprops(labels):
        area_px = float(prop.area)
        perimeter = float(prop.perimeter_crofton)
        hull_perimeter = float(measure.perimeter_crofton(prop.image_convex))

        major = float(prop.axis_major_length)
        minor = float(prop.axis_minor_length)
        hull_area = float(prop.area_convex)

        min_row, min_col, max_row, max_col = prop.bbox
        touches_border = bool(
            min_row == 0 or min_col == 0 or max_row == height or max_col == width
        )

        records.append(
            {
                "id": int(prop.label),
                "area": area_px * scale**2,
                "equivalent_diameter": float(np.sqrt(4.0 * area_px / np.pi)) * scale,
                "perimeter": perimeter * scale,
                "major_axis": major * scale,
                "minor_axis": minor * scale,
                "feret_max": float(prop.feret_diameter_max) * scale,
                "aspect_ratio": (major / minor) if minor > 0 else np.nan,
                "eccentricity": float(prop.eccentricity),
                "circularity": (4.0 * np.pi * area_px / perimeter**2) if perimeter > 0 else np.nan,
                "solidity": (area_px / hull_area) if hull_area > 0 else np.nan,
                "convexity": (hull_perimeter / perimeter) if perimeter > 0 else np.nan,
                "extent": float(prop.extent),
                "orientation": _orientation_degrees(float(prop.orientation)),
                "holes": int(1 - prop.euler_number),
                "centroid_x": float(prop.centroid[1]) * scale,
                "centroid_y": float(prop.centroid[0]) * scale,
                "touches_border": touches_border,
            }
        )

    columns = ["id", *[key for key, *_ in config.DESCRIPTORS]]
    frame = pd.DataFrame.from_records(records, columns=columns)

    if not frame.empty:
        frame = frame.sort_values("area", ascending=False).reset_index(drop=True)
        # Rank 1 is the largest particle, matching the original app's ordering.
        frame.insert(0, "rank", np.arange(1, len(frame) + 1))
    else:
        frame.insert(0, "rank", pd.Series(dtype="int64"))

    return frame


def analyse(mask: np.ndarray, settings: AnalysisSettings) -> tuple[pd.DataFrame, np.ndarray]:
    """Full pipeline: clean, label, filter and measure. Returns ``(table, labels)``."""
    labels = label_mask(mask, settings)
    return measure_particles(labels, settings), labels


# --------------------------------------------------------------------------
# Presentation helpers
# --------------------------------------------------------------------------
def column_labels(settings: AnalysisSettings) -> dict[str, str]:
    """Map descriptor keys to display headers carrying the right unit."""
    headers = {"rank": "#", "id": "Label"}
    for key, title, unit, _ in config.DESCRIPTORS:
        if unit == "px":
            headers[key] = f"{title} ({settings.length_unit})"
        elif unit == "px2":
            headers[key] = f"{title} ({settings.area_unit})"
        elif unit == "deg":
            headers[key] = f"{title} (deg)"
        else:
            headers[key] = title
    return headers


def summarise(frame: pd.DataFrame, labels: np.ndarray, settings: AnalysisSettings) -> dict[str, float]:
    """Field-of-view level statistics suitable for a results header."""
    total_px = int(labels.size)
    covered_px = int((labels > 0).sum())

    if frame.empty:
        return {
            "count": 0,
            "area_fraction": 0.0,
            "median_diameter": float("nan"),
            "mean_circularity": float("nan"),
            "border_fraction": 0.0,
            "total_area": 0.0,
        }

    return {
        "count": int(len(frame)),
        "area_fraction": covered_px / total_px if total_px else 0.0,
        "median_diameter": float(frame["equivalent_diameter"].median()),
        "mean_circularity": float(frame["circularity"].mean()),
        "border_fraction": float(frame["touches_border"].mean()),
        "total_area": float(frame["area"].sum()),
    }
