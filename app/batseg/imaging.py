"""Bit-depth aware decoding and intensity conversion of X-ray micrographs.

Nano-XCT reconstructions are commonly exported as 16-bit PNG or TIFF and
typically occupy a narrow, offset sub-range of the available dynamic range
(the sample data in this repository spans roughly 13 000-29 700 out of 65 535).

Decoding and intensity conversion are two separate steps here, and the split
matters. :func:`decode` uses ``cv2.IMREAD_UNCHANGED``, so a 16-bit source stays
16-bit and nothing is lost before the user has chosen what to do with it.
:func:`normalise` then applies an explicit, selectable transformation.

The previous pipeline did both at once, via ``cv2.imdecode(..., IMREAD_COLOR)``,
which performs an implicit 16-bit-to-8-bit right shift. That transformation
matches the preprocessing used to train the current model and remains the
recommended default for these weights -- it is offered here as the
``legacy_8bit`` mode. Bit-depth-aware decoding is retained so that preprocessing
is explicit and user-selectable. Alternative normalisation modes may improve
results for some image distributions, but they require separate validation; see
``config.NORMALISATION_MODES`` for the measured mode comparison and its caveats.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from . import config


#: How every file in this application is read. Recorded in provenance so that
#: an exported result states its decoding step rather than implying one.
DECODER_FLAG = "cv2.IMREAD_UNCHANGED"


class ImageDecodeError(ValueError):
    """Raised when a supplied byte buffer cannot be decoded as an image."""


@dataclass
class LoadedImage:
    """A decoded micrograph plus the provenance needed to reproduce it."""

    rgb: np.ndarray                 #: uint8 (H, W, 3) network-ready image
    display: np.ndarray             #: uint8 (H, W) normalised single channel
    raw: np.ndarray                 #: original array, original dtype
    name: str
    bit_depth: int
    original_range: tuple[float, float]
    window: tuple[float, float]     #: intensity window mapped onto 0-255
    mode: str
    channels: int

    @property
    def shape(self) -> tuple[int, int]:
        return self.rgb.shape[0], self.rgb.shape[1]

    def provenance(self) -> dict[str, Any]:
        lo, hi = self.original_range
        wlo, whi = self.window
        return {
            "source": self.name,
            "height_px": self.shape[0],
            "width_px": self.shape[1],
            # Decoding and intensity conversion are recorded separately: the
            # file is always read at its native depth, and what happens next is
            # the user's choice.
            "decoding": DECODER_FLAG,
            "source_bit_depth": self.bit_depth,
            "source_channels": self.channels,
            "source_intensity_min": float(lo),
            "source_intensity_max": float(hi),
            "normalisation": self.mode,
            "normalisation_label": config.NORMALISATION_MODES.get(self.mode, self.mode),
            "window_low": float(wlo),
            "window_high": float(whi),
        }


def decode(data: bytes) -> tuple[np.ndarray, int, int]:
    """Decode raw file bytes, preserving bit depth and channel count.

    Returns ``(array, bit_depth, channels)``. Raises :class:`ImageDecodeError`
    if the buffer is not a readable image.
    """
    if not data:
        raise ImageDecodeError("The uploaded file is empty.")

    buffer = np.frombuffer(data, dtype=np.uint8)
    array = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if array is None:
        raise ImageDecodeError(
            "Could not decode this file as an image. Supported formats are "
            "PNG, TIFF, JPEG and BMP in 8- or 16-bit depth."
        )

    if array.dtype == np.uint16:
        bit_depth = 16
    elif array.dtype in (np.float32, np.float64):
        bit_depth = 32
    else:
        bit_depth = 8

    channels = 1 if array.ndim == 2 else array.shape[2]
    return array, bit_depth, channels


def to_single_channel(array: np.ndarray) -> np.ndarray:
    """Collapse an array to one channel, discarding alpha and colour."""
    if array.ndim == 2:
        return array
    if array.shape[2] == 1:
        return array[:, :, 0]
    if array.shape[2] == 4:
        array = array[:, :, :3]
    # OpenCV delivers BGR; the luminance weights are channel-order dependent.
    b, g, r = array[:, :, 0], array[:, :, 1], array[:, :, 2]
    return (0.114 * b + 0.587 * g + 0.299 * r).astype(array.dtype)


def compute_window(
    plane: np.ndarray,
    mode: str,
    low_percentile: float = config.DEFAULT_LOW_PERCENTILE,
    high_percentile: float = config.DEFAULT_HIGH_PERCENTILE,
) -> tuple[float, float]:
    """Return the ``(low, high)`` intensity window mapped onto 0-255."""
    if mode == "legacy_8bit":
        # A plain right shift of the top 8 bits keeps the whole source range,
        # so the nominal window is the full extent of the dtype.
        max_value = float(np.iinfo(plane.dtype).max) if np.issubdtype(plane.dtype, np.integer) else 1.0
        return 0.0, max_value
    if mode == "minmax":
        return float(plane.min()), float(plane.max())
    # "percentile" and "clahe" share the robust window.
    low, high = np.percentile(plane, [low_percentile, high_percentile])
    return float(low), float(high)


def _legacy_8bit(plane: np.ndarray) -> np.ndarray:
    """Narrow to 8 bits the way ``cv2.IMREAD_COLOR`` does, by right shift.

    This is the transformation the current weights were trained under, so the
    implementation is deliberately bit-exact and must stay that way.
    """
    if plane.dtype == np.uint16:
        return (plane >> 8).astype(np.uint8)
    if np.issubdtype(plane.dtype, np.floating):
        return np.clip(plane * 255.0, 0, 255).astype(np.uint8)
    return plane.astype(np.uint8)


def apply_window(plane: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """Linearly map ``window`` onto 0-255 and clip, returning uint8."""
    low, high = window
    if high <= low:
        high = low + 1.0
    scaled = (plane.astype(np.float32) - low) * (255.0 / (high - low))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def normalise(
    array: np.ndarray,
    mode: str = config.DEFAULT_NORMALISATION,
    low_percentile: float = config.DEFAULT_LOW_PERCENTILE,
    high_percentile: float = config.DEFAULT_HIGH_PERCENTILE,
    clahe_clip: float = 2.0,
    clahe_grid: int = 8,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Convert an arbitrary-depth plane to uint8. Returns ``(image, window)``."""
    if mode not in config.NORMALISATION_MODES:
        raise ValueError(f"Unknown normalisation mode {mode!r}.")

    plane = to_single_channel(array)
    window = compute_window(plane, mode, low_percentile, high_percentile)

    if mode == "legacy_8bit":
        # Reproduce the training-time path bit-for-bit: OpenCV's IMREAD_COLOR
        # narrows 16-bit data with a right shift (v // 256), which is not the
        # same as rescaling by 255/65535 (v // 257). The current weights were
        # trained on the shift, so this must stay exact.
        eight_bit = _legacy_8bit(plane)
    else:
        eight_bit = apply_window(plane, window)

    if mode == "clahe":
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_grid, clahe_grid))
        eight_bit = clahe.apply(eight_bit)

    return eight_bit, window


def load(
    data: bytes,
    name: str = "image",
    mode: str = config.DEFAULT_NORMALISATION,
    low_percentile: float = config.DEFAULT_LOW_PERCENTILE,
    high_percentile: float = config.DEFAULT_HIGH_PERCENTILE,
) -> LoadedImage:
    """Decode and normalise an uploaded file into a :class:`LoadedImage`."""
    array, bit_depth, channels = decode(data)
    plane = to_single_channel(array)
    eight_bit, window = normalise(array, mode, low_percentile, high_percentile)

    return LoadedImage(
        rgb=cv2.cvtColor(eight_bit, cv2.COLOR_GRAY2RGB),
        display=eight_bit,
        raw=array,
        name=name,
        bit_depth=bit_depth,
        original_range=(float(plane.min()), float(plane.max())),
        window=window,
        mode=mode,
        channels=channels,
    )


def intensity_histogram(plane: np.ndarray, bins: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(bin_centres, counts)`` for the raw intensity distribution."""
    plane = to_single_channel(plane)
    counts, edges = np.histogram(plane.ravel(), bins=bins)
    centres = 0.5 * (edges[:-1] + edges[1:])
    return centres, counts


def dominant_value(
    plane: np.ndarray, min_fraction: float = 0.05
) -> tuple[float, float] | None:
    """The most common intensity, when a single value dominates the frame.

    A tomographic reconstruction is a cylinder stored in a rectangular raster,
    so the corners outside the reconstructed volume carry one constant fill
    value -- for a disc inscribed in a square that is roughly a quarter of the
    pixels. It is not sample data, but it is by far the tallest thing in the
    intensity histogram, and without a label it reads as a real population.

    Returns ``(value, fraction)``, or ``None`` when no single value accounts for
    at least ``min_fraction`` of the image. The threshold matters: a genuine
    intensity mode in a continuous-valued reconstruction is spread over many
    adjacent values and will not reach it, whereas a fill constant is exact.
    """
    plane = to_single_channel(plane)
    if plane.size == 0:
        return None
    values, counts = np.unique(plane, return_counts=True)
    peak = int(np.argmax(counts))
    fraction = float(counts[peak]) / plane.size
    if fraction < min_fraction:
        return None
    return float(values[peak]), fraction
