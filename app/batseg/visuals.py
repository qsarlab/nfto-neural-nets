"""Figure rendering: overlays, label maps and property heat maps.

All renderers return uint8 RGB arrays so they can be shown by Streamlit and
downloaded as PNG without a Matplotlib figure round-trip.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from skimage import segmentation

from . import config

#: Sequential ramp built from the project palette. The control points descend
#: monotonically in relative luminance (0.78 -> 0.55 -> 0.36 -> 0.10), so the
#: map encodes magnitude legibly in greyscale and for colour-vision deficiency.
BRAND_COLORMAP = LinearSegmentedColormap.from_list(
    "batseg",
    ["#F3E3D0", "#D2C4B4", "#81A6C6", "#3A5C79"],
)

COLORMAPS = {
    "Palette": BRAND_COLORMAP,
    "Cividis": "cividis",
    "Viridis": "viridis",
    "Magma": "magma",
}

_GOLDEN_RATIO = 0.618033988749895


def resolve_colormap(colormap):
    """Accept a friendly name, a Matplotlib name, or a colormap object."""
    import matplotlib as mpl

    if isinstance(colormap, str):
        chosen = COLORMAPS.get(colormap, colormap)
        return mpl.colormaps[chosen] if isinstance(chosen, str) else chosen
    return colormap


def _as_rgb(image: np.ndarray) -> np.ndarray:
    """Promote a single-channel uint8 image to RGB."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return image.copy()


def qualitative_colors(count: int) -> np.ndarray:
    """Deterministic, well-separated label colours in the palette's register.

    Hues advance by the golden ratio so neighbouring labels never collide, and
    saturation/value are held in a muted band that matches the interface rather
    than the fully saturated defaults of ``tab20``.
    """
    if count <= 0:
        return np.zeros((0, 3), dtype=np.uint8)

    indices = np.arange(count, dtype=np.float32)
    hue = np.mod(0.08 + indices * _GOLDEN_RATIO, 1.0) * 179.0          # OpenCV hue is 0-179
    saturation = 90.0 + 45.0 * np.mod(indices * 0.37, 1.0)             # ~35-53 %
    value = 190.0 + 50.0 * np.mod(indices * 0.71, 1.0)                 # ~75-94 %

    hsv = np.stack([hue, saturation, value], axis=1).astype(np.uint8)[None, ...]
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0]


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.35,
    color: tuple[int, int, int] = config.OVERLAY_RGB,
) -> np.ndarray:
    """Tint the segmented region over the micrograph."""
    base = _as_rgb(image)
    tint = np.zeros_like(base)
    tint[:] = color
    selection = (mask > 0)[..., None]
    blended = (base * (1 - alpha) + tint * alpha).astype(np.uint8)
    return np.where(selection, blended, base)


def outline_overlay(
    image: np.ndarray,
    labels: np.ndarray,
    color: tuple[int, int, int] = config.OUTLINE_RGB,
    border_color: tuple[int, int, int] = config.BORDER_FLAG_RGB,
    flag_border_particles: bool = True,
) -> np.ndarray:
    """Draw one-pixel particle outlines over the micrograph.

    This is the rendering to use for publication figures: the underlying
    greyscale stays fully visible, so a reader can judge the segmentation.
    """
    base = _as_rgb(image)
    boundaries = segmentation.find_boundaries(labels, mode="inner")
    base[boundaries] = color

    if flag_border_particles:
        touching = segmentation.clear_border(labels)
        edge_labels = (labels > 0) & (touching == 0)
        base[boundaries & edge_labels] = border_color

    return base


def label_overlay(
    image: np.ndarray,
    labels: np.ndarray,
    alpha: float = 0.55,
) -> np.ndarray:
    """Colour every particle individually over a dimmed micrograph."""
    base = _as_rgb(image)
    maximum = int(labels.max())
    if maximum == 0:
        return base

    lookup = np.zeros((maximum + 1, 3), dtype=np.uint8)
    lookup[1:] = qualitative_colors(maximum)
    tinted = lookup[labels]

    selection = (labels > 0)[..., None]
    blended = (base * (1 - alpha) + tinted * alpha).astype(np.uint8)
    return np.where(selection, blended, base)


def annotate_ranks(
    image: np.ndarray,
    frame: pd.DataFrame,
    pixel_scale: float = 1.0,
    limit: int = 25,
    color: tuple[int, int, int] = config.LABEL_RGB,
    halo: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Write rank numbers on the ``limit`` largest particles.

    Labelling every particle in a dense field is illegible, so only the largest
    are annotated -- they are the ones a reader will want to cross-reference
    against the table. ``pixel_scale`` is the micrometres-per-pixel factor used
    to build ``frame``, needed to map calibrated centroids back to pixels.
    """
    canvas = _as_rgb(image)
    if frame.empty or limit <= 0:
        return canvas

    divisor = pixel_scale if pixel_scale > 0 else 1.0
    font_scale = max(0.32, min(canvas.shape[:2]) / 1400.0)

    for row in frame.head(limit).itertuples():
        text = str(row.rank)
        cx = int(round(row.centroid_x / divisor))
        cy = int(round(row.centroid_y / divisor))
        origin = (cx - 4, cy + 4)
        cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_DUPLEX, font_scale, halo, 3, cv2.LINE_AA)
        cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_DUPLEX, font_scale, color, 1, cv2.LINE_AA)
    return canvas


def property_map(
    labels: np.ndarray,
    frame: pd.DataFrame,
    column: str,
    colormap="Palette",
    background: tuple[int, int, int] = (250, 247, 242),
    vmin: float | None = None,
    vmax: float | None = None,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Colour each particle by a descriptor value. Returns ``(image, (vmin, vmax))``."""
    height, width = labels.shape
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = background

    if frame.empty or column not in frame:
        return canvas, (0.0, 1.0)

    values = pd.to_numeric(frame[column], errors="coerce")
    finite = values.dropna()
    if finite.empty:
        return canvas, (0.0, 1.0)

    low = float(finite.min()) if vmin is None else float(vmin)
    high = float(finite.max()) if vmax is None else float(vmax)
    if high <= low:
        high = low + 1e-9

    cmap = resolve_colormap(colormap)
    lookup = np.zeros((int(labels.max()) + 1, 3), dtype=np.uint8)

    for label_id, value in zip(frame["id"].to_numpy(), values.to_numpy()):
        if not np.isfinite(value):
            continue
        rgba = cmap((float(value) - low) / (high - low))
        lookup[int(label_id)] = [int(round(c * 255)) for c in rgba[:3]]

    painted = lookup[labels]
    mask = (labels > 0)[..., None]
    return np.where(mask, painted, canvas), (low, high)


def colorbar_strip(colormap="Palette", width: int = 320, height: int = 18) -> np.ndarray:
    """A horizontal gradient strip for use as a heat-map legend."""
    cmap = resolve_colormap(colormap)
    gradient = np.linspace(0, 1, width, dtype=np.float32)
    row = (np.array([cmap(v)[:3] for v in gradient]) * 255).astype(np.uint8)
    return np.repeat(row[None, ...], height, axis=0)


def probability_heatmap(probability: np.ndarray, colormap="Palette") -> np.ndarray:
    """Render the raw sigmoid output, before thresholding."""
    cmap = resolve_colormap(colormap)
    return (cmap(np.clip(probability, 0.0, 1.0))[..., :3] * 255).astype(np.uint8)


def add_scale_bar(
    image: np.ndarray,
    pixel_size_um: float,
    target_fraction: float = 0.22,
    color: tuple[int, int, int] = (255, 255, 255),
    shadow: tuple[int, int, int] = (20, 28, 38),
) -> np.ndarray:
    """Burn a calibrated scale bar into the bottom-right corner."""
    if pixel_size_um <= 0:
        return image

    canvas = _as_rgb(image)
    height, width = canvas.shape[:2]

    # Choose a round physical length close to the target on-screen fraction.
    raw_um = width * target_fraction * pixel_size_um
    exponent = np.floor(np.log10(raw_um))
    for step in (1, 2, 5, 10):
        nice = step * 10**exponent
        if nice >= raw_um:
            break
    bar_px = int(round(nice / pixel_size_um))
    if bar_px < 8 or bar_px > width * 0.9:
        return canvas

    margin = max(10, height // 28)
    thickness = max(3, height // 140)
    x1, y1 = width - margin, height - margin
    x0, y0 = x1 - bar_px, y1 - thickness

    cv2.rectangle(canvas, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), shadow, -1, cv2.LINE_AA)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), color, -1, cv2.LINE_AA)

    text = f"{nice:g} um"
    scale = max(0.38, min(canvas.shape[:2]) / 1200.0)
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 1)
    origin = (x1 - bar_px // 2 - text_w // 2, y0 - max(6, text_h // 2))
    cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_DUPLEX, scale, shadow, 3, cv2.LINE_AA)
    cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_DUPLEX, scale, color, 1, cv2.LINE_AA)
    return canvas


def to_png_bytes(image: np.ndarray) -> bytes:
    """Encode an RGB (or grey) uint8 array as PNG bytes."""
    payload = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 else image
    ok, buffer = cv2.imencode(".png", payload)
    if not ok:
        raise RuntimeError("PNG encoding failed.")
    return buffer.tobytes()
