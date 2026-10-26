"""Battery XCT Particle Analyser -- Streamlit front-end.

Segments electrode particles in nano-computed-tomography slices with a U-Net
(EfficientNet-B0 encoder) and reports calibrated morphometry for every particle.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from html import escape

# Quieten TensorFlow's C++ layer before it is imported anywhere.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Battery XCT Particle Analyser",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

import batseg  # noqa: E402
from batseg import (  # noqa: E402
    config,
    imaging,
    inference,
    morphometry,
    provenance,
    theme,
    visuals,
)

STRETCH = "stretch"  # st.image / st.dataframe / st.download_button width token

#: Descriptors that make sense as a colour or axis variable. Centroids are
#: positions rather than shape measures, and the boolean edge flag is not
#: continuous, so neither belongs on a heat map or a histogram.
PLOTTABLE = [
    key
    for key, _, _, _ in config.DESCRIPTORS
    if key not in ("touches_border", "centroid_x", "centroid_y")
]


# ==========================================================================
# Cached resources
# ==========================================================================
@st.cache_resource(show_spinner=False)
def get_model():
    return inference.load_segmenter()


@st.cache_resource(show_spinner=False)
def get_devices():
    return inference.describe_devices()


@st.cache_data(show_spinner=False, max_entries=128)
def derive_particles(probability: np.ndarray, threshold: float, settings_key: tuple):
    """Threshold a stored probability map and measure it.

    Cached on the probability map plus every analysis setting, so moving the
    threshold slider re-labels the existing prediction instead of re-running
    the network. Every loaded slice is re-derived on each rerun, so the entry
    budget needs to comfortably exceed a typical stack; beyond it, the oldest
    slices are simply recomputed.
    """
    settings = morphometry.AnalysisSettings(*settings_key)
    mask = inference.binarise(probability, threshold)
    frame, labels = morphometry.analyse(mask, settings)
    return frame, labels, mask


def settings_to_key(settings: morphometry.AnalysisSettings) -> tuple:
    return (
        settings.min_area_px,
        settings.connectivity,
        settings.fill_holes,
        settings.exclude_border,
        settings.separate_touching,
        settings.separation_sigma,
        settings.separation_min_distance,
        settings.pixel_size_um,
    )


# ==========================================================================
# Sidebar - acquisition and analysis controls
# ==========================================================================
def sidebar_controls() -> dict:
    sb = st.sidebar
    sb.markdown(theme.panel_title("Acquisition"), unsafe_allow_html=True)

    pixel_size = sb.number_input(
        "Voxel size (µm/px)",
        min_value=0.0,
        max_value=1000.0,
        value=config.DEFAULT_PIXEL_SIZE_UM,
        step=0.001,
        format="%.4f",
        help=(
            "Physical size of one pixel. Leave at 0 to report every length in "
            "pixels. Setting it converts areas, diameters and perimeters to "
            "micrometres and enables the scale bar."
        ),
    )

    normalisation = sb.selectbox(
        "Intensity conversion",
        options=list(config.NORMALISATION_MODES),
        format_func=lambda k: config.NORMALISATION_MODES[k],
        index=list(config.NORMALISATION_MODES).index(config.DEFAULT_NORMALISATION),
        help=(
            "How the source intensities are mapped onto the 8-bit range the "
            "network expects.\n\n"
            "The current model was trained using the legacy 16-bit-to-8-bit "
            "conversion, so this mode is recommended and selected by default. "
            "The source image is still decoded at its native bit depth — "
            "nothing is silently lost. Alternative intensity normalisation "
            "modes may help with images acquired under different conditions, "
            "but they change the model input distribution and should be "
            "validated before use.\n\n"
            "Changing this setting requires pressing Run segmentation again, "
            "and results obtained with different modes should not be combined "
            "without validation."
        ),
    )

    low_pct, high_pct = config.DEFAULT_LOW_PERCENTILE, config.DEFAULT_HIGH_PERCENTILE
    if normalisation in ("percentile", "clahe"):
        low_pct, high_pct = sb.slider(
            "Contrast percentiles",
            min_value=0.0,
            max_value=100.0,
            value=(config.DEFAULT_LOW_PERCENTILE, config.DEFAULT_HIGH_PERCENTILE),
            step=0.1,
            help="Intensity percentiles mapped to black and white. Clipping the tails rejects hot pixels and ring artefacts.",
        )

    sb.markdown(theme.panel_title("Segmentation"), unsafe_allow_html=True)

    threshold = sb.slider(
        "Probability threshold",
        min_value=0.05,
        max_value=0.95,
        value=config.DEFAULT_THRESHOLD,
        step=0.01,
        help="Sigmoid cut-off separating particle from background. Raising it shrinks particles and splits weak necks.",
    )

    tta = sb.toggle(
        "Flip-averaged inference (TTA)",
        value=False,
        help="Average predictions over horizontal, vertical and 180° flips. Roughly 4× slower, but steadier boundaries.",
    )

    tiling = sb.toggle(
        "Tiled inference",
        value=False,
        help="Process large fields of view in overlapping 512 px windows. Bounds memory and keeps each patch near the training scale.",
    )
    tile_size = None
    if tiling:
        tile_size = sb.select_slider(
            "Tile size (px)",
            options=[512, 640, 768, 1024],
            value=512,
            help=(
                "Side length of each window. 512 matches the size the encoder "
                "was trained on; larger tiles are faster overall but use more "
                "memory and drift further from the training scale."
            ),
        )

    sb.markdown(theme.panel_title("Particle analysis"), unsafe_allow_html=True)

    min_area = sb.number_input(
        "Minimum particle area (px)",
        min_value=0,
        max_value=100_000,
        value=config.DEFAULT_MIN_AREA_PX,
        step=1,
        help="Regions smaller than this are discarded as segmentation speckle.",
    )

    fill_holes = sb.toggle(
        "Fill interior holes",
        value=True,
        help="Treat enclosed voids as part of the particle. Off keeps them as holes and subtracts them from the area.",
    )

    exclude_border = sb.toggle(
        "Exclude edge-truncated particles",
        value=False,
        help="Particles clipped by the field of view have invalid size and shape. Recommended for quantitative work.",
    )

    separate = sb.toggle(
        "Separate touching particles",
        value=False,
        help="Cut contacting grains apart with a distance-transform watershed instead of merging them into one region.",
    )
    sep_sigma, sep_distance = 2.0, 7
    if separate:
        sep_sigma = sb.slider("Smoothing σ (px)", 0.0, 6.0, 2.0, 0.5,
                              help="Blur applied to the distance map. Higher values merge nearby seeds and cut less.")
        sep_distance = sb.slider("Minimum seed spacing (px)", 3, 40, 7, 1,
                                 help="Smallest distance between two particle centres.")

    connectivity = sb.radio(
        "Connectivity",
        options=[2, 1],
        format_func=lambda v: "8-connected" if v == 2 else "4-connected",
        horizontal=True,
        help="Whether diagonally adjacent pixels join the same particle. 8-connected matches ImageJ's default.",
    )

    sb.markdown(theme.panel_title("Rendering"), unsafe_allow_html=True)

    overlay_style = sb.selectbox(
        "Segment rendering",
        [ "Outlines", "Filled labels", "Solid mask"],
        help="Outlines keep the underlying greyscale readable and are the right choice for figures.",
    )
    colormap = sb.selectbox(
        "Colour map",
        list(visuals.COLORMAPS),
        index=0,
        help=(
            "Used for the probability field and the descriptor heat maps. "
            "'Palette' matches this interface; Cividis, Viridis and Magma are "
            "perceptually uniform and are the safer choice for publication."
        ),
    )
    annotate = sb.slider("Annotate N largest", 0, 100, 20, 5,
                         help="Rank numbers drawn on the figure, keyed to the # column of the table.")

    calibrated = pixel_size > 0
    scale_bar = sb.toggle(
        "Draw scale bar on figures",
        value=True,
        disabled=not calibrated,
        help=(
            "Draws a calibrated scale bar into the bottom-right corner of the "
            "segmentation figure, so an exported PNG carries its own scale. The "
            "bar is rounded to a 1, 2 or 5 step and labelled in micrometres.\n\n"
            "Needs a voxel size: without one the app has no idea how long a "
            "pixel is, so there is nothing to draw."
        ),
    )
    if not calibrated:
        # Streamlit greys a disabled widget out but never says why, and the
        # control it depends on is in a different section further up.
        sb.caption("Set **Voxel size** under Acquisition to enable this.")

    return {
        "pixel_size": pixel_size,
        "normalisation": normalisation,
        "low_pct": low_pct,
        "high_pct": high_pct,
        "threshold": threshold,
        "tta": tta,
        "tile_size": tile_size,
        "settings": morphometry.AnalysisSettings(
            min_area_px=int(min_area),
            connectivity=int(connectivity),
            fill_holes=fill_holes,
            exclude_border=exclude_border,
            separate_touching=separate,
            separation_sigma=float(sep_sigma),
            separation_min_distance=int(sep_distance),
            pixel_size_um=float(pixel_size),
        ),
        "overlay_style": overlay_style,
        "colormap": colormap,
        "annotate": int(annotate),
        "scale_bar": bool(scale_bar) and pixel_size > 0,
    }


# ==========================================================================
# Inference driver
# ==========================================================================
def run_inference(files, controls) -> list[dict]:
    """Segment every uploaded file, keeping going if an individual one fails."""
    model = get_model()
    results, failures = [], []
    progress = st.progress(0.0, text="Preparing…")

    for index, upload in enumerate(files):
        progress.progress(index / len(files), text=f"{upload.name} — decoding")
        try:
            image = imaging.load(
                upload.getvalue(),
                name=upload.name,
                mode=controls["normalisation"],
                low_percentile=controls["low_pct"],
                high_percentile=controls["high_pct"],
            )
        except imaging.ImageDecodeError as exc:
            failures.append((upload.name, str(exc)))
            continue
        except Exception as exc:  # noqa: BLE001 - one bad file must not sink the batch
            failures.append((upload.name, f"could not be read: {exc}"))
            continue

        def report(fraction: float, message: str, _i=index, _n=upload.name):
            progress.progress((_i + fraction) / len(files), text=f"{_n} — {message}")

        started = time.perf_counter()
        try:
            probability = inference.predict_probability(
                model,
                image.rgb,
                tta=controls["tta"],
                tile_size=controls["tile_size"],
                progress=report,
            )
        except (MemoryError, ValueError, RuntimeError) as exc:
            failures.append(
                (
                    upload.name,
                    f"inference failed on a {image.shape[1]}×{image.shape[0]} image ({exc}). "
                    "Enabling tiled inference in the sidebar usually resolves this.",
                )
            )
            continue
        elapsed = time.perf_counter() - started

        results.append({"image": image, "probability": probability, "elapsed": elapsed})

    progress.empty()
    st.session_state["failures"] = failures
    return results


# ==========================================================================
# Rendering
# ==========================================================================
def compose_figure(image, labels, mask, frame, controls) -> np.ndarray:
    style = controls["overlay_style"]
    base = image.display

    if style == "Outlines":
        canvas = visuals.outline_overlay(base, labels)
    elif style == "Filled labels":
        canvas = visuals.label_overlay(base, labels)
    else:
        canvas = visuals.overlay_mask(base, mask)

    canvas = visuals.annotate_ranks(
        canvas, frame, pixel_scale=controls["settings"].scale, limit=controls["annotate"]
    )
    if controls["scale_bar"]:
        canvas = visuals.add_scale_bar(canvas, controls["pixel_size"])
    return canvas


def summary_tiles(summary: dict, settings: morphometry.AnalysisSettings, elapsed: float) -> str:
    fmt = theme.format_number
    return theme.tiles(
        [
            ("Particles", f"{summary['count']:,}", "", "after filtering"),
            ("Area fraction", f"{100 * summary['area_fraction']:.1f}", "%", "of the field of view"),
            ("Median D_eq", fmt(summary["median_diameter"]), settings.length_unit, "equivalent diameter"),
            ("Mean circularity", fmt(summary["mean_circularity"]), "", "4πA / P²"),
            ("Edge-truncated", f"{100 * summary['border_fraction']:.0f}", "%", "clipped by the field"),
            ("Inference", f"{elapsed:.2f}", "s", "this slice"),
        ]
    )


# ==========================================================================
# Result panels
# ==========================================================================
def panel_segmentation(entry, frame, labels, mask, controls):
    image = entry["image"]
    settings = controls["settings"]

    st.markdown(
        summary_tiles(morphometry.summarise(frame, labels, settings), settings, entry["elapsed"]),
        unsafe_allow_html=True,
    )

    left, right = st.columns(2, gap="medium")
    with left:
        st.image(image.display, width=STRETCH)
        st.markdown(
            theme.caption(
                "Figure 1.",
                f"Network input, {image.shape[1]} × {image.shape[0]} px. "
                f"{image.bit_depth}-bit source decoded at its native depth, then "
                f"converted to 8 bits by {config.NORMALISATION_DESCRIPTIONS[image.mode].lower()}"
                + (
                    "."
                    if image.mode == "legacy_8bit"
                    else f" over [{image.window[0]:.0f}, {image.window[1]:.0f}]."
                ),
            ),
            unsafe_allow_html=True,
        )
    with right:
        st.image(compose_figure(image, labels, mask, frame, controls), width=STRETCH)
        st.markdown(
            theme.caption(
                "Figure 2.",
                f"{controls['overlay_style']} rendering of {len(frame):,} particles. "
                + ("Sand outlines mark edge-truncated particles. " if controls["overlay_style"] == "Outlines" else "")
                + f"Threshold p > {controls['threshold']:.2f}.",
            ),
            unsafe_allow_html=True,
        )

    with st.expander("Source intensity distribution"):
        centres, counts = imaging.intensity_histogram(image.raw, bins=160)
        low, high = image.window
        step = float(centres[1] - centres[0]) if len(centres) > 1 else 1.0

        # Counts are log-scaled. A reconstruction's fill constant can hold a
        # quarter of the pixels in one bin, which on a linear axis flattens the
        # entire sample distribution into the bottom few per cent of the plot.
        # symlog rather than log: it is logarithmic over the counts that matter
        # but is defined at zero, so empty bins still sit on the baseline
        # instead of being dropped. Drawn through vega_lite_chart because
        # st.bar_chart has no scale control; this also gives a real quantitative
        # axis instead of 160 rotated category labels.
        st.vega_lite_chart(
            pd.DataFrame(
                {
                    "bin_start": centres - step / 2,
                    "bin_end": centres + step / 2,
                    "Pixels": counts,
                }
            ),
            {
                "mark": {"type": "bar", "tooltip": True},
                "encoding": {
                    "x": {
                        "field": "bin_start",
                        "type": "quantitative",
                        "bin": {"binned": True, "step": step},
                        "title": "Source intensity",
                        "scale": {"zero": False},
                    },
                    "x2": {"field": "bin_end"},
                    "y": {
                        "field": "Pixels",
                        "type": "quantitative",
                        "title": "Pixels (log scale)",
                        "scale": {"type": "symlog"},
                    },
                },
            },
            width=STRETCH,
            height=240,
        )

        within_window = (centres >= low) & (centres <= high)
        inside = counts[within_window].sum() / max(counts.sum(), 1)
        fill = imaging.dominant_value(image.raw)
        st.markdown(
            theme.caption(
                "Figure 3.",
                f"Raw {image.bit_depth}-bit histogram over "
                f"[{image.original_range[0]:.0f}, {image.original_range[1]:.0f}], "
                "counts on a logarithmic scale. "
                + (
                    # Stated as an observation followed by its usual cause: the
                    # app can see that one exact value dominates, but it cannot
                    # verify what produced it.
                    f"The spike at {fill[0]:.0f} is a single exact value holding "
                    f"{100 * fill[1]:.0f} % of the frame, which is characteristic of "
                    "the constant fill outside a circular reconstruction field of "
                    "view rather than of sample signal. Discount it when judging "
                    "the distribution. "
                    if fill
                    else ""
                )
                + (
                    # The legacy conversion keeps the whole range by construction,
                    # so there is no window to compare the occupancy against; the
                    # dim result is what the model was trained on, not a fault.
                    "The legacy 8-bit conversion divides every value by 256, keeping "
                    "the whole source range. Reconstructions occupying a narrow "
                    "sub-range therefore look dim here — which is the distribution "
                    "these weights were trained on."
                    if image.mode == "legacy_8bit"
                    else f"The {config.NORMALISATION_DESCRIPTIONS[image.mode].lower()} maps "
                         f"[{low:.0f}, {high:.0f}] onto 0–255, covering "
                         f"{100 * inside:.1f} % of pixels; anything outside is clipped. "
                         "This changes the model input distribution relative to training."
                ),
            ),
            unsafe_allow_html=True,
        )

    with st.expander("Probability field and heat maps"):
        cols = st.columns(2, gap="medium")
        with cols[0]:
            st.image(visuals.probability_heatmap(entry["probability"], controls["colormap"]), width=STRETCH)
            st.markdown(theme.colorbar(0.0, 1.0, controls["colormap"]), unsafe_allow_html=True)
            st.markdown(
                theme.caption("Figure 4.", "Raw sigmoid output before thresholding. Diffuse mid-tones mark boundaries the model is unsure about."),
                unsafe_allow_html=True,
            )
        with cols[1]:
            column = st.selectbox("Colour particles by", PLOTTABLE, index=PLOTTABLE.index("circularity"),
                                  format_func=lambda k: morphometry.column_labels(settings)[k])
            painted, (low, high) = visuals.property_map(labels, frame, column, controls["colormap"])
            st.image(painted, width=STRETCH)
            st.markdown(theme.colorbar(low, high, controls["colormap"]), unsafe_allow_html=True)
            st.markdown(
                theme.caption("Figure 5.", f"Particles shaded by {morphometry.column_labels(settings)[column].lower()}."),
                unsafe_allow_html=True,
            )


def panel_morphometry(frame, settings):
    if frame.empty:
        st.markdown(
            theme.note(
                "No particles survived the current filters. Lower the probability threshold "
                "or the minimum area in the sidebar.",
                "warn",
            ),
            unsafe_allow_html=True,
        )
        return

    headers = morphometry.column_labels(settings)
    display = frame.rename(columns=headers)

    column_config = {}
    for key, _, unit, tooltip in config.DESCRIPTORS:
        label = headers[key]
        if key == "touches_border":
            column_config[label] = st.column_config.CheckboxColumn(label, help=tooltip)
        elif key == "holes":
            column_config[label] = st.column_config.NumberColumn(label, help=tooltip, format="%d")
        else:
            precision = "%.4f" if unit == "" else "%.2f"
            column_config[label] = st.column_config.NumberColumn(label, help=tooltip, format=precision)
    column_config["#"] = st.column_config.NumberColumn("#", help="Rank by area, largest first.", format="%d")
    column_config["Label"] = st.column_config.NumberColumn("Label", help="Connected-component identifier in the label image.", format="%d")

    st.dataframe(display, width=STRETCH, height=430, hide_index=True, column_config=column_config)

    st.markdown(theme.section("2.1", "Descriptive statistics"), unsafe_allow_html=True)
    numeric = frame.select_dtypes(include=[np.number]).drop(columns=["rank", "id"], errors="ignore")
    stats = numeric.describe().T[["count", "mean", "50%", "std", "min", "max"]]
    stats.columns = ["n", "Mean", "Median", "SD", "Min", "Max"]
    stats.index = [headers.get(i, i) for i in stats.index]
    st.dataframe(stats, width=STRETCH, column_config={c: st.column_config.NumberColumn(c, format="%.4g") for c in stats.columns})


def panel_distributions(frame, settings):
    if frame.empty:
        st.markdown(theme.note("Nothing to plot — no particles passed the filters.", "warn"), unsafe_allow_html=True)
        return

    headers = morphometry.column_labels(settings)

    top = st.columns([1, 1, 1])
    with top[0]:
        variable = st.selectbox("Distribution of", PLOTTABLE, index=PLOTTABLE.index("equivalent_diameter"),
                                format_func=lambda k: headers[k])
    with top[1]:
        bins = st.slider("Bins", 5, 80, 24, 1)
    with top[2]:
        log_x = st.toggle("Log-spaced bins", value=False,
                          help="Useful when the size distribution spans more than an order of magnitude.")

    values = pd.to_numeric(frame[variable], errors="coerce").dropna()
    if values.empty:
        st.markdown(theme.note("This descriptor has no finite values.", "warn"), unsafe_allow_html=True)
        return

    if log_x and (values > 0).all():
        edges = np.logspace(np.log10(values.min()), np.log10(values.max()), bins + 1)
    else:
        edges = np.linspace(values.min(), values.max(), bins + 1)

    counts, edges = np.histogram(values, bins=edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    axis = theme.chart_field(headers[variable])
    histogram = pd.DataFrame({axis: np.round(centres, 4), "Particles": counts})
    st.bar_chart(histogram, x=axis, y="Particles", height=320)

    quantiles = values.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    st.markdown(
        theme.tiles(
            [
                ("n", f"{len(values):,}", "", ""),
                ("Mean", theme.format_number(values.mean()), "", ""),
                ("D10", theme.format_number(quantiles[0.1]), "", "10th percentile"),
                ("D50", theme.format_number(quantiles[0.5]), "", "median"),
                ("D90", theme.format_number(quantiles[0.9]), "", "90th percentile"),
                ("Span", theme.format_number((quantiles[0.9] - quantiles[0.1]) / quantiles[0.5]) if quantiles[0.5] else "--", "", "(D90−D10)/D50"),
            ]
        ),
        unsafe_allow_html=True,
    )

    st.markdown(theme.section("3.1", "Descriptor correlation"), unsafe_allow_html=True)
    pair = st.columns(2)
    with pair[0]:
        x_var = st.selectbox("x axis", PLOTTABLE, index=PLOTTABLE.index("equivalent_diameter"),
                             format_func=lambda k: headers[k], key="scatter_x")
    with pair[1]:
        y_var = st.selectbox("y axis", PLOTTABLE, index=PLOTTABLE.index("circularity"),
                             format_func=lambda k: headers[k], key="scatter_y")

    x_axis, y_axis = theme.chart_field(headers[x_var]), theme.chart_field(headers[y_var])
    scatter = frame[[x_var, y_var]].dropna().rename(columns={x_var: x_axis, y_var: y_axis})
    st.scatter_chart(scatter, x=x_axis, y=y_axis, height=340)

    if len(scatter) > 2:
        r = np.corrcoef(scatter.iloc[:, 0], scatter.iloc[:, 1])[0, 1]
        st.markdown(
            theme.caption("Figure 6.", f"Pearson correlation r = {r:.3f} over {len(scatter):,} particles."),
            unsafe_allow_html=True,
        )


def panel_method(entries, controls, per_image, selected):
    settings = controls["settings"]
    devices = get_devices()

    st.markdown(theme.section("4.1", "Provenance"), unsafe_allow_html=True)
    weights = inference.resolve_model_path()
    contract = config.contract_for(weights)
    mode = controls["normalisation"]
    uses_percentiles = mode in ("percentile", "clahe")
    st.markdown(
        theme.key_values(
            [
                ("Analysed at", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")),
                ("Application", f"batseg {batseg.__version__}"),
                ("Architecture", contract.architecture),
                ("Weights file", weights.name),
                ("Weights size", f"{weights.stat().st_size / 1e6:.1f} MB" if weights.exists() else "missing"),
                ("Framework", f"TensorFlow {devices['tensorflow']}"),
                ("Accelerator", f"{devices['accelerator']} ({', '.join(devices['devices'])})"),
                # The four preprocessing stages, kept apart so a reader can see
                # what happened to the pixels rather than infer it from a mode.
                ("1. Source decoding", f"{imaging.DECODER_FLAG} — native bit depth preserved"),
                ("2. Intensity conversion", config.NORMALISATION_DESCRIPTIONS[mode]),
                ("Contrast percentiles",
                 f"{controls['low_pct']:.1f} – {controls['high_pct']:.1f}" if uses_percentiles
                 else "not applicable to this mode"),
                ("3. Network preprocessing", "ImageNet standardisation (torch mode), EfficientNet-B0 encoder"),
                ("4. Padding", f"reflect to ≥{contract.min_input_size} px and a multiple of "
                               f"{contract.size_divisor} px; cropped from the prediction before analysis"),
                ("Recommended for these weights", contract.recommended_preprocessing),
                ("Probability threshold", f"{controls['threshold']:.2f}"),
                ("Flip-averaged inference", "yes" if controls["tta"] else "no"),
                ("Tiled inference", f"{controls['tile_size']} px" if controls["tile_size"] else "no"),
                ("Minimum area", f"{settings.min_area_px} px"),
                ("Connectivity", "8-connected" if settings.connectivity == 2 else "4-connected"),
                ("Holes filled", "yes" if settings.fill_holes else "no"),
                ("Edge particles excluded", "yes" if settings.exclude_border else "no"),
                ("Watershed separation", "yes" if settings.separate_touching else "no"),
                ("Voxel size", f"{settings.pixel_size_um:g} µm/px" if settings.calibrated else "uncalibrated (pixels)"),
            ]
        ),
        unsafe_allow_html=True,
    )

    if mode != contract.recommended_preprocessing:
        st.markdown(
            theme.note(
                f"These weights declare <b>{escape(contract.recommended_preprocessing)}</b> as "
                "their recommended intensity conversion, and this run used "
                f"<b>{escape(mode)}</b>. That is a supported choice, but it changes the "
                "model input distribution: validate it before reporting, and do not "
                "combine these results with results from another mode.",
                "warn",
            ),
            unsafe_allow_html=True,
        )

    st.markdown(theme.section("4.2", "Per-slice summary"), unsafe_allow_html=True)
    st.dataframe(per_image, width=STRETCH, hide_index=True)

    st.markdown(theme.section("4.3", "Export"), unsafe_allow_html=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    # The mode travels with the particle table: a pooled CSV that has lost track
    # of how its input was transformed cannot be checked or reproduced later.
    combined = pd.concat(
        [f.assign(source=image.name, preprocessing=image.mode) for image, f, _, _ in entries],
        ignore_index=True,
    ) if entries else pd.DataFrame()
    if not combined.empty:
        lead = ["source", "preprocessing"]
        combined = combined[lead + [c for c in combined.columns if c not in lead]]
        combined = combined.rename(columns=morphometry.column_labels(settings))

    row = st.columns(5)
    with row[0]:
        st.download_button(
            "Particle table (CSV)",
            combined.to_csv(index=False).encode("utf-8"),
            file_name=f"particles-{stamp}.csv",
            mime="text/csv",
            width=STRETCH,
            disabled=combined.empty,
        )
    with row[1]:
        st.download_button(
            "Slice summary (CSV)",
            per_image.to_csv(index=False).encode("utf-8"),
            file_name=f"summary-{stamp}.csv",
            mime="text/csv",
            width=STRETCH,
        )
    with row[2]:
        image, _, _, mask = entries[selected]
        st.download_button(
            f"Binary mask (PNG) — {image.name}",
            visuals.to_png_bytes(mask),
            file_name=f"mask-{os.path.splitext(image.name)[0]}-{stamp}.png",
            mime="image/png",
            width=STRETCH,
        )
    with row[3]:
        st.download_button(
            "Method (Markdown)",
            build_method_text(controls, devices, per_image).encode("utf-8"),
            file_name=f"method-{stamp}.md",
            mime="text/markdown",
            width=STRETCH,
        )
    with row[4]:
        metadata = provenance.run_metadata(
            [image for image, _, _, _ in entries],
            controls,
            settings,
            contract=contract,
            devices=devices,
            application=f"batseg {batseg.__version__}",
            generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        )
        st.download_button(
            "Run metadata (JSON)",
            json.dumps(metadata, indent=2, default=str).encode("utf-8"),
            file_name=f"run-metadata-{stamp}.json",
            mime="application/json",
            width=STRETCH,
        )


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavoured Markdown table.

    Hand-rolled so the export does not pull in ``tabulate`` (which
    ``DataFrame.to_markdown`` requires and which is not a dependency here).
    """
    columns = [str(c) for c in frame.columns]
    rows = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for record in frame.itertuples(index=False):
        cells = ["" if pd.isna(v) else f"{v:g}" if isinstance(v, float) else str(v) for v in record]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def build_method_text(controls, devices, per_image, contract=None) -> str:
    settings = controls["settings"]
    contract = contract or config.contract_for(inference.resolve_model_path())
    units = "micrometres" if settings.calibrated else "pixels"
    return f"""# Segmentation and morphometry method

Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} by
Battery XCT Particle Analyser (batseg {batseg.__version__}).

## Preprocessing

{provenance.method_sentences(
    controls['normalisation'], contract, controls['low_pct'], controls['high_pct'],
)}

## Segmentation

Slices were segmented with a U-Net using an EfficientNet-B0 encoder and a
single-channel sigmoid output ({contract.weights}).
{'Predictions were averaged over horizontal, vertical and 180-degree flips.' if controls['tta'] else ''}
{f"Inference was tiled into overlapping {controls['tile_size']} px windows and feathered together." if controls['tile_size'] else ''}
Particle probability was thresholded at p > {controls['threshold']:.2f}.

## Morphometry

Connected components were labelled with {'8' if settings.connectivity == 2 else '4'}-connectivity.
{'Interior holes were filled before measurement. ' if settings.fill_holes else ''}
{'Contacting particles were separated by a watershed on the Euclidean distance transform '
 f'(sigma = {settings.separation_sigma} px, minimum seed spacing = {settings.separation_min_distance} px). ' if settings.separate_touching else ''}
Regions smaller than {settings.min_area_px} px were discarded.
{'Particles touching the field of view were excluded. ' if settings.exclude_border else 'Particles touching the field of view were retained and flagged. '}
Descriptors were computed with scikit-image regionprops. Perimeters are Crofton
estimates. Eccentricity is sqrt(1 - (b/a)^2) of the ellipse with the same second
moments; circularity is 4*pi*A/P^2; solidity is area / convex-hull area;
convexity is convex-hull perimeter / perimeter. Orientation is the major-axis
angle from the horizontal in [0, 180) degrees. All lengths are reported in {units}
{f'at {settings.pixel_size_um:g} um/px.' if settings.calibrated else '(uncalibrated).'}

## Environment

TensorFlow {devices['tensorflow']} on {devices['accelerator']} ({', '.join(devices['devices'])}).

## Slices analysed

{markdown_table(per_image)}
"""


# ==========================================================================
# Main
# ==========================================================================
def main():
    theme.inject(st)
    controls = sidebar_controls()

    try:
        get_model()
        devices = get_devices()
        model_state = ("Model", "U-Net · EfficientNet-B0", "on")
        accel_state = ("Compute", f"{devices['accelerator']} · TF {devices['tensorflow']}",
                       "on" if devices["accelerator"] == "GPU" else "idle")
        model_error = None
    except inference.ModelLoadError as exc:
        model_state = ("Model", "unavailable", "warn")
        accel_state = ("Compute", "—", "warn")
        model_error = str(exc)

    calibration = f"{controls['pixel_size']:g} µm/px" if controls["pixel_size"] > 0 else "uncalibrated"

    st.markdown(
        theme.masthead(
            title="Battery XCT Particle Analyser",
            eyebrow="Nano-computed tomography · electrode microstructure",
            subtitle=(
                "Segments active-material particles in X-ray tomography slices with a "
                "U-Net and reports calibrated size, shape and orientation statistics for "
                "every particle in the field of view."
            ),
            status=[
                model_state,
                accel_state,
                ("Calibration", calibration, ""),
                ("Threshold", f"p > {controls['threshold']:.2f}", ""),
            ],
        ),
        unsafe_allow_html=True,
    )

    if model_error:
        st.markdown(
            theme.note(f"<b>The segmentation model could not be loaded.</b><br><br>"
                       f"<code>{escape(model_error)}</code>", "alert"),
            unsafe_allow_html=True,
        )
        st.stop()

    # ---------------- Upload ----------------
    st.markdown(theme.section("1", "Specimen input", "PNG · TIFF · JPEG · 8- or 16-bit"), unsafe_allow_html=True)

    with st.form("intake", border=False):
        files = st.file_uploader(
            "Tomography slices",
            type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
            accept_multiple_files=True,
            help="Upload one slice or a whole stack. Every slice is segmented with identical settings.",
        )
        submitted = st.form_submit_button("Run segmentation", type="primary")

    if submitted:
        if not files:
            st.markdown(theme.note("Select at least one image before running.", "warn"), unsafe_allow_html=True)
        else:
            st.session_state["results"] = run_inference(files, controls)
            st.session_state["run_controls"] = {
                "normalisation": controls["normalisation"],
                "low_pct": controls["low_pct"],
                "high_pct": controls["high_pct"],
                "tta": controls["tta"],
                "tile_size": controls["tile_size"],
            }

    for name, reason in st.session_state.get("failures", []):
        st.markdown(
            theme.note(f"<b>{escape(name)}</b> was skipped — {escape(reason)}", "warn"),
            unsafe_allow_html=True,
        )

    results = st.session_state.get("results")
    if not results:
        st.markdown(
            theme.note(
                "Upload one or more tomography slices and press <b>Run segmentation</b>. "
                "Sidebar settings that affect labelling — threshold, minimum area, hole "
                "filling, watershed separation, calibration — are re-applied instantly to "
                "the stored prediction, so only intensity conversion and inference "
                "options require a new run."
            ),
            unsafe_allow_html=True,
        )
        return

    stale = st.session_state.get("run_controls", {})
    changed = [
        label
        for label, key in [
            ("intensity conversion", "normalisation"),
            ("contrast percentiles", "low_pct"),
            ("contrast percentiles", "high_pct"),
            ("flip-averaged inference", "tta"),
            ("tiled inference", "tile_size"),
        ]
        if stale.get(key) != controls[key]
    ]
    if changed:
        st.markdown(
            theme.note(
                "The displayed prediction was computed with different "
                f"<b>{', '.join(sorted(set(changed)))}</b> settings. Press "
                "<b>Run segmentation</b> to recompute.",
                "warn",
            ),
            unsafe_allow_html=True,
        )

    # ---------------- Derive ----------------
    settings = controls["settings"]
    key = settings_to_key(settings)
    derived = []
    for entry in results:
        frame, labels, mask = derive_particles(entry["probability"], controls["threshold"], key)
        derived.append((entry, frame, labels, mask))

    rows = []
    for entry, frame, labels, _ in derived:
        stats = morphometry.summarise(frame, labels, settings)
        rows.append(
            {
                "Slice": entry["image"].name,
                "Width (px)": entry["image"].shape[1],
                "Height (px)": entry["image"].shape[0],
                "Bit depth": entry["image"].bit_depth,
                # Batch provenance: every row states the conversion it went
                # through, so a summary from two runs cannot be silently pooled.
                "Preprocessing": entry["image"].mode,
                "Particles": stats["count"],
                "Area fraction (%)": round(100 * stats["area_fraction"], 3),
                f"Median D_eq ({settings.length_unit})": round(stats["median_diameter"], 4)
                if stats["count"]
                else np.nan,
                "Edge particles (%)": round(100 * stats["border_fraction"], 1),
                "Inference (s)": round(entry["elapsed"], 2),
            }
        )
    per_image = pd.DataFrame(rows)

    # ---------------- Present ----------------
    st.markdown(
        theme.section("2", "Results", f"{len(derived)} slice{'s' if len(derived) != 1 else ''} analysed"),
        unsafe_allow_html=True,
    )

    names = [entry["image"].name for entry, *_ in derived]
    if len(derived) > 1:
        chosen = st.selectbox("Slice", names, help="Figures show one slice; tables can be pooled across the stack.")
        index = names.index(chosen)
    else:
        index = 0

    entry, frame, labels, mask = derived[index]

    tabs = st.tabs(["Segmentation", "Morphometry", "Distributions", "Method & export"])
    with tabs[0]:
        panel_segmentation(entry, frame, labels, mask, controls)
    with tabs[1]:
        pooled = False
        if len(derived) > 1:
            pooled = st.toggle("Pool all slices", value=False,
                               help="Combine every analysed slice into one table and one set of statistics.")
        table = (
            pd.concat([f.assign(source=e["image"].name) for e, f, _, _ in derived], ignore_index=True)
            if pooled else frame
        )
        panel_morphometry(table, settings)
    with tabs[2]:
        pooled_dist = False
        if len(derived) > 1:
            pooled_dist = st.toggle("Pool all slices", value=True, key="pool_dist")
        table = (
            pd.concat([f for _, f, _, _ in derived], ignore_index=True) if pooled_dist else frame
        )
        panel_distributions(table, settings)
    with tabs[3]:
        panel_method(
            [(e["image"], f, l, m) for e, f, l, m in derived],
            controls,
            per_image,
            index,
        )


if __name__ == "__main__":
    main()
