"""Machine- and human-readable records of how a result was produced.

Preprocessing is described here as four separate stages, because collapsing
them into one line is what let the previous version of this app claim it had
fixed something it had actually changed:

1. **source decoding** -- how the file was read off disk, and at what bit depth;
2. **intensity conversion** -- how those values were mapped onto 0-255;
3. **network preprocessing** -- the EfficientNet/ImageNet standardisation;
4. **padding and cropping** -- reflect padding to a valid input size, and its
   removal from the probability map *before* anything is thresholded or
   measured.

Everything in this module is a pure function of its arguments, with no
Streamlit or filesystem involvement, so the exported wording is testable.
"""

from __future__ import annotations

from typing import Any

from . import config, imaging

#: Wording for stages 3 and 4, which no user setting can change.
NETWORK_PREPROCESSING = (
    "ImageNet standardisation, torch mode: scaled to [0, 1] then standardised "
    f"per channel with mean {config.IMAGENET_MEAN}, s.d. {config.IMAGENET_STD}"
)


def padding_description(contract: config.ModelContract | None = None) -> str:
    """Stage 4, phrased so the crop is not optional-sounding."""
    contract = contract or config.MODEL_CONTRACT
    return (
        f"reflect-padded to at least {contract.min_input_size} px and to a "
        f"multiple of {contract.size_divisor} px; the padding is cropped from "
        "the probability map before thresholding and measurement"
    )


def preprocessing_record(
    mode: str,
    contract: config.ModelContract | None = None,
    low_percentile: float | None = None,
    high_percentile: float | None = None,
) -> dict[str, Any]:
    """The four preprocessing stages, plus how the mode relates to the model."""
    contract = contract or config.MODEL_CONTRACT
    uses_percentiles = mode in ("percentile", "clahe")
    return {
        "source_decoding": imaging.DECODER_FLAG,
        "intensity_conversion": mode,
        "intensity_conversion_label": config.NORMALISATION_MODES.get(mode, mode),
        "intensity_conversion_description": config.NORMALISATION_DESCRIPTIONS.get(mode, mode),
        "contrast_percentiles": (
            [low_percentile, high_percentile] if uses_percentiles else None
        ),
        "network_preprocessing": NETWORK_PREPROCESSING,
        "padding": padding_description(contract),
        "recommended_preprocessing": contract.recommended_preprocessing,
        "matches_recommendation": mode == contract.recommended_preprocessing,
    }


def method_sentences(
    mode: str,
    contract: config.ModelContract | None = None,
    low_percentile: float | None = None,
    high_percentile: float | None = None,
) -> str:
    """The preprocessing prose for the exported methods text.

    Stages are spelled out in order so a reader can tell what was done to the
    pixels, rather than inferring it from a single mode name.
    """
    contract = contract or config.MODEL_CONTRACT

    decoding = (
        "Slices were decoded at their native bit depth with "
        f"``{imaging.DECODER_FLAG}``, so 16-bit sources were read as 16-bit."
    )

    if mode == "legacy_8bit":
        conversion = (
            "Intensities were then converted to 8 bits with the legacy "
            "16-bit-to-8-bit transformation (an 8-bit right shift, v >> 8), "
            "which is the conversion the trained model expects."
        )
    elif mode == "minmax":
        conversion = (
            "Intensities were then converted to 8 bits by stretching each "
            "slice's full occupied range onto 0-255."
        )
    elif mode == "percentile":
        conversion = (
            "Intensities were then converted to 8 bits by mapping the "
            f"{low_percentile:.1f}-{high_percentile:.1f} intensity percentile "
            "window onto 0-255 and clipping the tails."
        )
    elif mode == "clahe":
        conversion = (
            "Intensities were then converted to 8 bits by mapping the "
            f"{low_percentile:.1f}-{high_percentile:.1f} intensity percentile "
            "window onto 0-255, followed by contrast-limited adaptive "
            "histogram equalisation."
        )
    else:  # pragma: no cover - normalise() rejects unknown modes upstream
        conversion = f"Intensities were then converted to 8 bits ({mode})."

    if mode != contract.recommended_preprocessing:
        conversion += (
            " Note that these weights were trained with the "
            f"'{contract.recommended_preprocessing}' conversion; this run used "
            "an alternative mode, which changes the model input distribution."
        )

    network = (
        "The 8-bit result was replicated to three channels and standardised "
        f"with the ImageNet channel statistics (mean {contract.imagenet_mean}, "
        f"s.d. {contract.imagenet_std}), the preprocessing used by the "
        "EfficientNet-B0 encoder during training."
    )

    padding = (
        f"Images were reflect-padded to at least {contract.min_input_size} px "
        f"and to a multiple of {contract.size_divisor} px so the "
        "encoder-decoder skip connections align; the padding was cropped from "
        "the probability map before it was thresholded, labelled or measured."
    )

    return " ".join([decoding, conversion, network, padding])


def run_metadata(
    images,
    controls: dict,
    settings,
    contract: config.ModelContract | None = None,
    devices: dict | None = None,
    application: str | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """A complete per-run record, ready for ``json.dumps``.

    ``images`` is an iterable of :class:`imaging.LoadedImage`; each contributes
    its own decoding and window record, because a per-slice window differs
    between slices under the adaptive modes.
    """
    contract = contract or config.MODEL_CONTRACT
    return {
        "generated_at": generated_at,
        "application": application,
        "model": {
            "weights": contract.weights,
            "architecture": contract.architecture,
            "size_divisor": contract.size_divisor,
            "min_input_size": contract.min_input_size,
            "recommended_preprocessing": contract.recommended_preprocessing,
        },
        "preprocessing": preprocessing_record(
            controls["normalisation"],
            contract,
            controls.get("low_pct"),
            controls.get("high_pct"),
        ),
        "inference": {
            "threshold": controls["threshold"],
            "flip_averaged": bool(controls["tta"]),
            "tile_size": controls["tile_size"],
        },
        "morphometry": settings.provenance(),
        "environment": devices or {},
        "slices": [image.provenance() for image in images],
    }
