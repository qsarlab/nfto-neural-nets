"""Project-wide constants: paths, model contract, analysis defaults, palette."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
ASSETS_DIR = PROJECT_ROOT / "assets"

#: Default weights file, shared with the reproduction scripts in the repository's
#: ``models/`` directory. Override with the ``BATSEG_MODEL`` environment variable.
DEFAULT_MODEL_PATH = PROJECT_ROOT.parent / "models" / "best_battery_unet_1.keras"

# --------------------------------------------------------------------------
# Model contract
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelContract:
    """What a given weights file expects at its input.

    Every field describes a property of the *trained network*, not a user
    preference, so it belongs with the weights rather than in the interface.
    ``recommended_preprocessing`` in particular: a set of weights can only be
    trusted on images transformed the way its training data was, so the
    recommendation travels with the file and a future model is free to declare
    a different one.
    """

    weights: str
    architecture: str = "U-Net, EfficientNet-B0 encoder, sigmoid output"

    #: The network is fully convolutional, so any spatial size is accepted as
    #: long as it is divisible by 2**5 = 32 -- otherwise the decoder's skip
    #: connections cannot be concatenated.
    size_divisor: int = 32

    #: Smallest side length fed to the network. The model was trained on
    #: 512x512 crops; anything much smaller degrades receptive-field context.
    min_input_size: int = 512

    #: ImageNet statistics used by ``segmentation_models``'s ``efficientnetb0``
    #: preprocessing ("torch" mode: scale to [0, 1], standardise per channel).
    #: Inlining them removes the ``segmentation_models`` / ``keras_applications``
    #: dependency chain, which is unmaintained and fragile under Keras 3.
    imagenet_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    #: Key into :data:`NORMALISATION_MODES`. The intensity conversion the
    #: weights were trained under, and therefore the one to use in production.
    recommended_preprocessing: str = "legacy_8bit"


#: Known weights files, keyed by file name.
MODEL_CONTRACTS: dict[str, ModelContract] = {
    "best_battery_unet_1.keras": ModelContract(
        weights="best_battery_unet_1.keras",
        # Trained through cv2.IMREAD_COLOR, which narrows 16-bit input with a
        # plain right shift (v >> 8). A separate training run on 16-bit-aware
        # preprocessing did not improve on these weights.
        recommended_preprocessing="legacy_8bit",
    ),
}

#: Used for weights this build has never seen. Deliberately conservative: it
#: assumes the same input geometry and the legacy conversion rather than
#: silently applying a transformation the unknown model may not expect.
FALLBACK_CONTRACT = ModelContract(weights="<unknown>")


def contract_for(weights) -> ModelContract:
    """Return the :class:`ModelContract` for a weights path or file name."""
    return MODEL_CONTRACTS.get(Path(weights).name, FALLBACK_CONTRACT)


#: The contract for :data:`DEFAULT_MODEL_PATH`.
MODEL_CONTRACT = contract_for(DEFAULT_MODEL_PATH)

# Module-level aliases, kept because inference.py and the tests import them
# directly. They are derived from the contract, not restated.
SIZE_DIVISOR = MODEL_CONTRACT.size_divisor
MIN_INPUT_SIZE = MODEL_CONTRACT.min_input_size
IMAGENET_MEAN = MODEL_CONTRACT.imagenet_mean
IMAGENET_STD = MODEL_CONTRACT.imagenet_std

# --------------------------------------------------------------------------
# Analysis defaults
# --------------------------------------------------------------------------
DEFAULT_THRESHOLD = 0.50
DEFAULT_MIN_AREA_PX = 10
DEFAULT_LOW_PERCENTILE = 0.1
DEFAULT_HIGH_PERCENTILE = 99.9
DEFAULT_PIXEL_SIZE_UM = 0.0  # 0 => report in pixels only

#: Intensity conversion strategies offered in the UI, keyed by mode.
#:
#: 16-bit nano-XCT reconstructions occupy a narrow, offset sub-range of the
#: available dynamic range (the sample stacks here span ~13 000-29 700 of
#: 65 535), so how that range is mapped to 8 bits changes the prediction.
#:
#: ``legacy_8bit`` is the plain right shift (v >> 8) that ``cv2.IMREAD_COLOR``
#: applied implicitly in the previous pipeline. The previous pipeline performed
#: that conversion silently; this transformation matches the preprocessing used
#: to train the current weights and remains the recommended default for them.
#: Bit-depth-aware decoding is retained so that preprocessing is explicit and
#: user-selectable. Alternative normalisation modes may improve results for some
#: image distributions, but they require separate validation.
#:
#: For reference, all four modes scored against a 100-slice reference set at
#: threshold 0.50. That set is not redistributed; ``sample_data/`` ships a
#: 20-pair demonstration subset, so ``scripts/validate.py`` will not reproduce
#: these exact numbers. See docs/preprocessing_validation.md.
#:
#:     mode         Dice    mean IoU  median IoU  worst IoU
#:     legacy_8bit  0.927     0.866     0.867       0.763
#:     minmax       0.936     0.882     0.915       0.635
#:     percentile   0.927     0.867     0.895       0.605      (0.1-99.9)
#:     clahe        0.847     0.736     0.746       0.545
#:
#: Read that table as a comparison of *modes at fixed weights*, not as a choice
#: of production default. The mean difference between the top two is +0.016 IoU
#: and a paired t-test does not reach significance (p = 0.10); min-max is also
#: the least robust in the tail, because a single extreme voxel rescales the
#: whole slice. The default is set by the model contract instead -- see
#: :class:`ModelContract` and the README's model-performance section.
#:
#: Labels are kept short deliberately -- the sidebar select box is ~230 px wide
#: and truncates anything longer. The full wording lives in the sidebar tooltip
#: and in the exported provenance.
NORMALISATION_MODES = {
    "legacy_8bit": "Legacy 8-bit (recommended)",
    "minmax": "Full-range min-max",
    "percentile": "Percentile window",
    "clahe": "CLAHE",
}

#: Longer descriptions, used in provenance and exports where width is not a
#: constraint. Keyed the same as :data:`NORMALISATION_MODES`.
NORMALISATION_DESCRIPTIONS = {
    "legacy_8bit": "Legacy 8-bit - recommended for the current model",
    "minmax": "Full-range min-max stretch",
    "percentile": "Percentile window",
    "clahe": "Percentile window followed by CLAHE",
}

#: Follows the model contract rather than being an independent UI preference.
DEFAULT_NORMALISATION = MODEL_CONTRACT.recommended_preprocessing

#: Morphometric columns, in display order, with units and tooltips.
#: ``unit`` is one of: "", "px", "px2", "deg" -- the length/area ones are
#: rewritten to um / um^2 when a pixel size is supplied.
DESCRIPTORS = [
    ("area", "Area", "px2", "Number of pixels in the particle, interior holes filled."),
    ("equivalent_diameter", "Eq. diameter", "px", "Diameter of the disc with the same area."),
    ("perimeter", "Perimeter", "px", "Crofton perimeter estimate (less biased than chain-code length)."),
    ("major_axis", "Major axis", "px", "Major axis of the ellipse with the same second moments."),
    ("minor_axis", "Minor axis", "px", "Minor axis of the ellipse with the same second moments."),
    ("feret_max", "Feret max", "px", "Maximum caliper diameter."),
    ("aspect_ratio", "Aspect ratio", "", "Major axis / minor axis (>= 1, rotation invariant)."),
    ("eccentricity", "Eccentricity", "", "sqrt(1 - (b/a)^2); 0 = circle, ->1 = elongated."),
    ("circularity", "Circularity", "", "4*pi*A/P^2; 1 = perfect disc, lower = rough or elongated."),
    ("solidity", "Solidity", "", "Area / convex-hull area; < 1 indicates concavities."),
    ("convexity", "Convexity", "", "Convex-hull perimeter / perimeter; < 1 indicates a rough outline."),
    ("extent", "Extent", "", "Area / bounding-box area."),
    ("orientation", "Orientation", "deg", "Major-axis angle from the horizontal, in [0, 180)."),
    ("holes", "Holes", "", "Number of enclosed holes (1 - Euler number)."),
    ("centroid_x", "Centroid x", "px", "Centroid column coordinate in the original image."),
    ("centroid_y", "Centroid y", "px", "Centroid row coordinate in the original image."),
    ("touches_border", "Edge", "", "True if the particle touches the field of view and is therefore truncated."),
]

# --------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------
#: Source palette supplied for the project.
PALETTE = {
    "steel": "#81A6C6",
    "sky": "#AACDDC",
    "cream": "#F3E3D0",
    "sand": "#D2C4B4",
}

#: Overlay / annotation colours (RGB, 0-255), derived from the palette so that
#: rendered figures match the interface.
OVERLAY_RGB = (129, 166, 198)      # steel   - mask fill
OUTLINE_RGB = (243, 227, 208)      # cream   - particle outlines on dark imagery
LABEL_RGB = (22, 32, 42)           # ink     - numeric labels
BORDER_FLAG_RGB = (210, 196, 180)  # sand    - truncated (edge) particles
