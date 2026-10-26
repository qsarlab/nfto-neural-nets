"""The preprocessing recommendation belongs to the weights, not the interface.

``best_battery_unet_1.keras`` was trained on images that went through OpenCV's
``IMREAD_COLOR`` path, i.e. a plain 16-bit-to-8-bit right shift. These tests pin
that recommendation to the model contract and check that the choice is carried
through into provenance, so a result can always be traced back to the
transformation that produced it.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from batseg import config, imaging, morphometry, provenance


def encode(array: np.ndarray, suffix: str = ".png") -> bytes:
    ok, buffer = cv2.imencode(suffix, array)
    assert ok
    return buffer.tobytes()


# --------------------------------------------------------------------------
# Contract
# --------------------------------------------------------------------------
def test_the_default_preprocessing_mode_is_legacy_8bit():
    assert config.DEFAULT_NORMALISATION == "legacy_8bit"
    assert config.DEFAULT_NORMALISATION in config.NORMALISATION_MODES


def test_the_default_follows_the_model_contract_rather_than_a_ui_preference():
    assert config.DEFAULT_NORMALISATION == config.MODEL_CONTRACT.recommended_preprocessing


def test_the_current_weights_declare_the_legacy_conversion():
    contract = config.contract_for("best_battery_unet_1.keras")

    assert contract.weights == "best_battery_unet_1.keras"
    assert contract.recommended_preprocessing == "legacy_8bit"


def test_the_contract_is_resolved_from_a_full_path_too():
    assert config.contract_for(config.DEFAULT_MODEL_PATH) is config.MODEL_CONTRACT


def test_a_future_model_can_declare_a_different_recommendation():
    """The point of the registry: the next set of weights is not stuck with this one."""
    future = config.ModelContract(
        weights="battery_unet_16bit.keras",
        recommended_preprocessing="minmax",
    )

    assert future.recommended_preprocessing == "minmax"
    assert future.recommended_preprocessing != config.MODEL_CONTRACT.recommended_preprocessing
    # ...and it still inherits the input geometry it did not need to restate.
    assert future.size_divisor == config.SIZE_DIVISOR
    assert future.min_input_size == config.MIN_INPUT_SIZE


def test_unknown_weights_fall_back_conservatively():
    contract = config.contract_for("something_nobody_has_seen.keras")

    assert contract.recommended_preprocessing == "legacy_8bit"


def test_every_recommendation_names_a_real_mode():
    for contract in [*config.MODEL_CONTRACTS.values(), config.FALLBACK_CONTRACT]:
        assert contract.recommended_preprocessing in config.NORMALISATION_MODES


def test_the_alternative_modes_are_still_offered():
    """Kept deliberately: other acquisition conditions may need them."""
    assert set(config.NORMALISATION_MODES) == {"legacy_8bit", "minmax", "percentile", "clahe"}
    # The recommended one is listed first, so it is the visible default.
    assert list(config.NORMALISATION_MODES)[0] == "legacy_8bit"
    assert set(config.NORMALISATION_DESCRIPTIONS) == set(config.NORMALISATION_MODES)


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------
def test_preprocessing_record_names_all_four_stages():
    record = provenance.preprocessing_record("legacy_8bit")

    assert record["source_decoding"] == "cv2.IMREAD_UNCHANGED"
    assert record["intensity_conversion"] == "legacy_8bit"
    assert "ImageNet" in record["network_preprocessing"]
    assert "cropped" in record["padding"]
    assert record["matches_recommendation"] is True
    # Percentiles are meaningless for this mode and must not be implied.
    assert record["contrast_percentiles"] is None


def test_preprocessing_record_flags_a_departure_from_the_recommendation():
    record = provenance.preprocessing_record("percentile", low_percentile=0.1, high_percentile=99.9)

    assert record["intensity_conversion"] == "percentile"
    assert record["recommended_preprocessing"] == "legacy_8bit"
    assert record["matches_recommendation"] is False
    assert record["contrast_percentiles"] == [0.1, 99.9]


@pytest.mark.parametrize("mode", list(config.NORMALISATION_MODES))
def test_method_sentences_describe_the_four_stages_for_every_mode(mode):
    text = provenance.method_sentences(mode, low_percentile=0.1, high_percentile=99.9)

    assert "cv2.IMREAD_UNCHANGED" in text          # 1. decoding
    assert "converted to 8 bits" in text           # 2. intensity conversion
    assert "ImageNet channel statistics" in text   # 3. EfficientNet preprocessing
    assert "reflect-padded" in text and "cropped" in text  # 4. padding and crop


def test_the_default_method_text_states_native_decoding_then_the_legacy_shift():
    text = provenance.method_sentences("legacy_8bit")

    assert "native bit depth" in text
    assert "16-bit sources were read as 16-bit" in text
    assert "v >> 8" in text
    assert "the conversion the trained model expects" in text
    # It must not claim a stretch it did not perform.
    assert "min-max" not in text.lower()


def test_method_text_warns_when_an_alternative_mode_was_used():
    text = provenance.method_sentences("minmax")

    assert "these weights were trained with the 'legacy_8bit' conversion" in text
    assert "changes the model input distribution" in text


def test_run_metadata_carries_the_selected_mode_and_serialises():
    source = np.linspace(13000, 29700, 64 * 64, dtype=np.uint16).reshape(64, 64)
    image = imaging.load(encode(source), "slice_0001.png", mode="legacy_8bit")

    controls = {
        "normalisation": "legacy_8bit",
        "low_pct": 0.1,
        "high_pct": 99.9,
        "threshold": 0.5,
        "tta": False,
        "tile_size": None,
    }
    metadata = provenance.run_metadata([image], controls, morphometry.AnalysisSettings())

    assert metadata["preprocessing"]["intensity_conversion"] == "legacy_8bit"
    assert metadata["model"]["recommended_preprocessing"] == "legacy_8bit"
    assert metadata["slices"][0]["normalisation"] == "legacy_8bit"
    assert metadata["slices"][0]["decoding"] == "cv2.IMREAD_UNCHANGED"
    assert metadata["slices"][0]["source_bit_depth"] == 16

    # It is an export, so it has to survive json.dumps without a custom encoder.
    assert json.loads(json.dumps(metadata))["preprocessing"]["intensity_conversion"] == "legacy_8bit"
