"""The Streamlit theme file must be valid, or it is silently ignored.

Streamlit validates ``.streamlit/config.toml`` at runtime and falls back to its
own defaults on a bad value -- it logs an error to the terminal and carries on.
That is easy to miss, so the constraints are asserted here instead.
"""

from __future__ import annotations

import tomllib

import pytest

from batseg import config

CONFIG_PATH = config.PROJECT_ROOT / ".streamlit" / "config.toml"

#: Streamlit rejects these outright unless they hold exactly ten colours
#: (streamlit/runtime/app_session.py, required_length=10).
EXACT_TEN = ("chartSequentialColors", "chartDivergingColors")


@pytest.fixture(scope="module")
def theme() -> dict:
    assert CONFIG_PATH.exists(), "the app ships its own theme; it must be tracked"
    with CONFIG_PATH.open("rb") as handle:
        return tomllib.load(handle)["theme"]


def test_config_is_valid_toml(theme):
    assert theme, "[theme] section should not be empty"


@pytest.mark.parametrize("key", EXACT_TEN)
def test_chart_colour_lists_have_exactly_ten_entries(theme, key):
    if key not in theme:
        pytest.skip(f"{key} not configured")
    assert len(theme[key]) == 10, (
        f"Streamlit requires exactly 10 colours for {key}; got {len(theme[key])}. "
        "Any other count is discarded and the built-in palette is used instead."
    )


def test_every_colour_is_a_six_digit_hex(theme):
    for key, value in theme.items():
        values = value if isinstance(value, list) else [value]
        for entry in values:
            if isinstance(entry, str) and entry.startswith("#"):
                assert len(entry) == 7, f"{key}: {entry!r} should be #RRGGBB"
                int(entry[1:], 16)  # raises if not hex


def test_sequential_ramp_matches_the_in_app_colormap(theme):
    """The Streamlit charts and the app's heat maps must share one ramp."""
    import numpy as np
    from matplotlib.colors import to_hex

    from batseg.visuals import BRAND_COLORMAP

    expected = [to_hex(BRAND_COLORMAP(v)).upper() for v in np.linspace(0, 1, 10)]
    assert [c.upper() for c in theme["chartSequentialColors"]] == expected


def test_sequential_ramp_descends_monotonically_in_luminance(theme):
    """A sequential map has to encode magnitude, including in greyscale."""

    def luminance(hex_colour: str) -> float:
        channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    values = [luminance(c) for c in theme["chartSequentialColors"]]
    assert all(a > b for a, b in zip(values, values[1:])), (
        f"luminance must fall monotonically, got {[round(v, 3) for v in values]}"
    )


def test_dark_theme_is_defined(theme):
    assert "dark" in theme, "both light and dark themes should ship"
    for key in ("backgroundColor", "textColor", "primaryColor"):
        assert key in theme["dark"]


def test_upload_limit_covers_a_large_tomography_slice(theme):
    with CONFIG_PATH.open("rb") as handle:
        settings = tomllib.load(handle)
    assert settings["server"]["maxUploadSize"] >= 200
