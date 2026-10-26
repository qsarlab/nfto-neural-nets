"""Every sidebar control must explain itself.

These are scientific parameters, not preferences: a user who cannot tell what
"minimum seed spacing" does, or why a control is greyed out, cannot judge
whether the numbers coming out are trustworthy. So each widget carries a
tooltip, and any widget that can be disabled has to say what would enable it.

Parsed from the source rather than driven through Streamlit, so the check is
fast and needs neither a browser nor the model weights.
"""

from __future__ import annotations

import ast

import pytest

from batseg import config

APP = config.PROJECT_ROOT / "app.py"

#: Widgets that take user input and therefore need explaining. Layout and
#: output calls (markdown, caption, image, ...) are exempt.
INPUT_WIDGETS = {
    "number_input",
    "selectbox",
    "slider",
    "select_slider",
    "toggle",
    "checkbox",
    "radio",
    "text_input",
    "multiselect",
    "file_uploader",
    "color_picker",
    "date_input",
}


def _sidebar_widget_calls() -> list[ast.Call]:
    """Every `sb.<widget>(...)` call inside sidebar_controls()."""
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "sidebar_controls"
    )
    calls = []
    for node in ast.walk(function):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        target = node.func.value
        if isinstance(target, ast.Name) and target.id == "sb" and node.func.attr in INPUT_WIDGETS:
            calls.append(node)
    return calls


def _label_of(call: ast.Call) -> str:
    if call.args and isinstance(call.args[0], ast.Constant):
        return str(call.args[0].value)
    for keyword in call.keywords:
        if keyword.arg == "label" and isinstance(keyword.value, ast.Constant):
            return str(keyword.value.value)
    return "<dynamic>"


def _keywords(call: ast.Call) -> set[str]:
    return {k.arg for k in call.keywords if k.arg}


def test_the_sidebar_actually_has_controls():
    assert len(_sidebar_widget_calls()) >= 12


@pytest.mark.parametrize(
    "call", _sidebar_widget_calls(), ids=lambda c: _label_of(c)[:40]
)
def test_every_sidebar_control_has_a_tooltip(call):
    assert "help" in _keywords(call), (
        f"sidebar control {_label_of(call)!r} has no help= tooltip; these are "
        "analysis parameters and a user cannot judge the output without knowing "
        "what they do"
    )


@pytest.mark.parametrize(
    "call", _sidebar_widget_calls(), ids=lambda c: _label_of(c)[:40]
)
def test_tooltips_are_substantial(call):
    """A one-word tooltip is not an explanation."""
    text = next(
        (k.value.value for k in call.keywords
         if k.arg == "help" and isinstance(k.value, ast.Constant)),
        None,
    )
    if text is None:
        pytest.skip("tooltip is not a plain literal")
    assert len(text) >= 40, f"{_label_of(call)!r}: tooltip is too terse to help"


def test_disabled_controls_explain_what_would_enable_them():
    """Streamlit greys a disabled widget out and says nothing about why.

    Any control that can be disabled must therefore either say so in its
    tooltip or render a visible hint next to it.
    """
    source = APP.read_text(encoding="utf-8")
    for call in _sidebar_widget_calls():
        if "disabled" not in _keywords(call):
            continue
        label = _label_of(call)
        tooltip = next(
            (k.value.value for k in call.keywords
             if k.arg == "help" and isinstance(k.value, ast.Constant)),
            "",
        )
        explains = "needs" in tooltip.lower() or "requires" in tooltip.lower()
        assert explains, (
            f"{label!r} can be disabled but its tooltip never says what it needs"
        )

    # ...and the scale bar specifically renders a visible hint, because the
    # control it depends on lives in a different section of the sidebar.
    assert "Set **Voxel size** under Acquisition to enable this." in source


def test_no_control_uses_unexplained_jargon():
    """'Burn in' meant nothing to the first person who used this."""
    for call in _sidebar_widget_calls():
        label = _label_of(call).lower()
        assert "burn in" not in label, (
            f"{_label_of(call)!r} uses jargon; prefer plain wording"
        )


# --------------------------------------------------------------------------
# Settings that change the model input have to invalidate the prediction
# --------------------------------------------------------------------------
def _string_constants(name: str) -> set[str]:
    """Every string literal inside the named top-level function of app.py."""
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    return {
        node.value
        for node in ast.walk(function)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def test_changing_the_intensity_conversion_marks_the_prediction_stale():
    """Preprocessing runs before the network, so a stored map cannot be reused.

    main() keeps two hand-maintained lists: the settings snapshotted when
    inference ran, and the settings compared against it afterwards. A control
    missing from either one silently shows a prediction computed with different
    preprocessing, which is exactly the kind of mismatch this app exists to
    prevent. Parsed from the source so no Streamlit session is needed.
    """
    source = APP.read_text(encoding="utf-8")
    literals = _string_constants("main")

    assert "normalisation" in literals, (
        "the intensity conversion is not recorded in the run_controls snapshot, "
        "so a change to it cannot be detected"
    )
    # ...and the comparison actually reports it to the user.
    assert "intensity conversion" in literals
    assert "Press" in source and "Run segmentation</b> to recompute." in source


def test_the_tooltip_says_a_new_run_is_needed_and_modes_are_not_comparable():
    tooltip = next(
        k.value.value
        for call in _sidebar_widget_calls()
        if _label_of(call) == "Intensity conversion"
        for k in call.keywords
        if k.arg == "help" and isinstance(k.value, ast.Constant)
    )

    lowered = tooltip.lower()
    assert "trained using the legacy" in lowered
    assert "recommended and selected by default" in lowered
    assert "native bit depth" in lowered
    assert "run segmentation again" in lowered
    assert "should not be combined" in lowered
