"""The theme helpers emit raw HTML into the page, so escaping is load-bearing.

Uploaded file names reach several of these builders, and the page is rendered
with ``unsafe_allow_html=True``. Anything derived from user input must arrive
escaped.
"""

from __future__ import annotations

import re

import pytest

from batseg import theme

HOSTILE = '<script>alert("xss")</script>'


def test_stylesheet_is_present_and_defines_the_palette():
    css = theme.load_css()
    assert css, "assets/styles.css should ship with the app"
    for token in ("--bx-accent", "--bx-paper", "--bx-ink"):
        assert token in css
    # Both themes must be defined.
    assert 'data-theme="dark"' in css
    assert "prefers-color-scheme: dark" in css


def _rules(css: str) -> list[tuple[str, str]]:
    """Crudely split a stylesheet into (selector, declarations) pairs."""
    stripped = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    return re.findall(r"([^{}]+)\{([^{}]*)\}", stripped)


def test_no_selector_clobbers_the_material_icon_font():
    """Streamlit renders icons as Material Symbols *ligatures*.

    The span's text content is literally "keyboard_double_arrow_right" and the
    icon font substitutes a glyph for it. A broad selector such as
    ``[class*="st-"]`` also matches the emotion classes on those spans, and at
    equal specificity our later-injected stylesheet wins -- so the icon font is
    replaced and the raw name is rendered as text. This regressed once; keep it
    from regressing again.
    """
    css = theme.load_css()

    for selector, body in _rules(css):
        if "font-family" not in body:
            continue
        if "Material Symbols" in body:
            continue  # this is the rule that restores the icon font
        assert 'class*="st-' not in selector, (
            f"selector {selector.strip()!r} sets font-family and matches every "
            "Streamlit emotion class, including Material icon spans"
        )
        assert not re.search(r"(^|,)\s*\*\s*(,|$)", selector), (
            f"universal selector {selector.strip()!r} must not set font-family"
        )


def test_icon_font_is_explicitly_restored():
    css = theme.load_css()
    assert '"Material Symbols Rounded" !important' in css
    assert '[data-testid="stIconMaterial"]' in css


def test_bare_span_is_not_recoloured():
    """A blanket `span { color: ... }` also repaints icon glyphs."""
    for selector, body in _rules(theme.load_css()):
        if "color" in body:
            assert not re.search(r"(^|,)\s*span\s*$", selector.strip(), re.M), (
                f"selector {selector.strip()!r} recolours every span"
            )


def test_masthead_escapes_every_field():
    html = theme.masthead(
        title=HOSTILE, subtitle=HOSTILE, eyebrow=HOSTILE,
        status=[(HOSTILE, HOSTILE, "on")],
    )
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert 'class="bx-dot bx-dot--on"' in html


def test_section_and_tiles_escape_their_inputs():
    assert "<script>" not in theme.section("1", HOSTILE, HOSTILE)
    assert "<script>" not in theme.tiles([(HOSTILE, HOSTILE, HOSTILE, HOSTILE)])
    assert "<script>" not in theme.caption(HOSTILE, HOSTILE)
    assert "<script>" not in theme.key_values([(HOSTILE, HOSTILE)])
    assert "<script>" not in theme.panel_title(HOSTILE)


def test_status_dot_is_omitted_when_no_state_is_given():
    html = theme.masthead("t", "s", "e", [("Key", "Value", "")])
    assert "bx-dot" not in html
    assert "Value" in html


def test_note_passes_html_through_by_design():
    """`note` is the one builder that trusts its argument -- callers escape."""
    assert "<b>bold</b>" in theme.note("<b>bold</b>")
    assert "bx-note--warn" in theme.note("x", "warn")


def test_tiles_omit_empty_unit_and_footnote():
    html = theme.tiles([("Particles", "42", "", "")])
    assert "<small>" not in html
    assert "bx-tile__foot" not in html
    assert "42" in html


def test_colorbar_embeds_a_self_contained_image():
    html = theme.colorbar(0.0, 12.5, "Palette", unit="um")
    assert "data:image/png;base64," in html
    assert "12.5" in html and "um" in html
    assert "http" not in html, "the strip must be inlined, not fetched"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, "0"),
        (0.00123, "0.00123"),
        (1.2345, "1.23"),
        (12.345, "12.3"),
        (12345.6, "12,346"),
        (float("nan"), "--"),
        (None, "--"),
    ],
)
def test_number_formatting_scales_precision_with_magnitude(value, expected):
    assert theme.format_number(value) == expected


# --------------------------------------------------------------------------
# Vega-Lite field references
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Eq. diameter (px)", "Eq diameter (px)"),
        ("Eq. diameter (um)", "Eq diameter (um)"),
        ("Area (px2)", "Area (px2)"),          # already safe, left alone
        ("Orientation (deg)", "Orientation (deg)"),
        ("Range [0, 1]", "Range (0, 1)"),
    ],
)
def test_chart_field_strips_vega_accessors(label, expected):
    assert theme.chart_field(label) == expected


# --------------------------------------------------------------------------
# Colour contrast
# --------------------------------------------------------------------------
def _relative_luminance(hex_colour: str) -> float:
    """WCAG 2.1 relative luminance of an #RRGGBB colour."""
    raw = hex_colour.lstrip("#")
    channels = []
    for i in (0, 2, 4):
        c = int(raw[i:i + 2], 16) / 255
        channels.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = channels
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(foreground: str, background: str) -> float:
    dark, light = sorted((_relative_luminance(foreground), _relative_luminance(background)))
    return (light + 0.05) / (dark + 0.05)


def _tokens(theme_name: str) -> dict[str, str]:
    """Colour custom properties from the :root[data-theme="..."] block."""
    css = theme.load_css()
    block = re.search(
        rf':root\[data-theme="{theme_name}"\]\s*\{{(.*?)\}}', css, re.DOTALL
    )
    assert block, f"no :root[data-theme={theme_name!r}] block in the stylesheet"
    return dict(re.findall(r"--(bx-[\w-]+):\s*(#[0-9A-Fa-f]{6})", block.group(1)))


def test_the_contrast_helper_agrees_with_known_values():
    assert contrast("#000000", "#FFFFFF") == pytest.approx(21.0, abs=0.01)
    assert contrast("#FFFFFF", "#FFFFFF") == pytest.approx(1.0, abs=0.01)


#: (description, foreground token, background token). Every pair is text the
#: app actually renders. Decorative hairlines (--bx-line, --bx-line-soft,
#: --bx-line-strong) are deliberately absent: they are separators, not UI
#: component boundaries, and WCAG's non-text rule does not apply to them.
TEXT_PAIRS = [
    ("body text on page", "bx-ink", "bx-paper"),
    ("body text on card", "bx-ink", "bx-surface"),
    ("secondary text on page", "bx-ink-2", "bx-paper"),
    ("muted text on page", "bx-ink-3", "bx-paper"),
    ("muted text on card", "bx-ink-3", "bx-surface"),
    ("figure captions on warm panel", "bx-ink-3", "bx-surface-warm"),
    ("tile keys on sunk panel", "bx-ink-3", "bx-surface-sunk"),
    ("links and active tabs on page", "bx-accent", "bx-paper"),
    ("panel titles and eyebrows on warm fill", "bx-accent-deep", "bx-surface-warm"),
    ("panel titles on sunk fill", "bx-accent-deep", "bx-surface-sunk"),
]


@pytest.mark.parametrize("theme_name", ["light", "dark"])
@pytest.mark.parametrize(("description", "fg", "bg"), TEXT_PAIRS, ids=lambda v: v)
def test_rendered_text_meets_wcag_aa(theme_name, description, fg, bg):
    """These are scientific readouts; a reader has to be able to read them.

    4.5:1 is the AA threshold for normal-size text. Captions, tile keys and
    provenance labels are all below the large-text cut-off, so none of them get
    the relaxed 3:1.
    """
    tokens = _tokens(theme_name)
    got = contrast(tokens[fg], tokens[bg])
    assert got >= 4.5, (
        f"{theme_name}: {description} -- {fg} {tokens[fg]} on {bg} {tokens[bg]} "
        f"is {got:.2f}:1, below the 4.5:1 AA threshold for normal text"
    )


def _mix(top: str, bottom: str, fraction: float) -> str:
    """Approximate CSS color-mix(in srgb, top <fraction>, bottom)."""
    t, b = top.lstrip("#"), bottom.lstrip("#")
    return "#" + "".join(
        f"{round(int(t[i:i + 2], 16) * fraction + int(b[i:i + 2], 16) * (1 - fraction)):02X}"
        for i in (0, 2, 4)
    )


@pytest.mark.parametrize("theme_name", ["light", "dark"])
def test_section_number_chip_is_readable_on_its_own_tint(theme_name):
    """The chip paints its own background, so the page surface is not the bg.

    A 26 % sky tint over the page still left --bx-accent at 4.20:1 here, which
    is why these read --bx-accent-deep.
    """
    tokens = _tokens(theme_name)
    fill = _mix(tokens["bx-accent-soft"], tokens["bx-paper"], 0.26)
    got = contrast(tokens["bx-accent-deep"], fill)
    assert got >= 4.5, f"{theme_name}: section number is {got:.2f}:1 on {fill}"


#: Status dots carry no text and repeat information already in their label, so
#: they are held to the 3:1 non-text threshold rather than 4.5:1.
@pytest.mark.parametrize("token", ["bx-ok", "bx-warn", "bx-alert"])
@pytest.mark.parametrize("theme_name", ["light", "dark"])
def test_status_indicators_are_distinguishable(theme_name, token):
    tokens = _tokens(theme_name)
    got = contrast(tokens[token], tokens["bx-paper"])
    assert got >= 3.0, f"{theme_name}: {token} is {got:.2f}:1 against the page"


#: Button labels sit on a filled background rather than on a theme surface, so
#: the colour is pinned in the stylesheet. (theme, label, fill token).
BUTTON_LABELS = [
    ("light", "#FFFFFF", "bx-accent"),
    ("light", "#FFFFFF", "bx-accent-deep"),   # hover
    ("dark", "#10171F", "bx-accent"),
    ("dark", "#10171F", "bx-accent-deep"),    # hover
]


@pytest.mark.parametrize(("theme_name", "label", "fill"), BUTTON_LABELS)
def test_primary_button_label_is_readable_on_its_fill(theme_name, label, fill):
    """Regression: "Run segmentation" rendered grey-on-steel at about 1.6:1."""
    tokens = _tokens(theme_name)
    got = contrast(label, tokens[fill])
    assert got >= 4.5, (
        f"{theme_name}: button label {label} on {fill} {tokens[fill]} "
        f"is {got:.2f}:1"
    )


def test_primary_button_rules_match_the_current_streamlit_dom():
    """Streamlit stopped emitting kind="..." and moved it into data-testid.

    The old selector kept parsing fine and simply matched nothing, so the button
    lost its label colour with no error anywhere. Both spellings must be present.
    """
    css = theme.load_css()
    for selector in (
        'button[data-testid="stBaseButton-primaryFormSubmit"]',
        'button[data-testid="stBaseButton-primary"]',
        'button[kind="primaryFormSubmit"]',
        'button[kind="primary"]',
    ):
        assert selector in css, (
            f"{selector} is missing; primary buttons will fall back to "
            "Streamlit's own label colour on our accent fill"
        )


@pytest.mark.parametrize("calibrated", [False, True])
def test_no_descriptor_header_can_break_a_chart_axis(calibrated):
    """Regression: "Eq. diameter (px)" plotted as a single "undefined" bar.

    Vega-Lite reads a dot in a field reference as a nested-property accessor, so
    the column was looked up as datum["Eq"]["diameter (px)"], every row resolved
    to undefined, and all bins collapsed onto one category. Streamlit emits the
    column name into the spec unescaped, so the guard has to be on our side.

    Checked across every descriptor and both unit systems, because the next
    label someone adds with a dot in it would fail exactly the same way.
    """
    from batseg import morphometry

    settings = morphometry.AnalysisSettings(pixel_size_um=0.0325 if calibrated else 0.0)
    for key, header in morphometry.column_labels(settings).items():
        field = theme.chart_field(header)
        assert "." not in field, f"{key!r} -> {header!r} would resolve to undefined in a chart"
        assert "[" not in field and "]" not in field
        assert field.strip() == field and "  " not in field, (
            f"{key!r} -> {field!r} has stray whitespace after sanitising"
        )
