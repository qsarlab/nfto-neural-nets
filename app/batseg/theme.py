"""Stylesheet injection and the small HTML vocabulary the interface is built from.

Keeping the markup helpers here means ``app.py`` reads as layout and logic
rather than a wall of escaped HTML, and the class names stay in one place next
to ``assets/styles.css``.
"""

from __future__ import annotations

import base64
from html import escape

import numpy as np

from . import config, visuals


def load_css() -> str:
    """Read the stylesheet from disk."""
    path = config.ASSETS_DIR / "styles.css"
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def inject(st) -> None:
    """Attach the stylesheet to the running Streamlit app."""
    css = load_css()
    if css:
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Markup helpers
# --------------------------------------------------------------------------
def masthead(title: str, subtitle: str, eyebrow: str, status: list[tuple[str, str, str]]) -> str:
    """Build the page header.

    ``status`` is a list of ``(key, value, state)`` triples where ``state`` is
    one of ``"on"``, ``"idle"``, ``"warn"`` or ``""`` for no indicator dot.
    """
    items = []
    for key, value, state in status:
        dot = f'<span class="bx-dot bx-dot--{escape(state)}"></span>' if state else ""
        items.append(
            '<div class="bx-status__item">'
            f'<span class="bx-status__key">{escape(key)}</span>'
            f'<span class="bx-status__val">{dot}{escape(value)}</span>'
            "</div>"
        )

    return (
        '<div class="bx-masthead">'
        f'<p class="bx-eyebrow">{escape(eyebrow)}</p>'
        f'<h1 class="bx-title">{escape(title)}</h1>'
        f'<p class="bx-sub">{escape(subtitle)}</p>'
        f'<div class="bx-status">{"".join(items)}</div>'
        "</div>"
    )


def section(number: str, title: str, note: str = "") -> str:
    """A numbered section rule."""
    note_html = f'<span class="bx-section__note">{escape(note)}</span>' if note else ""
    return (
        '<div class="bx-section">'
        f'<span class="bx-section__num">{escape(number)}</span>'
        f'<h2 class="bx-section__title">{escape(title)}</h2>'
        f"{note_html}"
        "</div>"
    )


def panel_title(text: str) -> str:
    """A small-caps rule used to group sidebar controls."""
    return f'<div class="bx-panel-title">{escape(text)}</div>'


def tiles(entries: list[tuple[str, str, str, str]]) -> str:
    """A row of metric tiles from ``(key, value, unit, footnote)`` tuples."""
    cells = []
    for key, value, unit, foot in entries:
        unit_html = f"<small>{escape(unit)}</small>" if unit else ""
        foot_html = f'<div class="bx-tile__foot">{escape(foot)}</div>' if foot else ""
        cells.append(
            '<div class="bx-tile">'
            f'<div class="bx-tile__key">{escape(key)}</div>'
            f'<div class="bx-tile__val">{escape(value)}{unit_html}</div>'
            f"{foot_html}"
            "</div>"
        )
    return f'<div class="bx-tiles">{"".join(cells)}</div>'


def caption(label: str, text: str) -> str:
    """A journal-style figure caption."""
    return f'<p class="bx-figcap"><b>{escape(label)}</b>&nbsp; {escape(text)}</p>'


def note(text_html: str, level: str = "") -> str:
    """A bordered note. ``level`` may be ``""``, ``"warn"`` or ``"alert"``.

    ``text_html`` is inserted verbatim, so callers must escape anything that
    originates from user input.
    """
    suffix = f" bx-note--{escape(level)}" if level else ""
    return f'<div class="bx-note{suffix}">{text_html}</div>'


def key_values(pairs: list[tuple[str, str]]) -> str:
    """A definition list used for provenance blocks."""
    body = "".join(f"<dt>{escape(k)}</dt><dd>{escape(str(v))}</dd>" for k, v in pairs)
    return f'<dl class="bx-kv">{body}</dl>'


#: Characters Vega-Lite reads as accessors inside a field reference. A dot means
#: "nested property", and brackets mean "index", so a column named
#: "Eq. diameter (px)" is looked up as datum["Eq"]["diameter (px)"] and every row
#: resolves to undefined. Streamlit passes column names into the chart spec
#: unescaped and derives the axis title from the same string, so there is nowhere
#: to escape them -- the names handed to a chart simply must not contain these.
_VEGA_FIELD_ACCESSORS = str.maketrans({".": "", "[": "(", "]": ")"})


def chart_field(label: str) -> str:
    """Make a column label safe to use as a Vega-Lite field reference.

    Only for column names passed to ``st.bar_chart`` / ``st.scatter_chart``.
    Table headers and exported CSV columns keep their original punctuation.
    """
    return label.translate(_VEGA_FIELD_ACCESSORS)


def colorbar(low: float, high: float, colormap: str = "Palette", unit: str = "") -> str:
    """A gradient legend strip annotated with its numeric range."""
    strip = visuals.colorbar_strip(colormap, width=360, height=14)
    encoded = base64.b64encode(visuals.to_png_bytes(strip)).decode("ascii")
    suffix = f" {unit}" if unit else ""
    return (
        '<div class="bx-legend">'
        f"<span>{_format_number(low)}{escape(suffix)}</span>"
        f'<img class="bx-legend__bar" src="data:image/png;base64,{encoded}" alt="colour scale"/>'
        f"<span>{_format_number(high)}{escape(suffix)}</span>"
        "</div>"
    )


def _format_number(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "--"
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 1000:
        return f"{value:,.0f}"
    if magnitude >= 10:
        return f"{value:.1f}"
    if magnitude >= 1:
        return f"{value:.2f}"
    return f"{value:.3g}"


def format_number(value: float) -> str:
    """Public alias for the tile/legend number formatter."""
    return _format_number(value)
