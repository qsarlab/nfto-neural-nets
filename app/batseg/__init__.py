"""batseg - nano-XCT battery electrode particle segmentation and morphometry.

A thin, testable library underneath the Streamlit front-end in ``app.py``:

``config``       project-wide constants, model contract, analysis defaults
``imaging``      bit-depth aware decoding and intensity conversion
``inference``    model loading, preprocessing, reflect-padded/TTA prediction
``morphometry``  particle labelling and shape descriptors
``provenance``   preprocessing records, methods prose and per-run metadata
``visuals``      overlays, label maps and property heat maps
``theme``        design tokens and CSS for the Streamlit UI
"""

__version__ = "2.0.0"

__all__ = [
    "config",
    "imaging",
    "inference",
    "morphometry",
    "provenance",
    "visuals",
    "theme",
]
