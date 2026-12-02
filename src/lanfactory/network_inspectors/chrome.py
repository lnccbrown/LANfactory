"""HSSM brand chrome for the Streamlit UI: the header band and section eyebrows.

The header mirrors the shared docs theme (docs/overrides/main.html): an indigo
band with the white nav logo and a 2px brand-gradient rule. These return HTML
strings styled by ``styles.css``, so they can be tested without Streamlit.
"""

from __future__ import annotations

import base64
from html import escape

DOCS_URL = "https://lnccbrown.github.io/LANfactory/"


def header_html(logo_png: bytes, title: str = "Network inspectors") -> str:
    """Indigo header band: nav logo, package name and page title.

    The logo is embedded as a data URI, so the header needs no static file
    server. Its white artwork is drawn for the indigo ground.
    """
    logo = base64.b64encode(logo_png).decode("ascii")
    return (
        '<header class="hssm-header" role="banner">'
        f'<a class="hssm-header__home" href="{DOCS_URL}" target="_blank" '
        'rel="noopener" aria-label="LANfactory documentation">'
        f'<img class="hssm-header__logo" src="data:image/png;base64,{logo}" '
        'alt="" aria-hidden="true">'
        '<span class="hssm-header__name">LANfactory</span>'
        "</a>"
        f'<h1 class="hssm-header__title">{escape(title)}</h1>'
        "</header>"
    )


def eyebrow_html(text: str) -> str:
    """Mono uppercase label above a section title (web-eyebrow)."""
    return f'<p class="hssm-eyebrow">{escape(text)}</p>'
