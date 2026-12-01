"""HSSM brand chrome for the Streamlit UI: the header band and ecosystem footer.

These mirror the shared docs theme (docs/overrides/main.html and
docs/overrides/partials/ecosystem-links.html): an indigo header with the white
nav logo and a 2px brand-gradient rule, and a navy footer strip linking every
site in the ecosystem. They return HTML strings styled by ``styles.css``, so
they can be tested without Streamlit.
"""

from __future__ import annotations

import base64
from html import escape

# (label, url, eco-* identity class or None), in the docs footer's order.
ECOSYSTEM_LINKS: tuple[tuple[str, str, str | None], ...] = (
    ("HSSM", "https://lnccbrown.github.io/HSSM/", "hssm"),
    ("ssm-simulators", "https://lnccbrown.github.io/ssm-simulators/", "simulators"),
    ("LANfactory", "https://lnccbrown.github.io/LANfactory/", "lanfactory"),
    ("LAN pipeline", "https://lnccbrown.github.io/LAN_pipeline_minimal/", "pipeline"),
    ("HSSMCortex", "https://lnccbrown.github.io/HSSMCortex/", "infra"),
    ("HSSMSpine", "https://lnccbrown.github.io/HSSMSpine/", "infra"),
    ("Ecosystem map", "https://lnccbrown.github.io/HSSM/ecosystem/", None),
)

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


def footer_html() -> str:
    """Navy ecosystem strip linking all HSSM documentation sites."""
    links = "".join(
        f'<a class="hssm-eco--{eco}" href="{url}" target="_blank" '
        f'rel="noopener">{escape(label)}</a>'
        if eco
        else f'<a href="{url}" target="_blank" rel="noopener">{escape(label)}</a>'
        for label, url, eco in ECOSYSTEM_LINKS
    )
    return (
        '<nav class="hssm-ecosystem-links" aria-label="HSSM ecosystem">'
        '<div class="hssm-ecosystem-links__inner">'
        f"<strong>HSSM ecosystem</strong>{links}"
        "</div></nav>"
    )


def eyebrow_html(text: str) -> str:
    """Mono uppercase label above a section title (web-eyebrow)."""
    return f'<p class="hssm-eyebrow">{escape(text)}</p>'
