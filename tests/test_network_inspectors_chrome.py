"""Tests for the network inspector UI's brand chrome (header, footer, eyebrow)."""

import base64
from importlib.resources import files

from lanfactory.network_inspectors.chrome import (
    ECOSYSTEM_LINKS,
    eyebrow_html,
    footer_html,
    header_html,
)

PACKAGE = files("lanfactory.network_inspectors")


def test_brand_assets_ship_with_the_package():
    for name in ("assets/navlogo.png", "assets/favicon.png", "styles.css"):
        data = PACKAGE.joinpath(name).read_bytes()
        assert data, name
    assert PACKAGE.joinpath("assets/navlogo.png").read_bytes().startswith(b"\x89PNG")


def test_header_embeds_logo_and_title():
    logo = b"\x89PNG fake"
    html = header_html(logo, title="Network <inspectors>")

    assert 'class="hssm-header"' in html
    assert f"data:image/png;base64,{base64.b64encode(logo).decode()}" in html
    assert "LANfactory" in html
    # The page title is the page's h1 and is escaped.
    assert '<h1 class="hssm-header__title">Network &lt;inspectors&gt;</h1>' in html


def test_footer_links_every_ecosystem_site_in_order():
    html = footer_html()

    assert "HSSM ecosystem" in html
    positions = [html.index(f'href="{url}"') for _, url, _ in ECOSYSTEM_LINKS]
    assert positions == sorted(positions)
    assert len(ECOSYSTEM_LINKS) == 7
    assert 'class="hssm-eco--lanfactory"' in html


def test_footer_matches_docs_ecosystem_partial():
    """The footer links the same sites as the docs' shared ecosystem strip."""
    from pathlib import Path

    partial = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "overrides"
        / "partials"
        / "ecosystem-links.html"
    ).read_text(encoding="utf-8")
    for _, url, _ in ECOSYSTEM_LINKS:
        assert f'href="{url}"' in partial


def test_eyebrow_escapes_text():
    assert eyebrow_html("A & B") == '<p class="hssm-eyebrow">A &amp; B</p>'
