"""HSSM design-system values for the network-inspection plots.

The values come from the HSSM design system tokens (``tokens.json`` in
hssm_design_system), the same ones ``docs/styles/tokens.css`` carries. Plots sit
on white in every theme; the network likelihood is the dark top layer and the
simulated KDEs the light layer beneath it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from matplotlib.typing import RcKeyType

PAPER = "#ffffff"
INK = "#20303a"
MUTED = "#5b6b75"
RULE = "#dcdff2"

LAN_COLOR = "#ae043e"  # plot-predicted
KDE_COLOR = "#1799d1"  # plot-observed

LINE_WIDTH = 1.25
# plot-observed has 3.2:1 contrast on white, so its lines need at least 1.5 pt.
KDE_LINE_WIDTH = 1.5
KDE_ALPHA = 0.5
FONT_FAMILY = "IBM Plex Sans"
FALLBACK_FONTS = ["DejaVu Sans", "Arial", "Liberation Sans", "sans-serif"]

WAVE = [
    "#480080",
    "#402392",
    "#3538a1",
    "#264bae",
    "#115bb9",
    "#006bc1",
    "#007bc8",
    "#008acd",
    "#1799d1",
    "#00aad8",
    "#00b9d8",
    "#00c8d5",
    "#00d8cf",
    "#00e6c3",
    "#3bf3b4",
    "#72ffa4",
]
MANIFOLD_COLORSCALE: list[list[float | str]] = [
    [i / (len(WAVE) - 1), color] for i, color in enumerate(WAVE)
]

MPL_RC: dict[RcKeyType, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": [FONT_FAMILY, *FALLBACK_FONTS],
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.edgecolor": MUTED,
    "axes.facecolor": PAPER,
    "figure.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "legend.edgecolor": RULE,
    "lines.linewidth": LINE_WIDTH,
}

PLOTLY_FONT = {"family": f"{FONT_FAMILY}, {', '.join(FALLBACK_FONTS)}", "color": INK}
