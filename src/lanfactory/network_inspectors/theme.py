"""HSSM design-system values for the network-inspection plots.

The shared values come from ``_design_tokens``, which HSSMSpine generates from
the design-system tokens (``tokens.json`` in hssm_design_system) and vendors
here; regenerate and sync it there rather than editing it. This module keeps the
names the plots use and the choices specific to these plots. Plots sit on white
in every theme; the network likelihood is the dark top layer and the simulated
KDEs the light layer beneath it.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, cast

from . import _design_tokens

if TYPE_CHECKING:
    from matplotlib.typing import RcKeyType

PAPER = _design_tokens.PAPER
INK = _design_tokens.PAPER_INK
MUTED = _design_tokens.MUTED
RULE = _design_tokens.RULE

LAN_COLOR = _design_tokens.PLOT_PREDICTED
KDE_COLOR = _design_tokens.PLOT_OBSERVED

LINE_WIDTH = _design_tokens.PLOT_LINE_WIDTH
# plot-observed has 3.2:1 contrast on white, so its lines need at least 1.5 pt.
KDE_LINE_WIDTH = 1.5
KDE_ALPHA = 0.5
FONT_FAMILY, *FALLBACK_FONTS = _design_tokens.FONT_SANS

WAVE = list(_design_tokens.WAVE)
MANIFOLD_COLORSCALE: list[list[float | str]] = [
    [i / (len(WAVE) - 1), color] for i, color in enumerate(WAVE)
]

# A copy, so a caller changing it cannot change the vendored module's dict.
MPL_RC = cast("dict[RcKeyType, Any]", copy.deepcopy(_design_tokens.MPL_RC))

PLOTLY_FONT = {"family": f"{FONT_FAMILY}, {', '.join(FALLBACK_FONTS)}", "color": INK}
