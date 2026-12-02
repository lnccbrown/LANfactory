"""Rendering: KDE-vs-LAN comparison and 3D LAN likelihood manifold."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import seaborn as sns
from matplotlib.font_manager import FontProperties
from matplotlib.text import Text

from . import theme
from .config import ModelSpec, PlotConfig
from .contracts import LikelihoodComparison, LikelihoodRow, ManifoldComputation

if TYPE_CHECKING:
    from matplotlib.figure import Figure

logger = logging.getLogger(__name__)

# pyplot's figure registry and rcParams are process-wide, and Streamlit runs
# each session in its own thread. Hold this while building, saving or showing a
# KDE-vs-LAN figure so concurrent sessions do not draw with each other's style.
PYPLOT_LOCK = threading.RLock()


@contextmanager
def _kde_vs_lan_style(cfg: PlotConfig) -> Iterator[None]:
    """Apply the HSSM theme for the duration of a draw or save.

    Style contexts, not sns.set(): the caller's later figures keep their style.
    """
    with (
        sns.axes_style("white"),
        sns.plotting_context("notebook", font_scale=cfg.font_scale),
        plt.rc_context(theme.MPL_RC),
    ):
        yield


def _panel_title(i: int, row: LikelihoodRow, spec: ModelSpec, cfg: PlotConfig) -> str:
    if cfg.panel_titles == "index":
        return str(i)
    if cfg.panel_titles == "params":
        return ", ".join(
            f"{name}={value:.3g}" for name, value in zip(spec.params, row.params)
        )
    return cfg.panel_titles[i]


def build_kde_vs_lan_figure(
    comparison: LikelihoodComparison,
    cfg: PlotConfig,
) -> Figure:
    """Build and return the KDE-vs-LAN figure without saving or showing it.

    comparison: computed likelihoods from compute_kde_vs_lan_likelihoods. The
    figure stays open; closing it is the caller's job.
    """
    grid, results, spec = comparison.grid, comparison.rows, comparison.spec
    rows = int(np.ceil(len(results) / cfg.cols))
    per_choice = grid.shape[0] // spec.n_choices
    title = cfg.title
    if title == "auto":
        title = "Likelihoods KDE vs. LAN: " + spec.name.upper().replace("_", "-")

    with PYPLOT_LOCK, _kde_vs_lan_style(cfg):
        fig, ax = plt.subplots(
            rows,
            cfg.cols,
            figsize=cfg.figsize,
            sharex=True,
            sharey=False,
            squeeze=False,
            layout=cfg.layout,
        )

        if title is not None:
            fig.suptitle(title, fontsize=cfg.title_fontsize)
        sns.despine(fig=fig, right=True)

        for i, res in enumerate(results):
            logger.info("%d of %d", i + 1, len(results))

            row_tmp = i // cfg.cols
            col_tmp = i - (cfg.cols * row_tmp)

            for j, kde_like in enumerate(res.kdes):
                if j == 0:
                    label = "KDE"
                else:
                    label = None

                if spec.n_choices == 2:
                    sns.lineplot(
                        x=grid[:, 0] * grid[:, 1],
                        y=kde_like,
                        color=cfg.kde_color,
                        linewidth=theme.KDE_LINE_WIDTH,
                        alpha=cfg.alpha,
                        label=label,
                        ax=ax[row_tmp, col_tmp],
                    )
                else:
                    for k in range(spec.n_choices):
                        if k > 0:
                            label = None
                        sns.lineplot(
                            x=grid[per_choice * k : per_choice * (k + 1), 0],
                            y=kde_like[per_choice * k : per_choice * (k + 1)],
                            color=cfg.kde_color,
                            linewidth=theme.KDE_LINE_WIDTH,
                            alpha=cfg.alpha,
                            label=label,
                            ax=ax[row_tmp, col_tmp],
                        )

            if spec.n_choices == 2:
                sns.lineplot(
                    x=grid[:, 0] * grid[:, 1],
                    y=res.lan,
                    color=cfg.lan_color,
                    label="MLP",
                    alpha=1,
                    ax=ax[row_tmp, col_tmp],
                )
            else:
                for k in range(spec.n_choices):
                    if k == 0:
                        label = "MLP"
                    else:
                        label = None

                    sns.lineplot(
                        x=grid[per_choice * k : per_choice * (k + 1), 0],
                        y=res.lan[per_choice * k : per_choice * (k + 1)],
                        color=cfg.lan_color,
                        label=label,
                        alpha=1,
                        ax=ax[row_tmp, col_tmp],
                    )

            if row_tmp == 0 and col_tmp == 0:
                legend = ax[row_tmp, col_tmp].legend(
                    loc="upper left",
                    # Design system: depth is hairlines, never shadows.
                    fancybox=False,
                    shadow=False,
                    edgecolor=theme.RULE,
                    fontsize=cfg.legend_fontsize,
                )
                # Swatches inherit the KDE curves' alpha; show them opaque.
                for handle in legend.legend_handles:
                    # Matplotlib gives None for artists it cannot draw a
                    # swatch for; line plots always get one.
                    if handle is not None:  # pragma: no branch
                        handle.set_alpha(1)
            else:
                ax[row_tmp, col_tmp].legend().set_visible(False)

            if row_tmp == rows - 1:
                ax[row_tmp, col_tmp].set_xlabel(
                    "rt (sign = choice)" if spec.n_choices == 2 else "rt",
                    fontsize=cfg.xlabel_fontsize,
                )
            else:
                ax[row_tmp, col_tmp].tick_params(color="white")

            if col_tmp == 0:
                ax[row_tmp, col_tmp].set_ylabel(
                    "likelihood", fontsize=cfg.ylabel_fontsize
                )

            ax[row_tmp, col_tmp].set_title(
                _panel_title(i, res, spec, cfg), fontsize=cfg.panel_title_fontsize
            )
            ax[row_tmp, col_tmp].tick_params(axis="y", size=14)
            ax[row_tmp, col_tmp].tick_params(axis="x", size=14)

        for i in range(len(results), rows * cfg.cols, 1):
            row_tmp = i // cfg.cols
            col_tmp = i - (cfg.cols * row_tmp)
            ax[row_tmp, col_tmp].axis("off")

        if cfg.layout is None:
            fig.subplots_adjust(top=0.9)
            fig.subplots_adjust(hspace=0.3, wspace=0.3)

        # Matplotlib reads the font and the tick-label size when it draws. Pin
        # what this style resolves to, so the returned figure renders the same
        # after the context ends.
        font = FontProperties().get_name()
        for text in fig.findobj(Text):
            text.set_fontfamily(font)
        for axes in fig.axes:
            axes.tick_params(labelsize=plt.rcParams["xtick.labelsize"])

    return fig


def plot_kde_vs_lan(
    comparison: LikelihoodComparison,
    cfg: PlotConfig,
) -> Figure:
    """Render the KDE-vs-LAN comparison from precomputed likelihoods.

    comparison: computed likelihoods from compute_kde_vs_lan_likelihoods.
    Saves and shows the figure as cfg asks and returns it, closed if cfg.show
    displayed it.
    """
    fig = build_kde_vs_lan_figure(comparison, cfg)

    with PYPLOT_LOCK, _kde_vs_lan_style(cfg):
        if cfg.save:
            os.makedirs(cfg.save_dir, exist_ok=True)
            fig.savefig(
                os.path.join(cfg.save_dir, cfg.filename),
                dpi=cfg.dpi,
                transparent=False,
            )

        if cfg.show:
            plt.show()
            plt.close(fig)

    return fig


def build_manifold_figure(
    computation: ManifoldComputation, cfg: PlotConfig
) -> go.Figure:
    """Build and return an interactive Plotly manifold figure."""
    manifold = computation.manifold
    spec = computation.spec
    vary_name = computation.vary_name

    plot_data = manifold.assign(signed_rt=manifold["rt"] * manifold["choice"])
    surface = (
        plot_data.pivot(index="vary", columns="signed_rt", values="likelihood")
        .sort_index()
        .sort_index(axis=1)
    )

    fig = go.Figure(
        data=[
            go.Surface(
                x=surface.columns.to_numpy(dtype=float),
                y=surface.index.to_numpy(dtype=float),
                z=surface.to_numpy(dtype=float),
                colorscale=cfg.manifold_colorscale,
                colorbar={"title": "Likelihood"},
            )
        ]
    )
    axis = {"gridcolor": theme.RULE, "backgroundcolor": theme.PAPER}
    fig.update_layout(
        template="plotly_white",
        font=theme.PLOTLY_FONT,
        paper_bgcolor=theme.PAPER,
        title=spec.name.upper().replace("_", "-") + " - MLP: Manifold",
        width=int(900 * cfg.fig_scale),
        height=int(620 * cfg.fig_scale),
        scene={
            "xaxis": axis | {"title": "RT (sign = choice)"},
            "yaxis": axis | {"title": vary_name.upper().replace("_", "-")},
            "zaxis": axis | {"title": "Likelihood"},
            # Plotly's default eye (1.25 on each axis) crops the near corner,
            # cutting off the RT axis title.
            "camera": {"eye": {"x": 1.6, "y": 1.6, "z": 1.6}},
        },
    )

    return fig


def plot_manifold(computation: ManifoldComputation, cfg: PlotConfig) -> go.Figure:
    """Render an interactive 3D LAN likelihood manifold."""
    fig = build_manifold_figure(computation, cfg)
    spec = computation.spec

    if cfg.save:
        os.makedirs(cfg.save_dir, exist_ok=True)
        fig.write_html(
            os.path.join(cfg.save_dir, "mlp_manifold_" + spec.name + ".html"),
            include_plotlyjs=True,
        )

    if cfg.show:
        fig.show()

    return fig
