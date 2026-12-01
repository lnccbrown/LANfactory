"""Thin entry points wiring config, computation, and plotting together."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .compute import (
    build_manifold,
    encode_choices,
    evaluate_kde,
    evaluate_network,
    make_manifold_grid,
    make_rt_choice_grid,
    simulate_ground_truth,
)
from .config import GridSpec, ModelSpec, PlotConfig
from .contracts import LikelihoodComparison, LikelihoodRow, ManifoldComputation
from .plotting import plot_kde_vs_lan, plot_manifold

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import plotly.graph_objects as go
    from matplotlib.figure import Figure


def _validate_parameter_df(parameter_df: pd.DataFrame, spec: ModelSpec) -> None:
    if not isinstance(parameter_df, pd.DataFrame):
        raise TypeError("parameter_df must be a pandas.DataFrame.")
    if parameter_df.empty:
        raise ValueError("parameter_df must contain at least one parameter vector.")

    missing_params = [param for param in spec.params if param not in parameter_df]
    if missing_params:
        raise ValueError(
            "parameter_df is missing model parameter columns: "
            + ", ".join(missing_params)
        )


def _normalize_parameter_vector(
    parameter_df: pd.DataFrame | np.ndarray,
    spec: ModelSpec,
) -> NDArray[np.float32]:
    if isinstance(parameter_df, pd.DataFrame):
        _validate_parameter_df(parameter_df, spec)
        if parameter_df.shape[0] > 1:
            logger.info("Using only the first row of the supplied parameter array.")
        return parameter_df.iloc[0, :][spec.params].values.astype(np.float32)

    parameters = np.asarray(parameter_df, dtype=np.float32)
    if parameters.ndim == 2:
        if parameters.shape[0] == 0:
            raise ValueError("parameter_df must contain at least one row.")
        parameters = parameters[0]
    if parameters.ndim != 1 or parameters.size != spec.n_params:
        raise ValueError(f"Expected one parameter vector with {spec.n_params} values.")
    return parameters


def compute_kde_vs_lan_likelihoods(
    parameter_df: pd.DataFrame,
    model: str,
    torch_mlp_predict: Callable[[NDArray[np.float32]], Any],
    n_samples: int = 10,
    n_reps: int = 10,
    grid: GridSpec | None = None,
) -> LikelihoodComparison:
    """Compute LAN/KDE likelihood arrays for each row in ``parameter_df``."""
    if parameter_df is None or model is None or torch_mlp_predict is None:
        raise ValueError(
            "parameter_df, model, and torch_mlp_predict are required; build the"
            " predictor with get_torch_mlp()."
        )

    spec = ModelSpec.from_model(model, predictor=torch_mlp_predict)
    _validate_parameter_df(parameter_df, spec)
    grid_arr = make_rt_choice_grid(spec, grid)
    # The network and KDE see the model's choice values; the returned grid
    # keeps the display encoding used for plotting.
    model_grid = encode_choices(spec, grid_arr)

    rows: list[LikelihoodRow] = []
    for i in range(parameter_df.shape[0]):
        params = parameter_df.iloc[i, :][spec.params].values.astype(np.float32)
        lan_like = np.exp(evaluate_network(spec, params, model_grid))
        kdes = [
            np.exp(
                evaluate_kde(simulate_ground_truth(spec, params, n_samples), model_grid)
            )
            for _ in range(n_reps)
        ]
        rows.append(LikelihoodRow(params=params, lan=lan_like, kdes=kdes))

    return LikelihoodComparison(spec=spec, grid=grid_arr, rows=rows)


def compute_lan_manifold(
    parameter_df: pd.DataFrame | np.ndarray | None = None,
    vary_dict: dict[str, Any] | None = None,
    model: str = "ddm",
    torch_mlp_predict: Callable[[NDArray[np.float32]], Any] | None = None,
    grid: GridSpec | None = None,
) -> ManifoldComputation:
    """Compute manifold payload for a one-parameter sweep in 2-choice models."""
    if parameter_df is None or torch_mlp_predict is None:
        raise ValueError(
            "parameter_df and torch_mlp_predict are required; build the predictor"
            " with get_torch_mlp()."
        )
    if vary_dict is None:
        vary_dict = {"v": [-1.0, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0]}
    if len(vary_dict) != 1:
        raise ValueError("vary_dict must contain exactly one parameter.")

    vary_name, raw_values = next(iter(vary_dict.items()))
    vary_values = np.asarray(raw_values)
    if vary_values.size == 0:
        raise ValueError("The parameter sweep must contain at least one value.")

    spec = ModelSpec.from_model(model, predictor=torch_mlp_predict)

    if spec.n_choices != 2:
        raise ValueError(
            "lan_manifold currently supports only 2-choice models; "
            f"got {spec.n_choices} choices."
        )

    parameters = _normalize_parameter_vector(parameter_df, spec)
    grid_arr = make_manifold_grid(grid or GridSpec())
    manifold = build_manifold(spec, parameters, vary_name, vary_values, grid_arr)

    return ManifoldComputation(
        spec=spec,
        vary_name=vary_name,
        vary_values=vary_values,
        grid=grid_arr,
        manifold=manifold,
    )


def kde_vs_lan_likelihoods(
    parameter_df: pd.DataFrame,
    model: str,
    torch_mlp_predict: Callable[[NDArray[np.float32]], Any],
    n_samples: int = 10,
    n_reps: int = 10,
    grid: GridSpec | None = None,
    plot: PlotConfig | None = None,
) -> Figure:
    """Compare kernel density estimates from simulation data with LAN output.

    parameter_df: one model-compatible parameter vector per row.
    model: model name. torch_mlp_predict: predict_on_batch from get_torch_mlp.
    n_samples/n_reps: samples per KDE / KDEs per subplot.
    grid: optional GridSpec. plot: optional PlotConfig (title, panel titles,
    font sizes, colors, file name and dpi of the saved figure).

    Returns the Matplotlib figure. With plot.show (the default) it is displayed
    and closed; with show=False it stays open so the caller can add to it, and
    closing it (plt.close(fig)) is then the caller's job.
    """
    cfg = plot or PlotConfig()
    # Check before the slow simulation, not after it.
    if (
        isinstance(parameter_df, pd.DataFrame)
        and not isinstance(cfg.panel_titles, str)
        and len(cfg.panel_titles) != len(parameter_df)
    ):
        raise ValueError(
            f"PlotConfig.panel_titles has {len(cfg.panel_titles)} titles for"
            f" {len(parameter_df)} parameter vectors."
        )
    computed = compute_kde_vs_lan_likelihoods(
        parameter_df=parameter_df,
        model=model,
        torch_mlp_predict=torch_mlp_predict,
        n_samples=n_samples,
        n_reps=n_reps,
        grid=grid,
    )

    return plot_kde_vs_lan(computed, cfg)


def lan_manifold(
    parameter_df: pd.DataFrame | np.ndarray | None = None,
    vary_dict: dict[str, Any] | None = None,
    model: str = "ddm",
    torch_mlp_predict: Callable[[NDArray[np.float32]], Any] | None = None,
    grid: GridSpec | None = None,
    plot: PlotConfig | None = None,
) -> go.Figure:
    """Plot LAN likelihoods as a 3D manifold while sweeping one parameter.

    parameter_df: parameter vector (first row used). vary_dict: {param: values}.
    model: model name. torch_mlp_predict: predict_on_batch from get_torch_mlp.
    grid: optional GridSpec. plot: optional PlotConfig. Returns a Plotly Figure.
    """
    computed = compute_lan_manifold(
        parameter_df=parameter_df,
        vary_dict=vary_dict,
        model=model,
        torch_mlp_predict=torch_mlp_predict,
        grid=grid,
    )

    return plot_manifold(computed, plot or PlotConfig())
