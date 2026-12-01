"""Streamlit UI for LAN network inspector workflows."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ssms
import streamlit as st

if __package__ in (None, ""):
    # Support direct execution with:
    # streamlit run src/lanfactory/network_inspectors/streamlit_app.py
    src_root = Path(__file__).resolve().parents[2]
    src_root_str = str(src_root)
    if src_root_str not in sys.path:
        sys.path.insert(0, src_root_str)

from lanfactory.network_inspectors import ui_config as ui
from lanfactory.network_inspectors.api import (
    compute_kde_vs_lan_likelihoods,
    compute_lan_manifold,
)
from lanfactory.network_inspectors.config import (
    GridSpec,
    ModelSpec,
    PlotConfig,
)
from lanfactory.network_inspectors.discovery import (
    data_details_path,
    model_directories,
    resolve_model_candidates,
)
from lanfactory.network_inspectors.loaders import get_torch_mlp
from lanfactory.network_inspectors.parameters import (
    ModelBounds,
    make_parameter_df,
    missing_parameters,
    model_bounds,
    sweep_bound_problems,
    sweep_bounds,
)
from lanfactory.network_inspectors.plotting import (
    build_kde_vs_lan_figure,
    build_manifold_figure,
)


def _load_stylesheet() -> str:
    """Load Streamlit CSS from package data with local-file fallback."""
    try:
        return (
            files("lanfactory.network_inspectors")
            .joinpath("styles.css")
            .read_text(encoding="utf-8")
        )
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        return (
            Path(__file__).resolve().with_name("styles.css").read_text(encoding="utf-8")
        )


@dataclass(frozen=True)
class LoadedNetwork:
    """The predictor of the run that loaded, and the newer runs that did not."""

    predictor: Callable
    state_dict_path: Path
    skipped: tuple[tuple[Path, str], ...] = ()


def _load_predictor(
    base_dir: str, model: str, directories: dict[str, list[Path]] | None = None
) -> LoadedNetwork:
    """Load the newest run that loads, re-resolving artifacts every call.

    Resolution happens outside the resource cache and the cache key includes
    the artifact paths and modification times, so a newly finished training run
    (or a replaced checkpoint) is picked up instead of serving stale weights.
    A checkpoint that fails to load, e.g. one training is still writing, is
    skipped for the next older run. ``directories`` reuses this rerun's
    discovery scan.
    """
    skipped: list[tuple[Path, str]] = []
    for state_dict_path, network_config_path in resolve_model_candidates(
        base_dir, model, directories
    ):
        try:
            predictor = _load_predictor_cached(
                model=model,
                state_dict_path=str(state_dict_path),
                network_config_path=str(network_config_path),
                artifact_mtimes=(
                    state_dict_path.stat().st_mtime_ns,
                    network_config_path.stat().st_mtime_ns,
                ),
            )
        except Exception as exc:
            skipped.append((state_dict_path, f"{type(exc).__name__}: {exc}"))
            continue
        return LoadedNetwork(predictor, state_dict_path, tuple(skipped))
    newest, error = skipped[0]
    raise RuntimeError(
        f"No run of '{model}' could be loaded. The newest, {newest.name}, "
        f"failed with {error}"
    )


@st.cache_resource(show_spinner=False, max_entries=8)
def _load_predictor_cached(
    model: str,
    state_dict_path: str,
    network_config_path: str,
    artifact_mtimes: tuple[int, int],
):
    del artifact_mtimes  # only part of the cache key
    spec = ModelSpec.from_model(model)
    input_dim = len(spec.params) + 2
    return get_torch_mlp(
        model_file_path=state_dict_path,
        network_config=network_config_path,
        input_dim=input_dim,
    )


_KDE_RESULT = "kde_result"
_MANIFOLD_RESULT = "manifold_result"
_STALE_RESULT_NOTE = (
    "Settings changed since this result was computed. Click Run to update it."
)


def _stored_result(key: str, model: str, predictor) -> dict | None:
    """Return the stored result if it was computed for this model and network."""
    result = st.session_state.get(key)
    if result is None or result["inputs"][:2] != (model, id(predictor)):
        return None
    return result


def _default_base_dir() -> str:
    candidates = [Path("data/torch_models"), Path("../data/torch_models")]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return "data/torch_models"


def _kde_tab(model: str, predictor, bounds: ModelBounds) -> None:
    st.subheader("KDE vs LAN Likelihoods")
    seed = st.number_input(**ui.SEED.kwargs())
    parameter_col, samples_col, reps_col = st.columns(3)
    n_parameter_sets = parameter_col.slider(**ui.PARAMETER_SETS.kwargs())
    n_samples = samples_col.slider(**ui.SIMULATOR_SAMPLES.kwargs())
    n_reps = reps_col.slider(**ui.KDE_REPETITIONS.kwargs())

    grid_col, plot_col = st.columns(2)
    with grid_col, grid_col.expander("KDE Grid", expanded=True):
        n_points_2c = st.slider(**ui.KDE_GRID_POINTS.kwargs())
        rt_step_2c = st.number_input(**ui.KDE_GRID_STEP.kwargs())

    with plot_col, plot_col.expander("Plot", expanded=True):
        cols = st.slider(**ui.KDE_PLOT_COLUMNS.kwargs())
        alpha = st.slider(**ui.KDE_ALPHA.kwargs())
        font_scale = st.slider(**ui.KDE_FONT_SCALE.kwargs())

    grid_spec = GridSpec(
        n_points_2c=n_points_2c,
        rt_step_2c=float(rt_step_2c),
    )
    parameter_df = make_parameter_df(
        model=model, n_rows=n_parameter_sets, seed=seed, config=bounds.config
    )
    st.caption("Generated parameter vectors")
    st.dataframe(parameter_df, width="content")

    # Results live in session state so changing a widget after a run does not
    # wipe the chart. Plot options apply to the stored result directly; any
    # other change is flagged until the next run.
    inputs = (
        model,
        id(predictor),
        seed,
        n_parameter_sets,
        n_samples,
        n_reps,
        grid_spec,
    )
    if st.button("Run KDE vs LAN", type="primary", width="stretch"):
        try:
            with st.spinner("Computing likelihoods..."):
                comparison = compute_kde_vs_lan_likelihoods(
                    parameter_df=parameter_df,
                    model=model,
                    torch_mlp_predict=predictor,
                    n_samples=n_samples,
                    n_reps=n_reps,
                    grid=grid_spec,
                )
        except ValueError as exc:
            st.error(str(exc))
            return
        st.session_state[_KDE_RESULT] = {"inputs": inputs, "comparison": comparison}

    result = _stored_result(_KDE_RESULT, model, predictor)
    if result is None:
        return
    if result["inputs"] != inputs:
        st.info(_STALE_RESULT_NOTE)
    comparison = result["comparison"]
    # Size the figure from the stored result, which may have a different number
    # of parameter sets than the slider now shows.
    n_rows = -(-len(comparison.rows) // cols)  # ceil division
    plot_cfg = PlotConfig(
        show=False,
        save=False,
        cols=cols,
        alpha=alpha,
        font_scale=font_scale,
        title_fontsize=ui.KDE_TITLE_FONTSIZE * font_scale,
        panel_title_fontsize=ui.KDE_PANEL_TITLE_FONTSIZE * font_scale,
        xlabel_fontsize=ui.KDE_LABEL_FONTSIZE * font_scale,
        ylabel_fontsize=ui.KDE_LABEL_FONTSIZE * font_scale,
        legend_fontsize=ui.KDE_LEGEND_FONTSIZE * font_scale,
        layout="constrained",
        figsize=(
            ui.KDE_FIGURE_WIDTH_IN,
            n_rows * ui.KDE_PANEL_ROW_HEIGHT_IN + ui.KDE_TITLE_HEIGHT_IN,
        ),
    )
    fig = build_kde_vs_lan_figure(comparison, plot_cfg)
    st.caption(
        "KDE vs LAN chart. X-axis is signed reaction time and y-axis is "
        "likelihood. Blue curves are KDE estimates and the red curve is the LAN output."
    )
    try:
        st.pyplot(fig, clear_figure=True, width=ui.KDE_FIGURE_DISPLAY_WIDTH_PX)
    finally:
        plt.close(fig)


def _manifold_tab(model: str, predictor, bounds: ModelBounds) -> None:
    st.subheader("LAN Manifold")
    params = ssms.config.model_config[model]["params"]
    defaults = ssms.config.model_config[model]["default_params"]

    with st.expander("Manifold Grid", expanded=True):
        n_rt_steps = st.slider(**ui.MANIFOLD_RT_STEPS.kwargs())
        max_rt = st.slider(**ui.MANIFOLD_MAX_RT.kwargs())

    # Base vector and swept parameter come first so the sweep range below can
    # resolve dependent bounds (full_ddm_rv: st <= t) against the edited values.
    st.caption("Base parameter vector")
    # float: some ssms defaults are ints, which would make the column integer-only.
    base_parameter_df = pd.DataFrame([defaults], columns=params, dtype=float)
    edited_df = st.data_editor(
        base_parameter_df,
        num_rows="fixed",
        width="content",
    )
    vary_param = st.selectbox(
        **ui.SWEEP_PARAMETER.kwargs(options=params, key="manifold_vary_param")
    )
    missing = missing_parameters(edited_df, params)
    if missing:
        st.error(f"Enter a value for: {', '.join(missing)}.")
        return
    base_values = {param: float(edited_df[param].iloc[0]) for param in params}
    p_min, p_max = sweep_bounds(model, vary_param, base_values, bounds.config)

    col_a, col_b, col_c = st.columns(3)
    sweep_min = col_a.number_input(**ui.SWEEP_MIN.kwargs(value=p_min))
    sweep_max = col_b.number_input(**ui.SWEEP_MAX.kwargs(value=p_max))
    sweep_steps = col_c.slider(**ui.SWEEP_STEPS.kwargs())

    problems = sweep_bound_problems(
        model, vary_param, base_values, sweep_min, sweep_max, bounds.config
    )
    if problems and bounds.from_training_run:
        st.warning(
            "Outside the training bounds, the network extrapolates and its "
            "output is not a reliable likelihood: " + "; ".join(problems) + "."
        )
    elif problems:
        st.warning(
            "Outside ssm-simulators' default bounds for this model (the run's "
            "own training bounds are unknown), the network may extrapolate and "
            "its output may not be a reliable likelihood: " + "; ".join(problems) + "."
        )

    run_manifold = st.button("Run Manifold", type="primary", width="stretch")

    grid_spec = GridSpec(n_rt_steps=n_rt_steps, max_rt=max_rt)
    plot_cfg = PlotConfig(show=False, save=False)
    inputs = (
        model,
        id(predictor),
        tuple(base_values.items()),
        vary_param,
        float(sweep_min),
        float(sweep_max),
        sweep_steps,
        grid_spec,
    )

    if run_manifold:
        if sweep_max <= sweep_min:
            st.error("Sweep max must be larger than sweep min.")
            return

        vary_values = np.linspace(sweep_min, sweep_max, sweep_steps)
        try:
            with st.spinner("Computing manifold..."):
                computation = compute_lan_manifold(
                    parameter_df=edited_df,
                    vary_dict={vary_param: vary_values},
                    model=model,
                    torch_mlp_predict=predictor,
                    grid=grid_spec,
                )
        except ValueError as exc:
            st.error(str(exc))
            return
        st.session_state[_MANIFOLD_RESULT] = {
            "inputs": inputs,
            "computation": computation,
        }

    result = _stored_result(_MANIFOLD_RESULT, model, predictor)
    if result is None:
        return
    if result["inputs"] != inputs:
        st.info(_STALE_RESULT_NOTE)
    computation = result["computation"]
    fig = build_manifold_figure(computation, plot_cfg)
    st.caption(
        "3D manifold chart. X-axis is signed reaction time, y-axis is the swept "
        "parameter value, and z-axis is likelihood."
    )
    st.plotly_chart(fig, width="stretch")
    st.caption("Computed manifold table")
    st.dataframe(computation.manifold, width="content")


def run() -> None:
    """Render the Streamlit app."""
    st.set_page_config(
        page_title="LANfactory Network Inspectors",
        page_icon="LAN",
        layout="wide",
    )
    st.title("LANfactory Network Inspectors")
    st.write(
        "Inspect trained LAN likelihood behavior with KDE comparisons and manifold plots."
    )
    st.caption(
        "Network Inspectors currently support Torch models only. "
        "Each model needs a state dict (.pt) and network config (.pickle)."
    )
    # st.caption(
    #     "Accessibility: all controls include visible labels, keyboard focus outlines, "
    #     "and descriptive helper text."
    # )
    css = _load_stylesheet()
    st.markdown(f"<style>\n{css}\n</style>", unsafe_allow_html=True)

    all_models = sorted(ssms.config.model_config.keys())

    with st.sidebar, st.expander("Model Selection", expanded=True):
        if "torch_models_base_dir" not in st.session_state:
            st.session_state["torch_models_base_dir"] = _default_base_dir()

        base_dir = st.text_input(**ui.BASE_DIR.kwargs(key="torch_models_base_dir"))
        # One scan per rerun, shared by model selection and loading; the next
        # rerun scans again so new checkpoints are still picked up.
        directories = model_directories(base_dir)
        detected_models = sorted(directories)

        if detected_models:
            default_model = "ddm" if "ddm" in detected_models else detected_models[0]
            model = st.selectbox(
                **ui.MODEL_DETECTED.kwargs(
                    options=detected_models,
                    index=detected_models.index(default_model),
                )
            )
            st.caption("Models detected on disk: " + ", ".join(detected_models))
        else:
            default_model = "ddm" if "ddm" in all_models else all_models[0]
            model = st.selectbox(
                **ui.MODEL_ANY.kwargs(
                    options=all_models,
                    index=all_models.index(default_model),
                )
            )
            st.warning(
                "No valid model folders found in the selected base directory. "
                "Set a folder containing per-model subdirectories with both "
                "*state_dict* and *network_config* files."
            )

    try:
        loaded = _load_predictor(base_dir, model, directories)
    except Exception as exc:  # pragma: no cover - Streamlit interactive path
        st.error(str(exc))
        st.stop()

    for state_dict_path, error in loaded.skipped:
        st.warning(
            f"Skipped {state_dict_path.name}, which did not load ({error}); "
            "training may still be writing it. Showing the previous run, "
            f"{loaded.state_dict_path.name}."
        )
    predictor = loaded.predictor
    bounds = model_bounds(model, data_details_path(loaded.state_dict_path))
    if not bounds.from_training_run:
        st.info(
            "This run's training bounds were not found, so the parameter bounds "
            "below are ssm-simulators' defaults for the model; the network's "
            "training domain is unknown."
        )

    kde_view, manifold_view = st.tabs(["KDE vs LAN", "3D Manifold"])

    with kde_view:
        _kde_tab(model, predictor, bounds)

    with manifold_view:
        _manifold_tab(model, predictor, bounds)


if __name__ == "__main__":
    run()
