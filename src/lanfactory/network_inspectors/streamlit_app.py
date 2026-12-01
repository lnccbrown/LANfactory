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
from lanfactory.network_inspectors.chrome import (
    eyebrow_html,
    footer_html,
    header_html,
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
    default_parameters,
    make_parameter_df,
    missing_parameters,
    model_bounds,
    sweep_bound_problems,
    sweep_bounds,
)
from lanfactory.network_inspectors.plotting import (
    PYPLOT_LOCK,
    build_kde_vs_lan_figure,
    build_manifold_figure,
)


def _package_file(name: str) -> bytes:
    """Read a file shipped with this package, falling back to the source tree."""
    try:
        return files("lanfactory.network_inspectors").joinpath(name).read_bytes()
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        return Path(__file__).resolve().parent.joinpath(name).read_bytes()


def _load_stylesheet() -> str:
    """Load Streamlit CSS from package data with local-file fallback."""
    return _package_file("styles.css").decode("utf-8")


# Artifact paths and modification times: identifies one version of a run.
ArtifactKey = tuple[str, int, str, int]


@dataclass(frozen=True)
class LoadedNetwork:
    """The predictor of the run that loaded, and the newer runs that did not.

    ``key`` identifies the loaded network across reruns; unlike the predictor's
    ``id()``, it cannot be reused by a different network after this one is
    evicted from the cache and freed.
    """

    predictor: Callable
    state_dict_path: Path
    key: ArtifactKey
    skipped: tuple[tuple[Path, str], ...] = ()


def _artifact_key(state_dict_path: Path, network_config_path: Path) -> ArtifactKey:
    return (
        str(state_dict_path),
        state_dict_path.stat().st_mtime_ns,
        str(network_config_path),
        network_config_path.stat().st_mtime_ns,
    )


def _load_predictor(
    base_dir: str,
    model: str,
    directories: dict[str, list[Path]] | None = None,
    failed: dict[ArtifactKey, str] | None = None,
) -> LoadedNetwork:
    """Load the newest run that loads, re-resolving artifacts every call.

    Resolution happens outside the resource cache and the cache key includes
    the artifact paths and modification times, so a newly finished training run
    (or a replaced checkpoint) is picked up instead of serving stale weights.
    A checkpoint that fails to load, e.g. one training is still writing, is
    skipped for the next older run. ``failed`` remembers such failures by
    artifact key, so a rerun does not load the same files again; a rewritten
    checkpoint has a new key and is tried again. ``directories`` reuses a
    discovery scan.
    """
    failed = {} if failed is None else failed
    skipped: list[tuple[Path, str]] = []
    for state_dict_path, network_config_path in resolve_model_candidates(
        base_dir, model, directories
    ):
        key = _artifact_key(state_dict_path, network_config_path)
        if key in failed:
            skipped.append((state_dict_path, failed[key]))
            continue
        try:
            predictor = _load_predictor_cached(
                model=model,
                state_dict_path=key[0],
                network_config_path=key[2],
                artifact_mtimes=(key[1], key[3]),
            )
        except Exception as exc:
            failed[key] = f"{type(exc).__name__}: {exc}"
            skipped.append((state_dict_path, failed[key]))
            continue
        return LoadedNetwork(predictor, state_dict_path, key, tuple(skipped))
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


# A broad base directory is slow to walk, so the scan is not repeated on every
# widget change. New runs in known model directories are found at once (their
# files are listed each rerun); new model directories within the TTL.
_SCAN_TTL_S = 10


@st.cache_data(ttl=_SCAN_TTL_S, show_spinner=False)
def _scan_model_directories(base_dir: str) -> dict[str, list[Path]]:
    return model_directories(base_dir)


_KDE_RESULT = "kde_result"
_MANIFOLD_RESULT = "manifold_result"
_FAILED_LOADS = "failed_checkpoint_loads"
_STALE_RESULT_NOTE = (
    "Settings changed since this result was computed. Click Run to update it."
)


def _stored_result(key: str, model: str, network: LoadedNetwork) -> dict | None:
    """Return the stored result if it was computed for this model and network."""
    result = st.session_state.get(key)
    if result is None or result["inputs"][:2] != (model, network.key):
        return None
    return result


def _default_base_dir() -> str:
    candidates = [Path("data/torch_models"), Path("../data/torch_models")]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return "data/torch_models"


def _kde_tab(model: str, network: LoadedNetwork, bounds: ModelBounds) -> None:
    st.markdown(eyebrow_html("Compare"), unsafe_allow_html=True)
    st.subheader("KDE vs LAN likelihoods")
    seed = st.number_input(**ui.SEED.kwargs())
    parameter_col, samples_col, reps_col = st.columns(3)
    n_parameter_sets = parameter_col.slider(**ui.PARAMETER_SETS.kwargs())
    n_samples = samples_col.slider(**ui.SIMULATOR_SAMPLES.kwargs())
    n_reps = reps_col.slider(**ui.KDE_REPETITIONS.kwargs())

    grid_col, plot_col = st.columns(2)
    with grid_col, grid_col.expander("KDE grid", expanded=True):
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
    try:
        parameter_df = make_parameter_df(
            model=model, n_rows=n_parameter_sets, seed=seed, config=bounds.config
        )
    except Exception as exc:
        st.error(f"Could not sample parameter vectors: {exc}")
        return
    st.caption("Generated parameter vectors")
    st.dataframe(parameter_df, width="content")

    # Results live in session state so changing a widget after a run does not
    # wipe the chart. Plot options apply to the stored result directly; any
    # other change is flagged until the next run.
    inputs = (
        model,
        network.key,
        # The sampled vectors themselves, not just the seed: they also depend
        # on the bounds, which change when the run's data details appear.
        tuple(map(tuple, parameter_df.to_numpy().tolist())),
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
                    torch_mlp_predict=network.predictor,
                    n_samples=n_samples,
                    n_reps=n_reps,
                    grid=grid_spec,
                )
        except Exception as exc:  # the network or simulator can raise anything
            st.error(f"KDE vs LAN failed: {exc}")
            return
        st.session_state[_KDE_RESULT] = {"inputs": inputs, "comparison": comparison}

    result = _stored_result(_KDE_RESULT, model, network)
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
    # Rendering reads pyplot's global state too, so it stays under the lock.
    with PYPLOT_LOCK:
        fig = build_kde_vs_lan_figure(comparison, plot_cfg)
        try:
            st.pyplot(fig, clear_figure=True, width=ui.KDE_FIGURE_DISPLAY_WIDTH_PX)
        finally:
            plt.close(fig)
    st.caption(
        "KDE vs LAN chart. X-axis is signed reaction time and y-axis is "
        "likelihood. Blue curves are KDE estimates and the red curve is the LAN output."
    )


def _manifold_tab(model: str, network: LoadedNetwork, bounds: ModelBounds) -> None:
    st.markdown(eyebrow_html("Explore"), unsafe_allow_html=True)
    st.subheader("LAN manifold")
    params = list(bounds.config["params"])

    with st.expander("Manifold grid", expanded=True):
        n_rt_steps = st.slider(**ui.MANIFOLD_RT_STEPS.kwargs())
        max_rt = st.slider(**ui.MANIFOLD_MAX_RT.kwargs())

    # Base vector and swept parameter come first so the sweep range below can
    # resolve dependent bounds (full_ddm_rv: st <= t) against the edited values.
    st.caption("Base parameter vector")
    # float: some ssms defaults are ints, which would make the column integer-only.
    base_parameter_df = pd.DataFrame(
        [default_parameters(model, bounds.config)], columns=params, dtype=float
    )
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
        network.key,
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
                    torch_mlp_predict=network.predictor,
                    grid=grid_spec,
                )
        except Exception as exc:  # the network can raise anything
            st.error(f"Manifold failed: {exc}")
            return
        st.session_state[_MANIFOLD_RESULT] = {
            "inputs": inputs,
            "computation": computation,
        }

    result = _stored_result(_MANIFOLD_RESULT, model, network)
    if result is None:
        return
    if result["inputs"] != inputs:
        st.info(_STALE_RESULT_NOTE)
    computation = result["computation"]
    fig = build_manifold_figure(computation, plot_cfg)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "3D manifold chart. X-axis is signed reaction time, y-axis is the swept "
        "parameter value, and z-axis is likelihood."
    )
    st.caption("Computed manifold table")
    st.dataframe(computation.manifold, width="content")


def run() -> None:
    """Render the Streamlit app."""
    st.set_page_config(
        page_title="Network inspectors · LANfactory",
        page_icon=_package_file("assets/favicon.png"),
        layout="wide",
    )
    css = _load_stylesheet()
    st.markdown(f"<style>\n{css}\n</style>", unsafe_allow_html=True)
    st.html(header_html(_package_file("assets/navlogo.png")))
    st.write(
        "Inspect trained LAN likelihood behavior with KDE comparisons and manifold plots."
    )
    st.caption(
        "Network inspectors currently support Torch models only. "
        "Each model needs a state dict (.pt) and network config (.pickle)."
    )

    all_models = sorted(ssms.config.model_config.keys())

    with st.sidebar, st.expander("Model selection", expanded=True):
        if "torch_models_base_dir" not in st.session_state:
            st.session_state["torch_models_base_dir"] = _default_base_dir()

        base_dir = st.text_input(**ui.BASE_DIR.kwargs(key="torch_models_base_dir"))
        # One (cached) scan, shared by model selection and loading.
        directories = _scan_model_directories(base_dir)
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
        loaded = _load_predictor(
            base_dir,
            model,
            directories,
            st.session_state.setdefault(_FAILED_LOADS, {}),
        )
    except Exception as exc:  # pragma: no cover - Streamlit interactive path
        st.error(str(exc))
        st.stop()

    for state_dict_path, error in loaded.skipped:
        st.warning(
            f"Skipped {state_dict_path.name}, which did not load ({error}); "
            "training may still be writing it. Showing the previous run, "
            f"{loaded.state_dict_path.name}."
        )
    bounds = model_bounds(model, data_details_path(loaded.state_dict_path))
    if not bounds.from_training_run:
        st.info(
            "This run's training bounds were not found, so the parameter bounds "
            "below are ssm-simulators' defaults for the model; the network's "
            "training domain is unknown."
        )

    kde_view, manifold_view = st.tabs(["KDE vs LAN", "3D Manifold"])

    with kde_view:
        _kde_tab(model, loaded, bounds)

    with manifold_view:
        _manifold_tab(model, loaded, bounds)

    st.html(footer_html())


if __name__ == "__main__":
    run()
