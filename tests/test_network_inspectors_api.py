"""Tests for network inspector API validation."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from lanfactory.network_inspectors import PlotConfig, api


def _predictor(batch: np.ndarray) -> np.ndarray:
    return np.zeros((batch.shape[0], 1), dtype=np.float32)


def test_kde_vs_lan_rejects_empty_parameter_frame():
    with pytest.raises(ValueError, match="at least one parameter vector"):
        api.kde_vs_lan_likelihoods(pd.DataFrame(), "ddm", _predictor)


def test_kde_vs_lan_uses_model_parameter_order(monkeypatch):
    seen_params = []

    monkeypatch.setattr(api, "make_rt_choice_grid", lambda spec, grid: np.zeros((1, 2)))
    monkeypatch.setattr(
        api,
        "evaluate_network",
        lambda spec, params, grid: seen_params.append(params) or np.zeros(1),
    )
    monkeypatch.setattr(
        api, "simulate_ground_truth", lambda spec, params, n_samples: {}
    )
    monkeypatch.setattr(api, "evaluate_kde", lambda sim_out, grid: np.zeros(1))
    monkeypatch.setattr(api, "plot_kde_vs_lan", lambda comparison, cfg: None)

    parameter_df = pd.DataFrame(
        [{"extra": 99.0, "t": 0.3, "z": 0.5, "a": 1.5, "v": 0.2}]
    )

    api.kde_vs_lan_likelihoods(parameter_df, "ddm", _predictor, n_reps=1)

    np.testing.assert_array_equal(
        seen_params[0],
        np.array([0.2, 1.5, 0.5, 0.3], dtype=np.float32),
    )


def test_compute_kde_vs_lan_returns_contract(monkeypatch):
    # One rt per choice: the KDE has samples only at ddm's choices, -1 and 1.
    grid = np.array([[0.5, -1.0], [0.5, 1.0]])
    monkeypatch.setattr(api, "make_rt_choice_grid", lambda spec, grid_spec: grid)

    parameter_df = pd.DataFrame(
        [{"extra": 99.0, "t": 0.3, "z": 0.5, "a": 1.5, "v": 0.2}]
    )

    out = api.compute_kde_vs_lan_likelihoods(parameter_df, "ddm", _predictor, n_reps=2)

    assert out.grid.shape == (2, 2)
    assert len(out.rows) == 1
    assert out.rows[0].params.shape == (4,)
    assert len(out.rows[0].kdes) == 2


def test_kde_vs_lan_rejects_wrong_number_of_panel_titles(monkeypatch):
    """A title-count mismatch fails before any simulation is run."""

    def no_simulation(spec, params, n_samples):
        raise AssertionError("simulated before validating panel_titles")

    monkeypatch.setattr(api, "simulate_ground_truth", no_simulation)
    parameter_df = pd.DataFrame([{"v": 0.2, "a": 1.5, "z": 0.5, "t": 0.3}] * 2)

    with pytest.raises(ValueError, match="3 titles for 2 parameter vectors"):
        api.kde_vs_lan_likelihoods(
            parameter_df,
            "ddm",
            _predictor,
            plot=PlotConfig(panel_titles=["a", "b", "c"]),
        )


def test_kde_vs_lan_returns_figure_titled_with_each_rows_parameters(monkeypatch):
    grid = np.array([[0.5, -1.0], [0.5, 1.0]])
    monkeypatch.setattr(api, "make_rt_choice_grid", lambda spec, grid_spec: grid)
    plt.switch_backend("Agg")
    parameter_df = pd.DataFrame(
        [
            {"t": 0.3, "z": 0.5, "a": 1.5, "v": 0.2},
            {"t": 0.3, "z": 0.5, "a": 1.5, "v": -1.0},
        ]
    )

    fig = api.kde_vs_lan_likelihoods(
        parameter_df,
        "ddm",
        _predictor,
        n_reps=1,
        plot=PlotConfig(show=False, panel_titles="params"),
    )

    try:
        assert [ax.get_title() for ax in fig.axes if ax.axison] == [
            "v=0.2, a=1.5, z=0.5, t=0.3",
            "v=-1, a=1.5, z=0.5, t=0.3",
        ]
    finally:
        plt.close(fig)


def test_lan_manifold_validates_vary_dict():
    parameter_df = pd.DataFrame([{"v": 0.2, "a": 1.5, "z": 0.5, "t": 0.3}])

    with pytest.raises(ValueError, match="exactly one parameter"):
        api.lan_manifold(parameter_df, {}, "ddm", _predictor)

    with pytest.raises(ValueError, match="exactly one parameter"):
        api.lan_manifold(parameter_df, {"v": [0.1], "a": [1.0]}, "ddm", _predictor)

    with pytest.raises(ValueError, match="at least one value"):
        api.lan_manifold(parameter_df, {"v": []}, "ddm", _predictor)


def test_lan_manifold_normalizes_2d_parameter_array(monkeypatch):
    captured = {}

    def build_manifold_stub(spec, parameters, vary_name, vary_values, grid):
        captured["parameters"] = parameters
        return pd.DataFrame(
            {"rt": [1.0], "choice": [1], "vary": [0.2], "likelihood": [0.5]}
        )

    monkeypatch.setattr(api, "make_manifold_grid", lambda grid: np.zeros((1, 2)))
    monkeypatch.setattr(api, "build_manifold", build_manifold_stub)
    monkeypatch.setattr(api, "plot_manifold", lambda computation, cfg: None)

    api.lan_manifold(
        np.array([[0.2, 1.5, 0.5, 0.3]], dtype=np.float32),
        {"v": [0.2]},
        "ddm",
        _predictor,
    )

    np.testing.assert_array_equal(
        captured["parameters"],
        np.array([0.2, 1.5, 0.5, 0.3], dtype=np.float32),
    )


def test_lan_manifold_uses_first_row_of_a_parameter_frame(monkeypatch, caplog):
    """Extra rows are dropped with a log message; columns follow model order."""
    captured = {}

    def build_manifold_stub(spec, parameters, vary_name, vary_values, grid):
        captured["parameters"] = parameters
        return pd.DataFrame(
            {"rt": [1.0], "choice": [1], "vary": [0.2], "likelihood": [0.5]}
        )

    monkeypatch.setattr(api, "make_manifold_grid", lambda grid: np.zeros((1, 2)))
    monkeypatch.setattr(api, "build_manifold", build_manifold_stub)
    monkeypatch.setattr(api, "plot_manifold", lambda computation, cfg: None)
    # Columns out of model order, and a second row that must be ignored.
    parameter_df = pd.DataFrame(
        [
            {"t": 0.3, "z": 0.5, "a": 1.5, "v": 0.2},
            {"t": 9.0, "z": 9.0, "a": 9.0, "v": 9.0},
        ]
    )

    with caplog.at_level("INFO", logger=api.logger.name):
        api.lan_manifold(parameter_df, {"v": [0.2]}, "ddm", _predictor)

    np.testing.assert_array_equal(
        captured["parameters"],
        np.array([0.2, 1.5, 0.5, 0.3], dtype=np.float32),
    )
    assert "only the first row" in caplog.text


@pytest.mark.parametrize(
    "parameters",
    [
        [0.2, 1.5, 0.5, 0.3],
        pd.DataFrame([{"v": 0.2, "a": 1.5, "z": 0.5, "t": 0.3}]),
    ],
    ids=["1d-vector", "one-row-frame"],
)
def test_lan_manifold_accepts_a_single_parameter_vector(monkeypatch, parameters):
    captured = {}

    def build_manifold_stub(spec, parameters, vary_name, vary_values, grid):
        captured["parameters"] = parameters
        return pd.DataFrame(
            {"rt": [1.0], "choice": [1], "vary": [0.2], "likelihood": [0.5]}
        )

    monkeypatch.setattr(api, "make_manifold_grid", lambda grid: np.zeros((1, 2)))
    monkeypatch.setattr(api, "build_manifold", build_manifold_stub)
    monkeypatch.setattr(api, "plot_manifold", lambda computation, cfg: None)

    api.lan_manifold(parameters, {"v": [0.2]}, "ddm", _predictor)

    np.testing.assert_array_equal(
        captured["parameters"],
        np.array([0.2, 1.5, 0.5, 0.3], dtype=np.float32),
    )


@pytest.mark.parametrize("missing", ["parameter_df", "model", "torch_mlp_predict"])
def test_compute_kde_vs_lan_requires_every_input(missing):
    inputs = {
        "parameter_df": pd.DataFrame([{"v": 0.2, "a": 1.5, "z": 0.5, "t": 0.3}]),
        "model": "ddm",
        "torch_mlp_predict": _predictor,
        missing: None,
    }

    with pytest.raises(ValueError, match="are required"):
        api.compute_kde_vs_lan_likelihoods(**inputs)


def test_lan_manifold_rejects_empty_parameter_array():
    with pytest.raises(ValueError, match="at least one row"):
        api.lan_manifold(
            np.empty((0, 4), dtype=np.float32), {"v": [0.2]}, "ddm", _predictor
        )


def test_compute_lan_manifold_returns_contract(monkeypatch):
    monkeypatch.setattr(api, "make_manifold_grid", lambda grid: np.zeros((3, 2)))
    monkeypatch.setattr(
        api,
        "build_manifold",
        lambda spec, parameters, vary_name, vary_values, grid: pd.DataFrame(
            {
                "rt": [1.0],
                "choice": [1],
                "vary": [0.2],
                "likelihood": [0.5],
            }
        ),
    )

    out = api.compute_lan_manifold(
        parameter_df=np.array([[0.2, 1.5, 0.5, 0.3]], dtype=np.float32),
        vary_dict={"v": [0.2]},
        model="ddm",
        torch_mlp_predict=_predictor,
    )

    assert out.vary_name == "v"
    assert out.grid.shape == (3, 2)
    assert list(out.manifold.columns) == ["rt", "choice", "vary", "likelihood"]


def test_lan_manifold_rejects_wrong_parameter_shape():
    with pytest.raises(ValueError, match="Expected one parameter vector"):
        api.lan_manifold(
            np.array([[0.2, 1.5, 0.5]], dtype=np.float32),
            {"v": [0.2]},
            "ddm",
            _predictor,
        )
