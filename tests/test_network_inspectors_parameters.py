"""Tests for network inspector parameter sampling and sweep bounds."""

import pickle

import numpy as np
import pandas as pd
import pytest
import ssms

from lanfactory.network_inspectors.parameters import (
    default_parameters,
    make_parameter_df,
    missing_parameters,
    model_bounds,
    out_of_bounds,
    sweep_bound_problems,
    sweep_bounds,
)


@pytest.mark.parametrize("model", sorted(ssms.config.model_config))
def test_make_parameter_df_respects_bounds_for_every_model(model):
    config = ssms.config.model_config[model]
    df = make_parameter_df(model=model, n_rows=50, seed=0)

    assert list(df.columns) == list(config["params"])
    for param in config["params"]:
        lower, upper = config["param_bounds_dict"][param]
        lower = df[lower] if isinstance(lower, str) else lower
        upper = df[upper] if isinstance(upper, str) else upper
        assert np.all((df[param] >= lower - 1e-6) & (df[param] <= upper + 1e-6))


def test_sweep_bounds_resolves_dependent_endpoint():
    config = ssms.config.model_config["full_ddm_rv"]
    t_default = config["default_params"][config["params"].index("t")]

    assert sweep_bounds("full_ddm_rv", "st") == pytest.approx((0.001, t_default))
    assert sweep_bounds("full_ddm_rv", "v") == pytest.approx((-3.0, 3.0))


@pytest.mark.parametrize(
    ("model", "larger", "smaller"),
    [("lba2", "b", "A"), ("lba3", "b", "A"), ("lba_angle_3", "a", "z")],
)
def test_make_parameter_df_applies_sampling_constraints(model, larger, smaller):
    df = make_parameter_df(model=model, n_rows=200, seed=0)

    assert np.all(df[larger] >= df[smaller])


def test_sweep_bounds_resolves_against_edited_base_vector():
    assert sweep_bounds("full_ddm_rv", "st", {"t": 1.5}) == pytest.approx((0.001, 1.5))


@pytest.mark.parametrize("cleared", [np.nan, None])
def test_missing_parameters_flags_cleared_cells(cleared):
    row = pd.DataFrame([{"v": 0.5, "a": cleared, "z": 0.5, "t": 0.3}])

    assert missing_parameters(row, ["v", "a", "z", "t"]) == ["a"]


def test_missing_parameters_accepts_complete_row():
    row = pd.DataFrame(
        [ssms.config.model_config["ddm"]["default_params"]],
        columns=ssms.config.model_config["ddm"]["params"],
    )

    assert missing_parameters(row, ssms.config.model_config["ddm"]["params"]) == []


def test_out_of_bounds_reports_parameters_outside_training_bounds():
    lower, upper = sweep_bounds("ddm", "a")

    outside = out_of_bounds("ddm", {"v": 0.0, "a": upper + 1.0})

    assert outside == {"a": (lower, upper)}


def test_out_of_bounds_resolves_dependent_bounds_against_values():
    defaults = dict(
        zip(
            ssms.config.model_config["full_ddm_rv"]["params"],
            ssms.config.model_config["full_ddm_rv"]["default_params"],
            strict=True,
        )
    )
    values = {**defaults, "t": 0.3, "st": 0.35}  # st must not exceed t

    assert set(out_of_bounds("full_ddm_rv", values)) == {"st"}
    assert out_of_bounds("full_ddm_rv", {**values, "st": 0.1}) == {}


def _full_ddm_rv(**overrides):
    config = ssms.config.model_config["full_ddm_rv"]
    values = dict(zip(config["params"], config["default_params"], strict=True))
    return {**values, **overrides}


def test_sweep_bound_problems_checks_dependent_bounds_along_the_sweep():
    base = _full_ddm_rv(t=1.0, st=0.3)

    # st <= t holds at every swept t, although the t default (0.25) is below st.
    assert sweep_bound_problems("full_ddm_rv", "t", base, 0.5, 2.0) == []
    # Sweeping t down to 0.25 crosses below st.
    problems = sweep_bound_problems("full_ddm_rv", "t", base, 0.25, 2.0)
    assert len(problems) == 1
    assert problems[0].startswith("st = 0.3")


def test_sweep_bound_problems_reports_sweep_outside_bounds():
    lower, upper = sweep_bounds("ddm", "a")
    base = dict(
        zip(
            ssms.config.model_config["ddm"]["params"],
            ssms.config.model_config["ddm"]["default_params"],
            strict=True,
        )
    )

    assert sweep_bound_problems("ddm", "a", base, lower, upper) == []
    assert sweep_bound_problems("ddm", "a", base, lower, upper + 1) == [
        f"a sweep {lower:g} to {upper + 1:g} (bounds {lower:g} to {upper:g})"
    ]


def _defaults(model):
    config = ssms.config.model_config[model]
    return dict(zip(config["params"], config["default_params"], strict=True))


def test_sweep_bound_problems_flags_broken_lba_ordering():
    base = {**_defaults("lba2"), "A": 0.3, "b": 0.5}

    assert sweep_bound_problems("lba2", "v0", base, 0.5, 1.0) == []
    # b swept below A at the low end.
    assert sweep_bound_problems("lba2", "b", base, 0.2, 0.9) == [
        "b must exceed A at b = 0.2"
    ]
    # Fixed b already below A.
    flipped = {**base, "A": 0.6}
    assert "b must exceed A" in sweep_bound_problems("lba2", "v0", flipped, 0.5, 1.0)


def test_sweep_bound_problems_ignores_transforms_that_only_rescale():
    """lba_3_vs_constraint normalizes its drifts (no constraint) and orders a > z."""
    base = _defaults("lba_3_vs_constraint")

    # Drifts that do not sum to 1 are rescaled by ssms, not out of the domain.
    assert sweep_bound_problems("lba_3_vs_constraint", "v0", base, 0.1, 0.9) == []
    # The swap constraint next to it is still checked.
    flipped = {**base, "a": 0.3, "z": 0.4}
    assert sweep_bound_problems("lba_3_vs_constraint", "v0", flipped, 0.1, 0.9) == [
        "a must exceed z"
    ]


def test_sweep_bound_problems_skips_orderings_it_cannot_evaluate():
    """An ordering on a parameter missing from the base vector is not judged."""
    base = {**_defaults("lba_3_vs_constraint"), "a": 0.3, "z": 0.4}
    del base["z"]

    assert sweep_bound_problems("lba_3_vs_constraint", "v0", base, 0.1, 0.9) == []


def _data_details(tmp_path, model_config):
    path = tmp_path / "run_data_details.pickle"
    with open(path, "wb") as file:
        pickle.dump({"train_data_model_config": model_config}, file)
    return path


# ddm trained on a narrower v and a than the ssms registry allows.
DDM_TRAINING_CONFIG = {
    "name": "ddm",
    "params": ["v", "a", "z", "t"],
    "param_bounds": [[-1.0, 0.5, 0.1, 0.0], [1.0, 1.5, 0.9, 2.0]],
}


def test_model_bounds_use_the_runs_training_bounds(tmp_path):
    bounds = model_bounds("ddm", _data_details(tmp_path, DDM_TRAINING_CONFIG))

    assert bounds.from_training_run
    assert bounds.config["param_bounds_dict"]["v"] == (-1.0, 1.0)
    assert bounds.config["param_bounds_dict"]["a"] == (0.5, 1.5)
    assert sweep_bounds("ddm", "v", config=bounds.config) == (-1.0, 1.0)
    df = make_parameter_df("ddm", n_rows=200, seed=0, config=bounds.config)
    assert df["v"].between(-1.0, 1.0).all()


def test_sweep_problems_use_the_runs_training_bounds(tmp_path):
    """A sweep inside the registry bounds can still leave the training domain."""
    bounds = model_bounds("ddm", _data_details(tmp_path, DDM_TRAINING_CONFIG))
    base = {"v": 0.0, "a": 1.0, "z": 0.5, "t": 0.3}

    assert sweep_bound_problems("ddm", "v", base, -2.0, 2.0) == []
    assert sweep_bound_problems("ddm", "v", base, -2.0, 2.0, bounds.config) == [
        "v sweep -2 to 2 (bounds -1 to 1)"
    ]


def test_model_bounds_keep_dependent_registry_endpoints(tmp_path):
    """Positional bounds cannot say full_ddm_rv's st is bounded by t."""
    registry = ssms.config.model_config["full_ddm_rv"]
    named = registry["param_bounds_dict"]
    lower = [named[param][0] for param in registry["params"]]
    upper = [0.25 if param == "st" else named[param][1] for param in registry["params"]]
    saved = {"params": list(registry["params"]), "param_bounds": [lower, upper]}

    bounds = model_bounds("full_ddm_rv", _data_details(tmp_path, saved))

    assert bounds.from_training_run
    assert (
        bounds.config["param_bounds_dict"]["st"] == registry["param_bounds_dict"]["st"]
    )


@pytest.mark.parametrize(
    "saved",
    [
        None,  # no data-details file
        {"params": ["v", "a", "z"], "param_bounds": [[0, 0, 0], [1, 1, 1]]},
        {"params": ["v", "a", "z", "t"]},  # no bounds saved
        "not a mapping",
        {  # a bound that is not a (lower, upper) pair
            "params": ["v", "a", "z", "t"],
            "param_bounds": {
                "v": (-1.0, 0.0, 1.0),
                "a": (0.5, 1.5),
                "z": (0.1, 0.9),
                "t": (0.0, 2.0),
            },
        },
    ],
)
def test_model_bounds_fall_back_to_the_registry(tmp_path, saved):
    path = None if saved is None else _data_details(tmp_path, saved)

    bounds = model_bounds("ddm", path)

    assert not bounds.from_training_run
    assert bounds.config == ssms.config.model_config["ddm"]


def test_model_bounds_read_bounds_saved_by_name(tmp_path):
    saved = {
        "params": ["v", "a", "z", "t"],
        "param_bounds": {
            "v": (-1.0, 1.0),
            "a": (0.5, 1.5),
            "z": (0.1, 0.9),
            "t": (0.0, 2.0),
        },
    }

    bounds = model_bounds("ddm", _data_details(tmp_path, saved))

    assert bounds.from_training_run
    assert bounds.config["param_bounds_dict"]["v"] == (-1.0, 1.0)


def test_model_bounds_keep_an_endpoint_saved_as_a_parameter_name(tmp_path):
    """A by-name save can bound st by t, as the registry does; that is kept."""
    registry = ssms.config.model_config["full_ddm_rv"]
    saved_bounds = dict(registry["param_bounds_dict"])
    saved_bounds["v"] = (-1.0, 1.0)  # narrower than the registry
    saved = {"params": list(registry["params"]), "param_bounds": saved_bounds}

    bounds = model_bounds("full_ddm_rv", _data_details(tmp_path, saved))

    assert bounds.from_training_run
    assert bounds.config["param_bounds_dict"]["v"] == (-1.0, 1.0)
    assert bounds.config["param_bounds_dict"]["st"][1] == "t"


def test_model_bounds_fall_back_when_the_file_does_not_load(tmp_path):
    path = tmp_path / "run_data_details.pickle"
    path.write_bytes(b"truncated")

    assert not model_bounds("ddm", path).from_training_run


@pytest.mark.parametrize("model", sorted(ssms.config.model_config))
def test_default_parameters_lie_inside_the_bounds_for_every_model(model):
    """Some registry defaults are out of bounds (e.g. conflict_gamma theta)."""
    values = default_parameters(model)

    assert list(values) == list(ssms.config.model_config[model]["params"])
    assert out_of_bounds(model, values) == {}


def test_default_parameters_follow_the_runs_training_bounds(tmp_path):
    saved = {
        "params": ["v", "a", "z", "t"],
        "param_bounds": [[0.5, 1.5, 0.1, 0.0], [1.0, 2.5, 0.9, 2.0]],
    }
    bounds = model_bounds("ddm", _data_details(tmp_path, saved))

    values = default_parameters("ddm", bounds.config)

    assert values["v"] == 0.5
    assert values["a"] == 1.5
