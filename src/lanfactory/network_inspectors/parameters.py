"""Parameter vectors and sweep ranges for the network inspector UI."""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import ssms
from ssms.config import ModelConfigBuilder
from ssms.dataset_generators.parameter_samplers import UniformParameterSampler
from ssms.transforms.sampling.swap import SwapIfLessConstraint


@dataclass(frozen=True)
class ModelBounds:
    """The model config whose bounds the inspector samples and checks against.

    ``from_training_run`` is True when the bounds come from the run's own
    training data, False when they are the ssms registry defaults because the
    run's were not found (its training domain is then unknown).
    """

    config: Mapping[str, Any]
    from_training_run: bool


def model_bounds(model: str, data_details: Path | None) -> ModelBounds:
    """Return the bounds a run was trained on, or the registry's as a fallback.

    ``data_details`` is the run's data-details pickle (see
    ``discovery.data_details_path``). Its ``train_data_model_config`` carries
    the training data's bounds, positional (``[lower, upper]``) or by name;
    they replace the registry bounds. A positional bound cannot name another
    parameter, so a registry endpoint that does (``full_ddm_rv``: ``st <= t``)
    is kept.
    """
    registry = ssms.config.model_config[model]
    saved = _saved_model_config(data_details)
    bounds = _saved_bounds(saved, registry) if saved is not None else None
    if bounds is None:
        return ModelBounds(config=registry, from_training_run=False)
    return ModelBounds(
        config={**registry, "param_bounds_dict": bounds}, from_training_run=True
    )


def _saved_model_config(data_details: Path | None) -> Mapping[str, Any] | None:
    if data_details is None:
        return None
    try:
        with open(data_details, "rb") as file:
            # Same trust as the run's network config, which is a pickle too.
            details = pickle.load(file)
        saved = details["train_data_model_config"]
    except Exception:  # unreadable or older format: fall back to the registry
        return None
    return saved if isinstance(saved, Mapping) else None


def _saved_bounds(
    saved: Mapping[str, Any], registry: Mapping[str, Any]
) -> dict[str, tuple[float | str, float | str]] | None:
    params = list(registry["params"])
    if list(saved.get("params", [])) != params:
        return None
    saved_bounds = saved.get("param_bounds_dict") or saved.get("param_bounds")
    try:
        if isinstance(saved_bounds, Mapping):
            pairs = [tuple(saved_bounds[param]) for param in params]
        else:
            lower, upper = saved_bounds  # type: ignore[misc]
            pairs = list(zip(lower, upper, strict=True))
    except (KeyError, TypeError, ValueError):
        return None
    if len(pairs) != len(params) or any(len(pair) != 2 for pair in pairs):
        return None
    registry_bounds = registry["param_bounds_dict"]
    return {
        param: (
            _endpoint(registry_bounds[param][0], low),
            _endpoint(registry_bounds[param][1], high),
        )
        for param, (low, high) in zip(params, pairs, strict=True)
    }


def _endpoint(registry_endpoint: float | str, saved: float | str) -> float | str:
    """Use the saved endpoint, keeping a parameter name from either side."""
    if isinstance(saved, str):
        return saved
    if isinstance(registry_endpoint, str):
        return registry_endpoint
    return float(saved)


def _config(model: str, config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return ssms.config.model_config[model] if config is None else config


def make_parameter_df(
    model: str, n_rows: int, seed: int, config: Mapping[str, Any] | None = None
) -> pd.DataFrame:
    """Sample parameter vectors within the model bounds.

    Mirrors how ssms samples training data: ``param_bounds_dict`` with the
    dependency-aware sampler (``full_ddm_rv`` bounds ``st`` by ``t``, which the
    positional ``param_bounds`` cannot express) plus the model's sampling
    transforms (e.g. LBA swaps ``b``/``A`` so ``b >= A``). Without them, the
    inspector would test networks on parameter sets they were never trained on.
    ``config`` replaces the registry config, e.g. ``model_bounds(...).config``.
    """
    config = _config(model, config)
    sampler = UniformParameterSampler(
        param_space=config["param_bounds_dict"],
        constraints=ModelConfigBuilder.get_sampling_transforms(config),
    )
    samples = sampler.sample(n_samples=n_rows, rng=np.random.default_rng(seed))
    return pd.DataFrame({param: samples[param] for param in config["params"]})


def sweep_bounds(
    model: str,
    param: str,
    base_values: Mapping[str, float] | None = None,
    config: Mapping[str, Any] | None = None,
) -> tuple[float, float]:
    """Return numeric bounds for ``param``, resolving named endpoints.

    An endpoint may name another parameter (``full_ddm_rv``: ``st`` in
    ``(0.001, "t")``). It is resolved against ``base_values`` (the base
    parameter vector the sweep runs from), falling back to the model defaults.
    """
    config = _config(model, config)
    values = dict(zip(config["params"], config["default_params"], strict=True))
    if base_values is not None:
        values.update(base_values)
    lower, upper = config["param_bounds_dict"][param]

    def resolve(endpoint: float | str) -> float:
        return float(values[endpoint] if isinstance(endpoint, str) else endpoint)

    return resolve(lower), resolve(upper)


def default_parameters(
    model: str, config: Mapping[str, Any] | None = None
) -> dict[str, float]:
    """Return the model's default parameter vector, moved into its bounds.

    Some ssms defaults lie outside the model's own bounds (e.g. theta in the
    ``*_conflict_gamma_no_bias`` models), and a run's training bounds can be
    narrower still. Each value is clamped in parameter order, so a bound that
    names an earlier parameter (``full_ddm_rv``: ``st <= t``) uses its clamped
    value.
    """
    config = _config(model, config)
    values = {
        param: float(value)
        for param, value in zip(config["params"], config["default_params"], strict=True)
    }
    for param in config["params"]:
        lower, upper = sweep_bounds(model, param, values, config)
        values[param] = min(max(values[param], lower), upper)
    return values


def missing_parameters(row: pd.DataFrame, params: list[str]) -> list[str]:
    """Return the parameters whose first-row value is empty or not finite.

    ``st.data_editor`` turns a cleared numeric cell into ``NaN`` (or ``None``),
    which ``float()`` accepts silently and the network would evaluate.
    """
    values = pd.to_numeric(row[params].iloc[0], errors="coerce")
    return [param for param in params if not np.isfinite(values[param])]


def out_of_bounds(
    model: str,
    values: Mapping[str, float],
    config: Mapping[str, Any] | None = None,
) -> dict[str, tuple[float, float]]:
    """Return the parameters in ``values`` outside the model's training bounds.

    Maps each offending parameter to its ``(lower, upper)`` bounds, resolved
    against ``values`` so dependent bounds (``full_ddm_rv``: ``st <= t``) use
    the vector being checked. Outside these bounds the network extrapolates.
    """
    outside = {}
    for param, value in values.items():
        lower, upper = sweep_bounds(model, param, values, config)
        if not lower <= value <= upper:
            outside[param] = (lower, upper)
    return outside


def sweep_bound_problems(
    model: str,
    vary_param: str,
    base_values: Mapping[str, float],
    sweep_min: float,
    sweep_max: float,
    config: Mapping[str, Any] | None = None,
) -> list[str]:
    """Describe each manifold input outside the model's training domain.

    Fixed parameters are checked with the swept one at both sweep endpoints: a
    bound may name the swept parameter (``full_ddm_rv``: ``st <= t``), and such
    a bound is that parameter's value, so the endpoints cover every point in
    between. Returns an empty list when the whole sweep stays in bounds.
    """
    outside: dict[str, tuple[float, float]] = {}
    for endpoint in (sweep_min, sweep_max):
        values = {**base_values, vary_param: endpoint}
        for param, bounds in out_of_bounds(model, values, config).items():
            if param != vary_param:
                outside.setdefault(param, bounds)
    problems = [
        f"{param} = {base_values[param]:g} (bounds {lo:g} to {hi:g})"
        for param, (lo, hi) in outside.items()
    ]
    lower, upper = sweep_bounds(model, vary_param, base_values, config)
    if sweep_min < lower or sweep_max > upper:
        problems.append(
            f"{vary_param} sweep {sweep_min:g} to {sweep_max:g} "
            f"(bounds {lower:g} to {upper:g})"
        )
    problems.extend(
        _ordering_problems(model, vary_param, base_values, sweep_min, sweep_max, config)
    )
    return problems


def _ordering_problems(
    model: str,
    vary_param: str,
    base_values: Mapping[str, float],
    sweep_min: float,
    sweep_max: float,
    config: Mapping[str, Any] | None = None,
) -> list[str]:
    """Describe broken ordering constraints from the model's sampling transforms.

    ssms trains on vectors where e.g. LBA's ``b > A`` holds: its sampler swaps
    the pair otherwise (``SwapIfLessConstraint``). Vectors breaking the order
    are outside the training data even when each value is within its bounds.
    The order is linear in the swept value, so checking both endpoints covers
    the sweep. Other transforms (e.g. drift normalization) rescale values
    rather than constrain them and are not checked.
    """
    config = _config(model, config)
    problems = []
    for transform in ModelConfigBuilder.get_sampling_transforms(config):
        if not isinstance(transform, SwapIfLessConstraint):
            continue
        high, low = transform.param_a, transform.param_b
        if high not in base_values or low not in base_values:
            continue
        for endpoint in (sweep_min, sweep_max):
            values = {**base_values, vary_param: endpoint}
            if values[high] <= values[low]:
                where = (
                    f" at {vary_param} = {endpoint:g}"
                    if vary_param in (high, low)
                    else ""
                )
                problems.append(f"{high} must exceed {low}{where}")
                break
    return problems
