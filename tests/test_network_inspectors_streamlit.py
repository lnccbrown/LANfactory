"""Tests for network inspector Streamlit predictor loading."""

import os
import pickle
from pathlib import Path

import pytest

from lanfactory.network_inspectors import streamlit_app
from lanfactory.network_inspectors.streamlit_app import (
    _load_predictor,
    _load_predictor_cached,
)


def _add_model_artifacts(model_dir: Path, state_name: str, config_name: str) -> None:
    model_dir.mkdir(parents=True)
    (model_dir / state_name).touch()
    (model_dir / config_name).touch()


RUN_A = "a" * 32
RUN_B = "b" * 32


def test_load_predictor_picks_up_newer_run(tmp_path, monkeypatch):
    loaded = []
    monkeypatch.setattr(
        streamlit_app,
        "get_torch_mlp",
        lambda model_file_path, **_: loaded.append(model_file_path) or len(loaded),
    )
    _load_predictor_cached.clear()
    model_dir = tmp_path / "lan" / "ddm"
    _add_model_artifacts(
        model_dir,
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
        f"{RUN_A}_lan_ddm_network_config.pickle",
    )

    first = _load_predictor(str(tmp_path), "ddm").predictor
    assert _load_predictor(str(tmp_path), "ddm").predictor == first  # cached

    newer_state = model_dir / f"ddm_lan_{RUN_B}_train_state_dict.pt"
    newer_state.touch()
    (model_dir / f"{RUN_B}_lan_ddm_network_config.pickle").touch()
    future = newer_state.stat().st_mtime + 10
    os.utime(newer_state, (future, future))

    assert _load_predictor(str(tmp_path), "ddm").predictor != first
    assert loaded[-1] == str(newer_state)
    _load_predictor_cached.clear()


def test_load_predictor_falls_back_when_the_newest_checkpoint_fails(
    tmp_path, monkeypatch
):
    """A checkpoint training is still writing must not hide an older run."""
    model_dir = tmp_path / "lan" / "ddm"
    _add_model_artifacts(
        model_dir,
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
        f"{RUN_A}_lan_ddm_network_config.pickle",
    )
    partial = model_dir / f"ddm_lan_{RUN_B}_train_state_dict.pt"
    partial.touch()
    (model_dir / f"{RUN_B}_lan_ddm_network_config.pickle").touch()
    future = partial.stat().st_mtime + 10
    os.utime(partial, (future, future))

    def load(model_file_path, **_):
        if model_file_path == str(partial):
            raise EOFError("Ran out of input")
        return model_file_path

    monkeypatch.setattr(streamlit_app, "get_torch_mlp", load)
    _load_predictor_cached.clear()

    loaded = _load_predictor(str(tmp_path), "ddm")

    assert loaded.state_dict_path.name == f"ddm_lan_{RUN_A}_train_state_dict.pt"
    assert loaded.skipped == ((partial, "EOFError: Ran out of input"),)
    _load_predictor_cached.clear()


def test_load_predictor_does_not_retry_a_known_failure(tmp_path, monkeypatch):
    model_dir = tmp_path / "lan" / "ddm"
    _add_model_artifacts(
        model_dir,
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
        f"{RUN_A}_lan_ddm_network_config.pickle",
    )
    bad = model_dir / f"ddm_lan_{RUN_B}_train_state_dict.pt"
    bad.touch()
    (model_dir / f"{RUN_B}_lan_ddm_network_config.pickle").touch()
    future = bad.stat().st_mtime + 10
    os.utime(bad, (future, future))
    attempts = []

    def load(model_file_path, **_):
        attempts.append(model_file_path)
        if model_file_path == str(bad):
            raise EOFError("Ran out of input")
        return model_file_path

    monkeypatch.setattr(streamlit_app, "get_torch_mlp", load)
    _load_predictor_cached.clear()
    failed = {}

    first = _load_predictor(str(tmp_path), "ddm", failed=failed)
    second = _load_predictor(str(tmp_path), "ddm", failed=failed)

    assert attempts.count(str(bad)) == 1
    assert first.skipped == second.skipped == ((bad, "EOFError: Ran out of input"),)

    # A rewritten checkpoint is a new version and gets tried again.
    later = future + 10
    os.utime(bad, (later, later))
    _load_predictor(str(tmp_path), "ddm", failed=failed)
    assert attempts.count(str(bad)) == 2
    _load_predictor_cached.clear()


def test_load_predictor_key_tells_runs_apart(tmp_path, monkeypatch):
    """Stored results are matched on this key, not on the predictor's id()."""
    model_dir = tmp_path / "lan" / "ddm"
    _add_model_artifacts(
        model_dir,
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
        f"{RUN_A}_lan_ddm_network_config.pickle",
    )
    monkeypatch.setattr(streamlit_app, "get_torch_mlp", lambda **_: object())
    _load_predictor_cached.clear()

    first = _load_predictor(str(tmp_path), "ddm")
    state = model_dir / f"ddm_lan_{RUN_A}_train_state_dict.pt"
    later = state.stat().st_mtime + 10
    os.utime(state, (later, later))
    second = _load_predictor(str(tmp_path), "ddm")

    assert first.key != second.key
    assert first.key[0] == second.key[0] == str(state)
    _load_predictor_cached.clear()


def test_load_predictor_reports_the_newest_error_when_no_run_loads(
    tmp_path, monkeypatch
):
    _add_model_artifacts(
        tmp_path / "lan" / "ddm",
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
        f"{RUN_A}_lan_ddm_network_config.pickle",
    )

    def load(**_):
        raise EOFError("Ran out of input")

    monkeypatch.setattr(streamlit_app, "get_torch_mlp", load)
    _load_predictor_cached.clear()

    with pytest.raises(RuntimeError, match="No run of 'ddm' could be loaded"):
        _load_predictor(str(tmp_path), "ddm")
    _load_predictor_cached.clear()


def test_app_scans_base_directory_once_per_rerun(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from lanfactory.network_inspectors import discovery, loaders

    walks = []
    original = discovery._iter_directories

    def counting(root, max_depth):
        walks.append(root)
        return original(root, max_depth)

    monkeypatch.setattr(discovery, "_iter_directories", counting)
    # AppTest re-executes the script as __main__, which imports get_torch_mlp
    # from the loaders module, so patch it there (not on streamlit_app).
    monkeypatch.setattr(
        loaders, "get_torch_mlp", lambda **_: lambda batch: batch[:, :1]
    )
    _load_predictor_cached.clear()
    _add_model_artifacts(
        tmp_path / "lan" / "ddm",
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
        f"{RUN_A}_lan_ddm_network_config.pickle",
    )

    app = AppTest.from_file(streamlit_app.__file__, default_timeout=60)
    app.session_state["torch_models_base_dir"] = str(tmp_path)
    app.run()

    assert not app.exception
    assert not app.error, [error.value for error in app.error]
    assert [subheader.value for subheader in app.subheader] == [
        "KDE vs LAN likelihoods",
        "LAN manifold",
    ]
    assert len(walks) == 1

    app.run()  # a widget change reruns the script; the cached scan is reused

    assert len(walks) == 1
    _load_predictor_cached.clear()


def _app_with_fake_ddm(tmp_path, monkeypatch, data_details=None):
    from streamlit.testing.v1 import AppTest

    from lanfactory.network_inspectors import loaders

    monkeypatch.setattr(
        loaders, "get_torch_mlp", lambda **_: lambda batch: batch[:, :1]
    )
    _load_predictor_cached.clear()
    _add_model_artifacts(
        tmp_path / "lan" / "ddm",
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
        f"{RUN_A}_lan_ddm_network_config.pickle",
    )
    if data_details is not None:
        details = tmp_path / "lan" / "ddm" / f"ddm_lan_{RUN_A}_data_details.pickle"
        details.write_bytes(pickle.dumps(data_details))
    app = AppTest.from_file(streamlit_app.__file__, default_timeout=120)
    app.session_state["torch_models_base_dir"] = str(tmp_path)
    return app.run()


def _button(app, label):
    return next(button for button in app.button if button.label == label)


def _slider(app, label):
    return next(slider for slider in app.slider if slider.label == label)


def test_manifold_result_survives_widget_changes(tmp_path, monkeypatch):
    app = _app_with_fake_ddm(tmp_path, monkeypatch)

    _button(app, "Run Manifold").click().run()
    assert len(app.get("plotly_chart")) == 1
    assert streamlit_app._STALE_RESULT_NOTE not in [info.value for info in app.info]

    _slider(app, "Sweep steps").set_value(5).run()

    assert not app.exception
    assert len(app.get("plotly_chart")) == 1
    assert streamlit_app._STALE_RESULT_NOTE in [info.value for info in app.info]
    _load_predictor_cached.clear()


def _shows_kde_chart(app):
    return any(caption.value.startswith("KDE vs LAN chart") for caption in app.caption)


def test_kde_plot_options_apply_without_rerunning(tmp_path, monkeypatch):
    app = _app_with_fake_ddm(tmp_path, monkeypatch)
    _slider(app, "Parameter sets").set_value(1)
    _slider(app, "Simulator samples").set_value(_slider(app, "Simulator samples").min)
    _slider(app, "KDE repetitions").set_value(1)
    app.run()

    _button(app, "Run KDE vs LAN").click().run()
    assert not app.exception
    assert _shows_kde_chart(app)

    _slider(app, "KDE alpha").set_value(0.3).run()

    assert _shows_kde_chart(app)
    # plot options do not invalidate the result
    assert streamlit_app._STALE_RESULT_NOTE not in [info.value for info in app.info]
    _load_predictor_cached.clear()


_BOUNDS_NOTE = "This run's training bounds were not found"


def _shows_bounds_note(app):
    return any(info.value.startswith(_BOUNDS_NOTE) for info in app.info)


def test_app_says_when_the_runs_training_bounds_are_unknown(tmp_path, monkeypatch):
    app = _app_with_fake_ddm(tmp_path, monkeypatch)

    assert not app.exception
    assert _shows_bounds_note(app)
    _load_predictor_cached.clear()


def test_app_checks_sweeps_against_the_runs_training_bounds(tmp_path, monkeypatch):
    """ddm trained on v in [-1, 1]: the default sweep leaves that domain."""
    training_config = {
        "params": ["v", "a", "z", "t"],
        "param_bounds": [[-1.0, 0.3, 0.1, 0.0], [1.0, 2.5, 0.9, 2.0]],
    }
    app = _app_with_fake_ddm(
        tmp_path, monkeypatch, {"train_data_model_config": training_config}
    )

    assert not app.exception
    assert not _shows_bounds_note(app)
    sweep_min = next(n for n in app.number_input if n.label == "Sweep min")
    sweep_max = next(n for n in app.number_input if n.label == "Sweep max")
    assert (sweep_min.value, sweep_max.value) == (-1.0, 1.0)
    _load_predictor_cached.clear()


def test_run_errors_show_in_the_tab_not_as_a_traceback(tmp_path, monkeypatch):
    app = _app_with_fake_ddm(tmp_path, monkeypatch)

    def broken(**_):
        raise RuntimeError("forward pass failed")

    monkeypatch.setattr(streamlit_app, "compute_lan_manifold", broken)
    from lanfactory.network_inspectors import api

    monkeypatch.setattr(api, "compute_lan_manifold", broken)
    _button(app, "Run Manifold").click().run()

    assert not app.exception
    assert any("forward pass failed" in error.value for error in app.error)
    _load_predictor_cached.clear()


def test_manifold_starts_inside_the_bounds(tmp_path, monkeypatch):
    """ddm trained on a in [1.5, 2.5]: the registry default a = 1 is moved in."""
    training_config = {
        "params": ["v", "a", "z", "t"],
        "param_bounds": [[-3.0, 1.5, 0.1, 0.0], [3.0, 2.5, 0.9, 2.0]],
    }
    app = _app_with_fake_ddm(
        tmp_path, monkeypatch, {"train_data_model_config": training_config}
    )

    assert not app.exception
    assert not app.warning, [warning.value for warning in app.warning]
    _load_predictor_cached.clear()


def test_kde_result_is_stale_once_the_runs_training_bounds_appear(
    tmp_path, monkeypatch
):
    """Training writes the data details after the checkpoint; the parameter
    sets resampled within the new bounds must not sit beside the old chart."""
    app = _app_with_fake_ddm(tmp_path, monkeypatch)
    _slider(app, "Parameter sets").set_value(1)
    _slider(app, "Simulator samples").set_value(_slider(app, "Simulator samples").min)
    _slider(app, "KDE repetitions").set_value(1)
    app.run()
    _button(app, "Run KDE vs LAN").click().run()
    assert _shows_kde_chart(app)
    assert streamlit_app._STALE_RESULT_NOTE not in [info.value for info in app.info]

    training_config = {
        "params": ["v", "a", "z", "t"],
        "param_bounds": [[-0.5, 1.0, 0.4, 0.1], [0.5, 1.5, 0.6, 0.5]],
    }
    details = tmp_path / "lan" / "ddm" / f"ddm_lan_{RUN_A}_data_details.pickle"
    details.write_bytes(pickle.dumps({"train_data_model_config": training_config}))
    app.run()

    assert _shows_kde_chart(app)
    assert streamlit_app._STALE_RESULT_NOTE in [info.value for info in app.info]
    _load_predictor_cached.clear()
