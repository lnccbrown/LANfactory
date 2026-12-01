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
        "KDE vs LAN Likelihoods",
        "LAN Manifold",
    ]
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
