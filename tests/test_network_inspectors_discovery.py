"""Tests for network inspector model discovery and artifact pairing."""

import os
from pathlib import Path

import pytest

from lanfactory.network_inspectors import discovery
from lanfactory.network_inspectors.discovery import (
    available_models,
    data_details_path,
    model_directories,
    resolve_model_candidates,
    resolve_model_paths,
    run_artifact_pairs,
)


def _add_model_artifacts(model_dir: Path, state_name: str, config_name: str) -> None:
    model_dir.mkdir(parents=True)
    (model_dir / state_name).touch()
    (model_dir / config_name).touch()


RUN_A = "a" * 32
RUN_B = "b" * 32


def test_available_models_finds_flat_and_nested_layouts(tmp_path):
    _add_model_artifacts(
        tmp_path / "angle",
        "angle_state_dict.pt",
        "angle_network_config.pickle",
    )
    _add_model_artifacts(
        tmp_path / "lan" / "ddm",
        "ddm_train_state_dict.pt",
        "ddm_network_config.pickle",
    )

    assert available_models(str(tmp_path)) == ["angle", "ddm"]


def test_model_directories_ignores_invalid_and_unknown_directories(tmp_path):
    _add_model_artifacts(
        tmp_path / "angle",
        "angle_state_dict.pt",
        "angle_network_config.pickle",
    )
    (tmp_path / "ddm").mkdir()
    (tmp_path / "not_an_ssms_model").mkdir()
    (tmp_path / "not_an_ssms_model" / "state_dict.pt").touch()
    (tmp_path / "not_an_ssms_model" / "network_config.pickle").touch()

    assert model_directories(str(tmp_path)) == {"angle": [tmp_path / "angle"]}


@pytest.mark.parametrize("kind", ["missing", "file"])
def test_model_directories_is_empty_without_a_base_directory(tmp_path, kind):
    base = tmp_path / "torch_models"
    if kind == "file":
        base.write_text("not a directory")

    assert model_directories(str(base)) == {}
    assert available_models(str(base)) == []


def test_model_directories_skips_a_directory_it_cannot_list(tmp_path, monkeypatch):
    """A permission error in one folder must not hide runs in the others."""
    readable = tmp_path / "lan" / "ddm"
    _add_model_artifacts(
        readable,
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
        f"{RUN_A}_lan_ddm_network_config.pickle",
    )
    (tmp_path / "locked").mkdir()
    original_iterdir = Path.iterdir

    def iterdir(self):
        if self.name == "locked":
            raise PermissionError(f"cannot list {self}")
        return original_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)

    assert model_directories(str(tmp_path)) == {"ddm": [readable]}


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ([f"{RUN_A}_lan_ddm_network_config.pickle"], "No state dict"),
        ([f"ddm_lan_{RUN_A}_train_state_dict.pt"], "No network config"),
    ],
)
def test_run_artifact_pairs_names_the_missing_artifact(tmp_path, files, message):
    model_dir = tmp_path / "ddm"
    model_dir.mkdir()
    for name in files:
        (model_dir / name).touch()

    with pytest.raises(FileNotFoundError, match=message):
        run_artifact_pairs(model_dir)


def test_resolve_model_paths_finds_nested_artifacts(tmp_path):
    model_dir = tmp_path / "lan" / "ddm"
    _add_model_artifacts(
        model_dir,
        "ddm_train_state_dict.pt",
        "ddm_network_config.pickle",
    )

    state_path, config_path = resolve_model_paths(str(tmp_path), "ddm")

    assert state_path == model_dir / "ddm_train_state_dict.pt"
    assert config_path == model_dir / "ddm_network_config.pickle"


def test_resolve_model_paths_reports_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model directory not found"):
        resolve_model_paths(str(tmp_path), "ddm")


def test_model_directories_skips_non_lan_network_types(tmp_path):
    for network_type in ("cpn", "opn"):
        _add_model_artifacts(
            tmp_path / network_type / "ddm",
            "ddm_state_dict.pt",
            "ddm_network_config.pickle",
        )
    _add_model_artifacts(
        tmp_path / "lan" / "ddm",
        "ddm_train_state_dict.pt",
        "ddm_network_config.pickle",
    )

    assert model_directories(str(tmp_path)) == {"ddm": [tmp_path / "lan" / "ddm"]}


def test_model_directories_bounds_scan_depth(tmp_path):
    _add_model_artifacts(
        tmp_path / "a" / "b" / "c" / "ddm",
        "ddm_state_dict.pt",
        "ddm_network_config.pickle",
    )

    assert model_directories(str(tmp_path)) == {}


def test_resolve_model_paths_pairs_artifacts_by_run_uuid(tmp_path):
    model_dir = tmp_path / "lan" / "ddm"
    model_dir.mkdir(parents=True)
    # Orphan config from a failed run sorts first and must not be chosen.
    (model_dir / f"{RUN_A}_lan_ddm_network_config.pickle").touch()
    (model_dir / f"{RUN_B}_lan_ddm_network_config.pickle").touch()
    (model_dir / f"ddm_lan_{RUN_B}_train_state_dict.pt").touch()

    state_path, config_path = resolve_model_paths(str(tmp_path), "ddm")

    assert state_path == model_dir / f"ddm_lan_{RUN_B}_train_state_dict.pt"
    assert config_path == model_dir / f"{RUN_B}_lan_ddm_network_config.pickle"


def test_resolve_model_paths_rejects_unmatched_run_uuids(tmp_path):
    model_dir = tmp_path / "ddm"
    _add_model_artifacts(
        model_dir,
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
        f"{RUN_B}_lan_ddm_network_config.pickle",
    )

    with pytest.raises(FileNotFoundError, match="same training run"):
        resolve_model_paths(str(tmp_path), "ddm")


def test_resolve_model_paths_rejects_ambiguous_legacy_artifacts(tmp_path):
    model_dir = tmp_path / "ddm"
    _add_model_artifacts(model_dir, "one_state_dict.pt", "one_network_config.pickle")
    (model_dir / "two_network_config.pickle").touch()

    with pytest.raises(FileNotFoundError, match="same training run"):
        resolve_model_paths(str(tmp_path), "ddm")


def test_model_directories_prefers_pairable_directory(tmp_path):
    # Flat ddm/ sorts before lan/ddm/ but its artifacts come from different runs.
    _add_model_artifacts(
        tmp_path / "ddm",
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
        f"{RUN_B}_lan_ddm_network_config.pickle",
    )
    nested = tmp_path / "lan" / "ddm"
    _add_model_artifacts(
        nested,
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
        f"{RUN_A}_lan_ddm_network_config.pickle",
    )

    assert model_directories(str(tmp_path)) == {"ddm": [nested, tmp_path / "ddm"]}
    _, config_path = resolve_model_paths(str(tmp_path), "ddm")
    assert config_path == nested / f"{RUN_A}_lan_ddm_network_config.pickle"


@pytest.mark.parametrize("newer", ["flat", "nested"])
def test_model_directories_picks_directory_with_newest_run(tmp_path, newer):
    dirs = {"flat": tmp_path / "ddm", "nested": tmp_path / "lan" / "ddm"}
    for run, model_dir in zip((RUN_A, RUN_B), dirs.values(), strict=True):
        _add_model_artifacts(
            model_dir,
            f"ddm_lan_{run}_train_state_dict.pt",
            f"{run}_lan_ddm_network_config.pickle",
        )
    newest_state = next(dirs[newer].glob("*state_dict*"))
    future = newest_state.stat().st_mtime + 10
    os.utime(newest_state, (future, future))

    older = "nested" if newer == "flat" else "flat"
    assert model_directories(str(tmp_path)) == {"ddm": [dirs[newer], dirs[older]]}


def test_resolve_model_paths_reuses_given_directories(tmp_path, monkeypatch):
    model_dir = tmp_path / "ddm"
    _add_model_artifacts(model_dir, "ddm_state_dict.pt", "ddm_network_config.pickle")
    directories = model_directories(str(tmp_path))

    def no_rescan(*_):
        raise AssertionError("resolve_model_paths rescanned the base directory")

    monkeypatch.setattr(discovery, "model_directories", no_rescan)

    assert resolve_model_paths(str(tmp_path), "ddm", directories)[0] == (
        model_dir / "ddm_state_dict.pt"
    )
    with pytest.raises(FileNotFoundError, match="Detected models .*: ddm"):
        resolve_model_paths(str(tmp_path), "angle", directories)


def test_resolve_model_candidates_lists_every_run_newest_first(tmp_path):
    model_dir = tmp_path / "lan" / "ddm"
    _add_model_artifacts(
        model_dir,
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
        f"ddm_lan_{RUN_A}_network_config.pickle",
    )
    newer = model_dir / f"ddm_lan_{RUN_B}_train_state_dict.pt"
    newer.touch()
    (model_dir / f"ddm_lan_{RUN_B}_network_config.pickle").touch()
    future = newer.stat().st_mtime + 10
    os.utime(newer, (future, future))

    pairs = resolve_model_candidates(str(tmp_path), "ddm")

    assert [state.name for state, _ in pairs] == [
        f"ddm_lan_{RUN_B}_train_state_dict.pt",
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
    ]
    assert [config.name for _, config in pairs] == [
        f"ddm_lan_{RUN_B}_network_config.pickle",
        f"ddm_lan_{RUN_A}_network_config.pickle",
    ]
    assert resolve_model_paths(str(tmp_path), "ddm") == pairs[0]


def test_data_details_path_finds_the_same_runs_file(tmp_path):
    state = tmp_path / f"ddm_lan_{RUN_A}_train_state_dict.pt"
    state.touch()
    details = tmp_path / f"ddm_lan_{RUN_A}_data_details.pickle"
    details.touch()
    (tmp_path / f"ddm_lan_{RUN_B}_data_details.pickle").touch()

    assert data_details_path(state) == details


def test_data_details_path_is_none_without_a_file_or_run_uuid(tmp_path):
    state = tmp_path / f"ddm_lan_{RUN_A}_train_state_dict.pt"
    state.touch()
    (tmp_path / f"ddm_lan_{RUN_B}_data_details.pickle").touch()
    legacy = tmp_path / "ddm_train_state_dict.pt"
    legacy.touch()

    assert data_details_path(state) is None
    assert data_details_path(legacy) is None


def test_resolve_model_candidates_includes_runs_from_every_layout(tmp_path):
    """An older flat run stays available behind a newer nested one."""
    flat, nested = tmp_path / "ddm", tmp_path / "lan" / "ddm"
    _add_model_artifacts(
        flat,
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
        f"{RUN_A}_lan_ddm_network_config.pickle",
    )
    _add_model_artifacts(
        nested,
        f"ddm_lan_{RUN_B}_train_state_dict.pt",
        f"{RUN_B}_lan_ddm_network_config.pickle",
    )
    newer = nested / f"ddm_lan_{RUN_B}_train_state_dict.pt"
    future = newer.stat().st_mtime + 10
    os.utime(newer, (future, future))

    pairs = resolve_model_candidates(str(tmp_path), "ddm")

    assert [state for state, _ in pairs] == [
        newer,
        flat / f"ddm_lan_{RUN_A}_train_state_dict.pt",
    ]


def test_model_directories_visits_each_real_directory_once(tmp_path):
    """A link back up the tree neither loops nor lists the run twice."""
    nested = tmp_path / "lan" / "ddm"
    _add_model_artifacts(
        nested,
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
        f"{RUN_A}_lan_ddm_network_config.pickle",
    )
    (tmp_path / "lan" / "loop").symlink_to(tmp_path, target_is_directory=True)
    (tmp_path / "ddm").symlink_to(nested, target_is_directory=True)

    directories = model_directories(str(tmp_path))

    assert len(directories["ddm"]) == 1
    assert len(resolve_model_candidates(str(tmp_path), "ddm")) == 1


@pytest.mark.parametrize(
    ("link", "target"),
    [
        # A shortcut with a non-model name, shallower than the run it points at.
        ("latest", "lan/ddm"),
        # A non-LAN folder holding a link to the LAN run.
        ("cpn/ddm", "lan/ddm"),
        # A non-LAN name for the whole lan folder.
        ("cpn", "lan"),
    ],
)
def test_model_directories_alias_does_not_hide_a_lan_run(tmp_path, link, target):
    """A link that fails the model filters must not shadow the run's real path.

    Which path to a folder is kept is decided after filtering, so the walk
    reaching a folder first through a disqualified alias cannot hide it.
    """
    nested = tmp_path / "lan" / "ddm"
    _add_model_artifacts(
        nested,
        f"ddm_lan_{RUN_A}_train_state_dict.pt",
        f"{RUN_A}_lan_ddm_network_config.pickle",
    )
    link_path = tmp_path / link
    link_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.symlink_to(tmp_path / target, target_is_directory=True)

    assert model_directories(str(tmp_path)) == {"ddm": [nested]}
    assert len(resolve_model_candidates(str(tmp_path), "ddm")) == 1
