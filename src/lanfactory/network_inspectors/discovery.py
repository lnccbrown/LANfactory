"""Locate trained LAN artifacts on disk for the network inspectors.

Finds per-model directories under a base folder (flat ``<base>/<model>/`` or
the ``train`` command's ``<base>/<network_type>/<model>/``) and pairs each
state dict with the network config written by the same training run.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import ssms


def available_models(base_dir: str) -> list[str]:
    """Return the sorted names of models with loadable artifacts."""
    return sorted(model_directories(base_dir))


# ``train`` writes ``<base>/<network_type>/<model>/``; flat ``<base>/<model>/``
# layouts are also supported, so two levels below the base is enough. A small
# margin keeps the scan cheap even when the base dir is something like ``~``.
_MAX_SCAN_DEPTH = 3
# Network types whose artifacts share model names with LANs but are not
# loadable as LANs (different input dimension / output head).
_NON_LAN_NETWORK_TYPES = frozenset({"cpn", "opn", "gonogo"})
# ``train`` embeds a ``uuid.uuid1().hex`` run id in every artifact filename.
_RUN_UUID_PATTERN = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")


def _iter_directories(root: Path, max_depth: int) -> Iterator[tuple[Path, Path]]:
    """Yield ``(path, real path)`` for subdirectories up to ``max_depth`` deep.

    Every path to a directory is yielded, links included: which of several
    paths to one folder counts is the caller's call, made after it filters on
    the path (a link named ``latest`` must not hide ``lan/ddm``). A link back
    to one of its own ancestors is yielded but not entered, so it cannot loop;
    the depth limit bounds everything else.
    """
    frontier: list[tuple[Path, frozenset[Path]]] = [(root, frozenset({root.resolve()}))]
    for _ in range(max_depth):
        next_frontier: list[tuple[Path, frozenset[Path]]] = []
        for directory, ancestors in frontier:
            try:
                children = [child for child in directory.iterdir() if child.is_dir()]
            except OSError:
                continue
            for child in children:
                real = child.resolve()
                yield child, real
                if real not in ancestors:
                    next_frontier.append((child, ancestors | {real}))
        frontier = next_frontier


def model_directories(base_dir: str) -> dict[str, list[Path]]:
    """Map each detected model name to every directory holding its artifacts.

    A model can have runs in both layouts (``<base>/<model>/`` and
    ``<base>/lan/<model>/``); all are kept so an older run in one can stand in
    when the newest, in the other, does not load. The directory with the newest
    pairable run comes first.
    """
    model_root = Path(base_dir).expanduser()
    if not model_root.exists() or not model_root.is_dir():
        return {}

    valid_ssms_models = set(ssms.config.model_config.keys())
    candidates: dict[str, list[Path]] = {}
    # Real directories already listed: two qualifying paths to one folder (a
    # link beside the run) list its runs once. Only paths that pass the
    # filters below claim a folder, so a disqualified alias cannot hide it.
    claimed: set[Path] = set()
    for model_dir, real in sorted(_iter_directories(model_root, _MAX_SCAN_DEPTH)):
        if model_dir.name not in valid_ssms_models or real in claimed:
            continue
        relative_parents = model_dir.relative_to(model_root).parts[:-1]
        if _NON_LAN_NETWORK_TYPES.intersection(relative_parents):
            continue
        has_state = any(model_dir.glob("*state_dict*"))
        has_cfg = any(model_dir.glob("*network_config*"))
        if has_state and has_cfg:
            claimed.add(real)
            candidates.setdefault(model_dir.name, []).append(model_dir)

    return {model: _newest_run_first(dirs) for model, dirs in candidates.items()}


def _newest_run_first(dirs: list[Path]) -> list[Path]:
    """Order directories by their newest pairable checkpoint, newest first.

    Mirrors the newest-run rule inside a directory, so an old flat
    ``<base>/<model>/`` cannot shadow a newer ``<base>/lan/<model>/`` run.
    Directories where nothing pairs go last, in scan order, so resolution can
    still report why.
    """
    newest: dict[Path, float] = {}
    for model_dir in dirs:
        try:
            state_dict_path, _ = pair_run_artifacts(model_dir)
        except FileNotFoundError:
            continue
        newest[model_dir] = state_dict_path.stat().st_mtime
    pairable = sorted(newest, key=newest.__getitem__, reverse=True)
    return pairable + [model_dir for model_dir in dirs if model_dir not in newest]


def _run_uuid(path: Path) -> str | None:
    match = _RUN_UUID_PATTERN.search(path.name)
    return match.group(0) if match else None


def pair_run_artifacts(model_dir: Path) -> tuple[Path, Path]:
    """Return the (state dict, network config) pair from the newest run.

    Artifacts are matched by the run UUID ``train`` embeds in both filenames;
    when several runs match, the most recently written checkpoint wins. Files
    without a run UUID are accepted only when they are the sole candidates.
    """
    return run_artifact_pairs(model_dir)[0]


def run_artifact_pairs(model_dir: Path) -> list[tuple[Path, Path]]:
    """Return every (state dict, network config) pair, newest checkpoint first.

    The older runs let a caller fall back when the newest checkpoint does not
    load, e.g. while training is still writing it.
    """
    state_candidates = sorted(model_dir.glob("*state_dict*"))
    config_candidates = sorted(model_dir.glob("*network_config*"))

    if not state_candidates:
        raise FileNotFoundError(f"No state dict file found in {model_dir}.")
    if not config_candidates:
        raise FileNotFoundError(f"No network config file found in {model_dir}.")

    configs_by_uuid = {
        run_uuid: config
        for config in config_candidates
        if (run_uuid := _run_uuid(config)) is not None
    }
    matched = [
        (state, configs_by_uuid[run_uuid])
        for state in state_candidates
        if (run_uuid := _run_uuid(state)) in configs_by_uuid
    ]
    if matched:
        return sorted(matched, key=lambda pair: pair[0].stat().st_mtime, reverse=True)

    if (
        len(state_candidates) == 1
        and len(config_candidates) == 1
        and _run_uuid(state_candidates[0]) is None
        and _run_uuid(config_candidates[0]) is None
    ):
        return [(state_candidates[0], config_candidates[0])]

    raise FileNotFoundError(
        f"Could not match a state dict to a network config from the same "
        f"training run in {model_dir}. Keep exactly one pair of artifacts, or "
        "use the train command's run-UUID filenames so they can be paired."
    )


def resolve_model_paths(
    base_dir: str, model: str, directories: dict[str, list[Path]] | None = None
) -> tuple[Path, Path]:
    """Return the (state dict, network config) pair to load for ``model``.

    Pass ``directories`` (from :func:`model_directories`) to reuse a scan the
    caller already made instead of walking ``base_dir`` again.
    """
    return resolve_model_candidates(base_dir, model, directories)[0]


def resolve_model_candidates(
    base_dir: str, model: str, directories: dict[str, list[Path]] | None = None
) -> list[tuple[Path, Path]]:
    """Return every (state dict, network config) pair for ``model``, newest first.

    Pairs from all of the model's directories are sorted together. Takes
    ``directories`` like :func:`resolve_model_paths`.
    """
    if directories is None:
        directories = model_directories(base_dir)
    model_dirs = directories.get(model)
    if not model_dirs:
        available = sorted(directories)
        available_str = ", ".join(available) if available else "none detected"
        raise FileNotFoundError(
            f"Model directory not found for '{model}' under {base_dir}. "
            "Set the base directory to your torch_models folder. "
            f"Detected models in this base dir: {available_str}."
        )

    pairs: list[tuple[Path, Path]] = []
    errors: list[FileNotFoundError] = []
    for model_dir in model_dirs:
        try:
            pairs.extend(run_artifact_pairs(model_dir))
        except FileNotFoundError as exc:
            errors.append(exc)
    if not pairs:
        raise errors[0]
    return sorted(pairs, key=lambda pair: pair[0].stat().st_mtime, reverse=True)


def data_details_path(state_dict_path: Path) -> Path | None:
    """Return the data-details file ``train`` wrote for this checkpoint's run.

    It holds the model config of the training data, including the parameter
    bounds the network was trained on. None when the checkpoint has no run UUID
    or the run wrote no such file.
    """
    run_uuid = _run_uuid(state_dict_path)
    if run_uuid is None:
        return None
    matches = sorted(state_dict_path.parent.glob(f"*{run_uuid}*data_details*"))
    return matches[0] if matches else None
