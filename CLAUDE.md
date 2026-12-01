# LANfactory — Project Context for Claude

## What is LANfactory?

Lightweight Python package for training Likelihood Approximation Networks (LANs), Choice Probability Networks (CPNs), and Option Probability Networks (OPNs) using PyTorch or JAX/Flax backends. Trained networks are exported to ONNX format and uploaded to HuggingFace for consumption by HSSM. This package sits in the middle of the HSSM ecosystem: it depends on ssm-simulators for training data and produces the neural network artifacts that HSSM uses at inference time. For ecosystem-wide context, see the HSSMSpine repo.

## Project Structure

```
src/lanfactory/                # Main package
  cli/                         # Typer CLIs: train, upload-hf, download-hf, derive-aux, network-inspectors-ui
  config/                      # Default network and training configs (LAN, CPN, OPN)
  derive/                      # Integrate a trained LAN over rt; derive cpn/opn corpora from it
  trainers/                    # Training implementations (torch_mlp.py, jax_mlp.py)
  onnx/                        # PyTorch → ONNX export
  hf/                          # HuggingFace Hub integration (upload, download, model cards)
  utils/                       # Config save/load, MLflow utilities
  network_inspectors/          # Streamlit UI + Python API to inspect trained Torch LANs
tests/                         # pytest suite (trainers, CLI, ONNX, HuggingFace, E2E)
  fixtures/onnx/               # Real LANs (production ddm.onnx, sha256-pinned; see PROVENANCE.md)
docs/                          # MkDocs documentation + tutorial notebooks
notebooks/                     # Test notebooks
```

## Build & Tooling

- **Build system:** setuptools (pure Python, no compiled extensions)
- **Package manager:** uv (`uv.lock` is intentionally ignored in this repository)
- **Python:** >=3.12, <3.15 (classifiers target 3.12, 3.13, 3.14)
- **Linting:** ruff (line length 88, via pre-commit)
- **Type checking:** mypy
- **No system dependencies** — unlike ssm-simulators, this is pure Python + PyTorch/Flax

## Common Commands

```bash
# Install all dependency groups (e.g. dev)
uv sync --all-groups

# Run tests
uv run pytest tests/

# Lint & format
uv run ruff check src/lanfactory && uv run ruff format --check .

# Build docs
./scripts/docs.sh build
./scripts/docs.sh serve

# Train a network (--backend torch or jax)
uv run train --backend torch --config-path <yaml> --training-data-folder <dir> --networks-path-base <dir>

# Export PyTorch model to ONNX
uv run transform-onnx --network-config-file config.pickle --state-dict-file model.pt \
  --input-shape 6 --output-onnx-file model.onnx

# Upload trained models to HuggingFace
uv run upload-hf --model-folder <dir> --network-type lan --model-name ddm

# Download models from HuggingFace
uv run download-hf --network-type lan --model-name ddm --output-folder <dir>

# Derive a cpn/opn training corpus from a trained LAN
uv run derive-aux --from-onnx ddm.onnx --network-type cpn --model-name ddm --output-folder <dir>

# Inspect trained Torch LANs in the browser (needs the ui extra: uv sync --extra ui)
uv run network-inspectors-ui        # extra args go to `streamlit run`, e.g. --server.port 8517
```

## Key Architecture Patterns

### Network Types

| Type | Full Name | Output | Loss | Use Case |
|------|-----------|--------|------|----------|
| LAN | Likelihood Approximation Network | logprob | Huber | Log-likelihood approximation |
| CPN | Choice Probability Network | logits | BCE with logits | Choice probability estimation |
| OPN | Option Probability Network | logits | BCE with logits | Option probability estimation |

All three use the same MLP architecture (`[100, 100, 1]` default, tanh activations)
but differ in output type and loss function.

### Training Backends

Both run through one command, `train --backend {torch,jax}` (`cli/train.py`).

- **PyTorch** (`--backend torch`, `trainers/torch_mlp.py`) — primary backend.
  Supports CUDA, ONNX export, full training loop with validation.
- **JAX/Flax** (`--backend jax`, `trainers/jax_mlp.py`) — alternative backend.
  Uses optax optimizers. Exports ONNX directly via `jax2onnx` (`onnx/jax_export.py`).

`train` writes the ONNX artifact by default (`--no-export-onnx` to skip), and
each run's files under `{networks-path-base}/{network_type}/{model}/`, named
with a `uuid1` run id: state dict (`.pt`) or Flax state (`.jax`), network and
train config pickles, training history, and `*_data_details.pickle` (the
training data's model config, including its parameter bounds).

### ONNX Export Pipeline

Four exporters, all in `src/lanfactory/onnx/`:
- **LAN/CPN/OPN MLPs (torch)** — `transform_onnx.py` (`transform-onnx` CLI)
- **LAN/CPN/OPN MLPs (jax)** — `jax_export.py` (`transform-jax-onnx` CLI), via `jax2onnx`
- **sbi** posterior/likelihood/ratio estimators — `sbi.py` (`transform_sbi_to_onnx`)
- **bayesflow** networks — `bayesflow.py` (`transform_bayesflow_to_onnx`)

All follow the single-trial contract: **every input dim concrete, no
`dynamic_axes`**; HSSM batches per-trial via `jax.vmap`.

The *rank* is not part of the contract — it follows from how your tracer lowers
a dense layer. The MLP exporters (torch and jax) trace `(1, D)` and lower to
`Gemm`, whose ONNX spec requires rank 2; the sbi and bayesflow exporters trace
rank-1 `(D,)` because `torch.onnx.export` lowers `Linear` to rank-agnostic
`MatMul`+`Add`. Both load in HSSM and, measured under `vmap`+`jit`, run
identically. The production networks on franklab/HSSM are `(1, D)` Gemm.
`assert_single_trial_contract` in `onnx/contract.py` is the executable version
of this paragraph — call it from any new exporter's tests.

### HuggingFace Integration

- **Upload:** `lanfactory.hf.upload_model()` — uploads `.onnx`, `.pt`, config pickles,
  and auto-generated README to `franklab/HSSM` on HuggingFace. Publishes the
  canonical ONNX at the repo *root* under the filename HSSM downloads, plus the
  full artifact set under `{network_type}/{model}/`, plus a root `manifest.json`
  — in one atomic commit. Refuses to replace an existing root network without
  `--overwrite-root`. `model_card.yaml` is generated when absent
  (`--require-model-card` to demand one).
- **Download:** `lanfactory.hf.download_model()` — downloads by network type + model name.
- **Default repo:** `franklab/HSSM`
- **Optional dependency:** `huggingface-hub>=0.20.0` (install via `uv sync --extra hf`)

### Config System

Training configs are YAML files parsed by the CLI. Key fields:
- `NETWORK_TYPE`: `lan`, `cpn`, `opn`, or `gonogo`
- `layer_sizes`, `activations`: network architecture
- `n_epochs`, `learning_rate`, `loss`, `optimizer`: training hyperparams
- `cpu_batch_size`, `gpu_batch_size`: device-specific batch sizes

Default configs available in `lanfactory.config.network_configs`.

### Network Inspectors

`src/lanfactory/network_inspectors/` checks a trained **Torch** LAN against
simulator KDEs ("KDE vs LAN") and plots its likelihood surface ("3D Manifold").
JAX runs are not supported. Tutorial: `docs/network_inspectors_tutorial.md`.

- **Python API** (`api.py`, exported from `__init__.py`): `compute_*` functions
  return data contracts (`contracts.py`); `plotting.py` renders them.
- **Discovery** (`discovery.py`): scans up to 3 levels below a base folder for
  `<base>/<model>/` or `<base>/lan/<model>/`, skips `cpn/`, `opn/`, `gonogo/`,
  and pairs state dict + network config by run UUID. Links are followed, but
  duplicate paths to one folder are dropped only *after* filtering, so a
  disqualified alias cannot hide a run.
- **Bounds** (`parameters.py`): sampling and sweep ranges come from the run's
  `*_data_details.pickle`; without it the app uses ssm-simulators' registry
  bounds and shows a notice. Runs from before 2023-03 have no such file.
- **UI** (`streamlit_app.py`, launched by `cli/network_inspectors_ui.py`):
  falls back to the previous run when the newest checkpoint fails to load.
  It unpickles artifacts and binds to localhost only; see the tutorial's
  security note.
- **Theme**: HSSM design tokens (private `lnccbrown/hssm_design_system`), the
  same ones as `docs/styles/tokens.css`. Colors and fonts live in
  `.streamlit/config.toml`; the rest is in `styles.css`. `chrome.py` builds
  the indigo header that mirrors the docs header; `theme.py` holds plot
  colors. Use token values, sentence-case headings, and no shadows.
- **Tests**: `tests/test_network_inspectors_*.py`. The `AppTest` tests in
  `test_network_inspectors_streamlit.py` intermittently crash on Windows
  (`fatal exception 0x80000003`, also on unmodified code); run them one at a
  time there, or rely on CI (Linux).

### MLflow Integration

Optional experiment tracking via MLflow. CLI flags: `--mlflow-run-name`, `--mlflow-experiment-name`,
`--mlflow-tracking-uri`, `--mlflow-artifact-location`. Supports resuming runs via `--mlflow-run-id`.

## CLI Entry Points

| Command | Module | Purpose |
|---------|--------|---------|
| `train` | `lanfactory.cli.train` | Train Torch or JAX networks from YAML config (`--backend`) |
| `transform-onnx` | `lanfactory.onnx.transform_onnx` | Convert PyTorch model → ONNX |
| `transform-jax-onnx` | `lanfactory.onnx.jax_export` | Convert a JAX-trained network → ONNX |
| `upload-hf` | `lanfactory.cli.upload_hf` | Upload trained models to HuggingFace |
| `download-hf` | `lanfactory.cli.download_hf` | Download models from HuggingFace |
| `derive-aux` | `lanfactory.cli.derive_aux` | Derive a cpn/opn training corpus from a trained LAN |
| `network-inspectors-ui` | `lanfactory.cli.network_inspectors_ui` | Launch the Streamlit network inspector |

## CI Workflows

| Workflow | Purpose |
|----------|---------|
| `run_tests.yml` | Tests on Python 3.12/3.13/3.14 + ruff lint/format + codecov |
| `build_wheels.yml` | Build sdist, upload to TestPyPI → PyPI on release publish |

## Compaction

When compacting, preserve: file list of modified files, the three network types
(LAN/CPN/OPN) and their differences, CLI entry points, ONNX export flow,
HuggingFace upload/download interface, and all test commands.
