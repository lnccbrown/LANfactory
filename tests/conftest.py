import logging
import multiprocessing
import random
import time
import uuid
from copy import deepcopy
from pathlib import Path

import jax
import numpy as np
import pytest
import ssms
import torch

import lanfactory

from .constants import (
    TEST_GENERATOR_CONSTANTS,
    TEST_NETWORK_CONSTANTS_CPN,
    TEST_NETWORK_CONSTANTS_LAN,
    TEST_NETWORK_CONSTANTS_OPN,
    TEST_TRAIN_CONSTANTS_CPN,
    TEST_TRAIN_CONSTANTS_LAN,
    TEST_TRAIN_CONSTANTS_OPN,
)
from .utils import clean_out_folder

multiprocessing.set_start_method("spawn", force=True)

# Set up logging
logger = logging.getLogger(__name__)


def pytest_addoption(parser):
    """Add custom command line options."""
    parser.addoption(
        "--run-notebooks",
        action="store_true",
        default=False,
        help="Run notebook/tutorial execution tests (skipped by default)",
    )


def pytest_collection_modifyitems(config, items):
    """Skip notebook tests unless --run-notebooks is passed."""
    if config.getoption("--run-notebooks"):
        return
    skip_notebooks = pytest.mark.skip(reason="need --run-notebooks option to run")
    for item in items:
        if "notebooks" in item.keywords:
            item.add_marker(skip_notebooks)


def pytest_configure(config):
    """Configure logging for pytest.

    The ``notebooks`` marker is declared in ``[tool.pytest.ini_options].markers``
    in pyproject.toml, so it does not need to be registered here as well.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    # pytest-timer 1.0.0 registers --timer-no-color only off Windows but reads
    # it unconditionally in its summary, so on Windows every run ends in an
    # AttributeError and exit code 1. Give the option its default there.
    if not hasattr(config.option, "timer_no_color"):
        config.option.timer_no_color = False


@pytest.fixture
def random_seed():
    """Fixture to provide a fixed random seed for reproducibility."""
    return 42


@pytest.fixture
def data_folder(tmp_path):
    """Fixture providing a temporary folder for generated training data."""
    folder = tmp_path / "data"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


@pytest.fixture
def model_folder(tmp_path):
    """Fixture providing a temporary folder for trained model artifacts."""
    folder = tmp_path / "models"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


@pytest.fixture
def dummy_training_data_files():
    """Fixture providing a factory to generate dummy training data files."""

    def _generate(generator_config, model_config, save=True):
        """Generate dummy training data files and return their paths.

        Args:
            generator_config: Data generator configuration. Its
                ``output.folder`` entry determines where files are written.
            model_config: Model configuration passed to the data generator.
            save: Whether to persist the generated data to disk.

        Returns:
            List of string paths to the generated training data files.
        """
        output_folder = Path(generator_config["output"]["folder"])
        output_folder.mkdir(parents=True, exist_ok=True)
        for i in range(TEST_GENERATOR_CONSTANTS.N_DATA_FILES):
            logger.info(
                "Generating training data for file %d of %d",
                i + 1,
                TEST_GENERATOR_CONSTANTS.N_DATA_FILES,
            )
            my_dataset_generator = (
                ssms.dataset_generators.lan_mlp.TrainingDataGenerator(
                    config=generator_config, model_config=model_config
                )
            )
            my_dataset_generator.generate_data_training(save=save)

        return sorted(
            str(file_) for file_ in output_folder.iterdir() if file_.is_file()
        )

    return _generate


@pytest.fixture
def sample_data_small():
    """Fixture providing a small synthetic dataset for testing."""
    np.random.seed(42)
    X = np.random.randn(100, 5)  # 100 samples, 5 features
    y = np.random.randn(100, 1)  # 100 samples, 1 target
    return X, y


@pytest.fixture
def torch_device():
    """Fixture to provide a PyTorch device (CPU/GPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def jax_random_key():
    """Fixture to provide a JAX random key."""
    return jax.random.PRNGKey(42)


@pytest.fixture(scope="session")
def test_run_seed():
    """Fixture providing a fixed seed for test runs."""
    return int(time.time())


@pytest.fixture
def available_models():
    """Fixture providing a list of available models."""
    return list(ssms.config.model_config)


@pytest.fixture
def model_selector(request, available_models, test_run_seed):
    """Flexible model selection fixture."""

    def _select_model(
        mode="random",
        models=available_models,
        run_seed=test_run_seed,
    ):
        if mode == "deterministic":
            # Always same model for this test
            rng = random.Random(request.node.name)
        elif mode == "run_consistent":
            # Same model within a test run, different across runs
            rng = random.Random(f"{run_seed}_{request.node.name}")
        else:  # "random"
            # Different model every time
            rng = random.Random()

        selected_model = rng.choice(models)
        logger.info(
            "Selected model '%s' for test '%s' (mode: %s)",
            selected_model,
            request.node.name,
            mode,
        )
        return selected_model

    return _select_model


@pytest.fixture
def dummy_generator_config(model_selector, tmp_path):
    """Fixture providing a dummy model config for testing."""

    def _dummy_generator_config(mode="random", output_folder=None):
        simulator_param_mapping = True
        while simulator_param_mapping:
            generator_config = ssms.config.get_default_generator_config("lan")
            generator_config["model"] = model_selector(mode=mode)
            generator_config["pipeline"]["n_parameter_sets"] = (
                TEST_GENERATOR_CONSTANTS.N_PARAMETER_SETS
            )
            generator_config["pipeline"]["n_cpus"] = 1
            generator_config["simulator"]["n_samples"] = (
                TEST_GENERATOR_CONSTANTS.N_SAMPLES
            )

            if output_folder is None:
                output_folder = str(tmp_path / "training_data" / str(uuid.uuid4()))

            generator_config["output"]["folder"] = output_folder
            generator_config["training"]["n_samples_per_param"] = (
                TEST_GENERATOR_CONSTANTS.N_SAMPLES_BY_PARAMETER_SET
            )
            model_config = deepcopy(ssms.config.model_config[generator_config["model"]])

            if "simulator_param_mappings" in model_config:
                simulator_param_mapping = True
            else:
                simulator_param_mapping = False

        logger.info(f"Generator config from dummy_generator_config: {generator_config}")
        logger.info(f"Model config from dummy_generator_config: {model_config}")
        return {"generator_config": generator_config, "model_config": model_config}

    return _dummy_generator_config


@pytest.fixture
def dummy_generator_config_simple_two_choices(model_selector, tmp_path):
    """Fixture providing a dummy model config for testing."""

    def _dummy_generator_config_simple_two_choices(mode="random", output_folder=None):
        two_choices = False
        simulator_param_mapping = True
        while (not two_choices) or (simulator_param_mapping):
            generator_config = ssms.config.get_default_generator_config("lan")
            generator_config["model"] = model_selector(mode=mode)
            generator_config["pipeline"]["n_parameter_sets"] = (
                TEST_GENERATOR_CONSTANTS.N_PARAMETER_SETS
            )
            generator_config["pipeline"]["n_cpus"] = 1
            generator_config["simulator"]["n_samples"] = (
                TEST_GENERATOR_CONSTANTS.N_SAMPLES
            )

            if output_folder is None:
                output_folder = str(tmp_path / "training_data" / str(uuid.uuid4()))

            generator_config["output"]["folder"] = output_folder
            generator_config["training"]["n_samples_per_param"] = (
                TEST_GENERATOR_CONSTANTS.N_SAMPLES_BY_PARAMETER_SET
            )
            model_config = deepcopy(ssms.config.model_config[generator_config["model"]])
            # Re-evaluate both conditions for every candidate: a flag left over
            # from an earlier draw used to let a non-two-choice model through.
            two_choices = model_config["nchoices"] == 2
            simulator_param_mapping = "simulator_param_mappings" in model_config

        logger.info(f"Generator config from dummy_generator_config: {generator_config}")
        logger.info(f"Model config from dummy_generator_config: {model_config}")
        return {"generator_config": generator_config, "model_config": model_config}

    return _dummy_generator_config_simple_two_choices


@pytest.fixture
def dummy_network_train_config_lan():
    """Fixture providing a dummy network train config for testing."""
    network_config = deepcopy(lanfactory.config.network_configs.network_config_mlp)
    network_config["layer_sizes"] = TEST_NETWORK_CONSTANTS_LAN.LAYER_SIZES
    network_config["activations"] = TEST_NETWORK_CONSTANTS_LAN.ACTIVATIONS
    network_config["train_output_type"] = TEST_NETWORK_CONSTANTS_LAN.TRAIN_OUTPUT_TYPE
    logger.info(
        "Network config from dummy_network_train_config_lan: %s", network_config
    )

    train_config = deepcopy(lanfactory.config.network_configs.train_config_mlp)
    train_config["n_epochs"] = TEST_TRAIN_CONSTANTS_LAN.N_EPOCHS
    train_config["cpu_batch_size"] = TEST_TRAIN_CONSTANTS_LAN.CPU_BATCH_SIZE
    train_config["gpu_batch_size"] = TEST_TRAIN_CONSTANTS_LAN.GPU_BATCH_SIZE
    train_config["optimizer"] = TEST_TRAIN_CONSTANTS_LAN.OPTIMIZER
    train_config["learning_rate"] = TEST_TRAIN_CONSTANTS_LAN.LEARNING_RATE
    logger.info("Train config from dummy_network_train_config_lan: %s", train_config)

    return {"network_config": network_config, "train_config": train_config}


@pytest.fixture
def dummy_network_train_config_cpn():
    """Fixture providing a dummy network train config for testing."""
    network_config = deepcopy(lanfactory.config.network_configs.network_config_mlp)
    network_config["layer_sizes"] = TEST_NETWORK_CONSTANTS_CPN.LAYER_SIZES
    network_config["activations"] = TEST_NETWORK_CONSTANTS_CPN.ACTIVATIONS
    network_config["train_output_type"] = TEST_NETWORK_CONSTANTS_CPN.TRAIN_OUTPUT_TYPE
    logger.info(
        "Network config from dummy_network_train_config_cpn: %s", network_config
    )

    train_config = deepcopy(lanfactory.config.network_configs.train_config_mlp)
    train_config["n_epochs"] = TEST_TRAIN_CONSTANTS_CPN.N_EPOCHS
    train_config["cpu_batch_size"] = TEST_TRAIN_CONSTANTS_CPN.CPU_BATCH_SIZE
    train_config["gpu_batch_size"] = TEST_TRAIN_CONSTANTS_CPN.GPU_BATCH_SIZE
    train_config["optimizer"] = TEST_TRAIN_CONSTANTS_CPN.OPTIMIZER
    train_config["learning_rate"] = TEST_TRAIN_CONSTANTS_CPN.LEARNING_RATE
    train_config["loss"] = TEST_TRAIN_CONSTANTS_CPN.LOSS
    logger.info("Train config from dummy_network_train_config_cpn: %s", train_config)

    return {"network_config": network_config, "train_config": train_config}


@pytest.fixture
def dummy_network_train_config_opn():
    """Fixture providing a dummy network train config for testing."""
    network_config = deepcopy(lanfactory.config.network_configs.network_config_mlp)
    network_config["layer_sizes"] = TEST_NETWORK_CONSTANTS_OPN.LAYER_SIZES
    network_config["activations"] = TEST_NETWORK_CONSTANTS_OPN.ACTIVATIONS
    network_config["train_output_type"] = TEST_NETWORK_CONSTANTS_OPN.TRAIN_OUTPUT_TYPE
    logger.info(
        "Network config from dummy_network_train_config_opn: %s", network_config
    )

    train_config = deepcopy(lanfactory.config.network_configs.train_config_mlp)
    train_config["n_epochs"] = TEST_TRAIN_CONSTANTS_OPN.N_EPOCHS
    train_config["cpu_batch_size"] = TEST_TRAIN_CONSTANTS_OPN.CPU_BATCH_SIZE
    train_config["gpu_batch_size"] = TEST_TRAIN_CONSTANTS_OPN.GPU_BATCH_SIZE
    train_config["optimizer"] = TEST_TRAIN_CONSTANTS_OPN.OPTIMIZER
    train_config["learning_rate"] = TEST_TRAIN_CONSTANTS_OPN.LEARNING_RATE
    train_config["loss"] = TEST_TRAIN_CONSTANTS_OPN.LOSS
    logger.info("Train config from dummy_network_train_config_opn: %s", train_config)

    return {"network_config": network_config, "train_config": train_config}


@pytest.fixture(autouse=True, scope="session")
def cleanup_afters_tests(request):
    def cleanup():
        logger.info("Cleaning up test data")
        clean_out_folder(folder=TEST_GENERATOR_CONSTANTS.TEST_FOLDER, dry_run=False)

    request.addfinalizer(cleanup)
