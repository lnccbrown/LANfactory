"""This module contains the JaxMLP class and the ModelTrainerJaxMLP class which
are used to train Jax based LANs and CPNs.
"""

import contextlib
import pickle
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from time import time
from typing import Any

import flax
import jax
import numpy as np
import optax
from flax import linen as nn
from flax.training import train_state
from frozendict import frozendict
from jax import numpy as jnp

from lanfactory.utils.util_funs import _create_training_history

try:
    import mlflow
except ImportError:
    print("mlflow not available")

# Exclusive upper bound for a randomly drawn training seed. It exceeds int32's max
# but fits in uint32, the range jax.random.PRNGKey accepts without x64 enabled.
_MAX_RANDOM_SEED = 4_000_000_000


def JaxMLPFactory(
    network_config: dict | str | None = None, train: bool = True
) -> "JaxMLP":
    """Factory function to create a JaxMLP object.
    Arguments
    ---------
        network_config (dict | str | None):
            Dictionary containing the network configuration or path to pickled config.
        train (bool):
            Whether the model should be trained or not.
    Returns
    -------
        JaxMLP class initialized with the correct network configuration.
    """
    if network_config is None:
        raise ValueError(
            "network_config must be provided (dict or path to pickle file)"
        )

    if isinstance(network_config, str):
        with open(network_config, "rb") as f:
            network_config_internal = pickle.load(f)
    elif isinstance(network_config, dict):
        network_config_internal = network_config
    else:
        raise ValueError(  # noqa: TRY004 - ValueError is the tested public contract
            "network_config argument is not passed as either a dictionary or a string (path to a file)!"
        )

    return JaxMLP(
        layer_sizes=network_config_internal["layer_sizes"],
        activations=network_config_internal["activations"],
        train_output_type=network_config_internal["train_output_type"],
        train=train,
    )


class JaxMLP(nn.Module):
    """JaxMLP class.
    Arguments
    ---------
        layer_sizes (Sequence[int]):
            Sequence of integers containing the sizes of the layers.
        activations (Sequence[str]):
            One activation name per layer ("relu", "tanh", "sigmoid" or
            "linear"). Entries past the last layer are not applied, but
            must still be valid names.
        train (bool):
            Whether the model should be set to training mode or not.
        train_output_type (str):
            The output type of the model during training.
    """

    network_type_dict: dict = frozendict({"logprob": "lan", "logits": "cpn"})
    layer_sizes: Sequence[int] = (100, 90, 80, 1)
    activations: Sequence[str] = ("tanh", "tanh", "tanh", "linear")
    train: bool = True
    # if train = False, output applies transform f
    # such that: f(train_output_type) = logprob
    train_output_type: str = "logprob"
    activations_dict = frozendict(
        {
            "relu": nn.relu,
            "tanh": nn.tanh,
            "sigmoid": nn.sigmoid,
            "linear": lambda x: x,
        }
    )
    # network_type: Optional[str] = "none"

    # Define network type
    # network_type = "lan" if train_output_type == "logprob" else "cpn"

    def setup(self) -> None:
        """Setup function for the JaxMLP class.
        Initializes the layers and activation functions.
        """
        if len(self.activations) < len(self.layer_sizes):
            raise ValueError(
                f"JaxMLP got {len(self.activations)} activations for "
                f"{len(self.layer_sizes)} layers; every layer needs one "
                f"(activations={list(self.activations)}, "
                f"layer_sizes={list(self.layer_sizes)})"
            )
        # TODO: Warn if unknown activation string used
        self.layers = [nn.Dense(layer_size) for layer_size in self.layer_sizes]
        # One entry per activation, "linear" included (as identity), so that
        # activation_funs[i] always belongs to layers[i].
        self.activation_funs = [
            self.activations_dict[activation] for activation in self.activations
        ]

        # Identification
        self.network_type = self.network_type_dict[self.train_output_type]

    def __call__(self, inputs: jnp.ndarray) -> jnp.ndarray:
        """Call function for the JaxMLP class.
        Performs forward pass through the network.

        Arguments
        ---------
            inputs (jax.numpy.ndarray):
                Input tensor.
        Returns
        -------
            jax.numpy.ndarray:
                Output tensor.
        """
        x = inputs

        for i, lyr in enumerate(self.layers):
            x = self.activation_funs[i](lyr(x))

        if (not self.train) and (self.train_output_type == "logprob"):
            pass  # identity: logprob networks already emit log-likelihoods
        elif (not self.train) and (self.train_output_type == "logits"):
            x = -jnp.log(1 + jnp.exp(-x))
        elif not self.train:  # pragma: no cover
            pass  # identity for any other output type

        return x

    def load_state_from_file(
        self, seed: int = 42, input_dim: int = 6, file_path: str | None = None
    ) -> flax.core.frozen_dict.FrozenDict:
        """Loads the state dictionary from a file.

        Arguments
        ---------
            seed (int):
                Seed for the random number generator.
            input_dim (int):
                Dimension of the input tensor.
            file_path (str):
                Path to the file containing the state dictionary.

        Returns
        -------
            flax.core.frozen_dict.FrozenDict:
                The state dictionary.
        """

        if file_path is None:  # pragma: no cover
            raise ValueError(
                "file_path argument needs to be specified! "
                + "(Currently Set to its default: None)"
            )

        with open(file_path, "rb") as file_:
            loaded_state_bytes = file_.read()

        if input_dim is None:
            # flax.serialization.from_bytes wants a reference state,
            # but also works without ....
            loaded_state = flax.serialization.from_bytes(None, loaded_state_bytes)

        else:  # pragma: no cover
            # potentially safer since we provide a reference
            # to flax.serialization.from_bytes
            rng_, key1_ = jax.random.split(jax.random.PRNGKey(42), 2)
            rng_, key2_ = jax.random.split(rng_)

            x = jax.random.uniform(key1_, (1, input_dim))
            state = self.init(key2_, x)

            loaded_state = flax.serialization.from_bytes(state, loaded_state_bytes)
        return loaded_state

    def make_forward_partial(
        self,
        seed: int = 42,
        input_dim: int = 6,
        state: str | dict | None = None,
        add_jitted: bool = False,
    ) -> tuple[Callable, Callable | None]:
        """Creates a partial function for the forward pass of the network.

        Arguments
        ---------
            seed (int):
                Seed for the random number generator.
            input_dim (int):
                Dimension of the input tensor.
            state (flax.core.frozen_dict.FrozenDict):
                The state dictionary (if not loaded from file).
            add_jitted (bool):
                Whether the partial function should be jitted or not.

        Returns
        -------
            Callable:
                The partial function for the forward pass of the network.
        """

        # Load state
        if isinstance(state, str):
            loaded_state = self.load_state_from_file(
                seed=seed, input_dim=input_dim, file_path=state
            )
        elif isinstance(state, dict):
            loaded_state = state
        else:
            raise ValueError(  # noqa: TRY004 - ValueError is the tested public contract
                "state argument has to be a dictionary or a string!"
            )

        # Make forward pass
        net_forward = partial(self.apply, loaded_state)

        # Jit forward pass
        if add_jitted:
            net_forward_jitted = jax.jit(net_forward)
        else:
            net_forward_jitted = None

        return net_forward, net_forward_jitted


class ModelTrainerJaxMLP:
    """Class for training JaxMLP models."""

    def __init__(
        self,
        train_config: dict,
        model: JaxMLP,
        train_dl: Any,
        valid_dl: Any,
        allow_abs_path_folder_generation: bool = False,
        pin_memory: bool = False,
        seed: int | None = None,
    ) -> None:
        """Initialize class for training JaxMLP models.

        Arguments
        ---------
            train_config (dict):
                Dictionary containing the training configuration.
            model (JaxMLP):
                The JaxMLP model to be trained.
            train_dl (torch.utils.data.DataLoader):
                The training data loader.
            valid_dl (torch.utils.data.DataLoader):
                The validation data loader.
            allow_abs_path_folder_generation (bool):
                Whether the folder for the output files should be created or not.
            pin_memory (bool):
                Whether the data loader should pin memory or not.
            seed (int):
                Seed for the random number generator.

        Returns
        -------
            ModelTrainerJaxMLP:
                The ModelTrainerJaxMLP object.

        """
        if "loss_dict" not in train_config:
            self.loss_dict: dict[str, dict] = {
                "huber": {"fun": optax.huber_loss, "kwargs": {"delta": 1}},
                "mse": {"fun": optax.l2_loss, "kwargs": {}},
                "bcelogit": {"fun": optax.sigmoid_binary_cross_entropy, "kwargs": {}},
            }
        else:  # pragma: no cover
            self.loss_dict = train_config["loss_dict"]

        if "lr_dict" not in train_config:
            # Todo: Add more schedules (for now warmup_cosine_decay_schedule)
            self.lr_dict: dict[str, float] = {
                "init_value": 0.0002,
                "peak_value": 0.02,
                "end_value": 0.0,
                "exponent": 1.0,  # note, exponent currently not used (optax bug)
            }
        else:  # use the caller-supplied schedule
            self.lr_dict = train_config["lr_dict"]

        self.train_config = train_config
        self.model = model
        self.train_dl = train_dl
        self.valid_dl = valid_dl
        self.pin_memory = pin_memory

        if seed is None:
            # Explicit int64: the legacy default is C long, which is 32-bit on
            # Windows and cannot represent _MAX_RANDOM_SEED.
            self.seed = int(np.random.randint(_MAX_RANDOM_SEED, dtype=np.int64))
        else:
            self.seed = seed
        self.allow_abs_path_folder_generation = allow_abs_path_folder_generation
        self.mlflow_on: bool = False

        self.__get_loss()
        self.apply_model_train = self.__make_apply_model(train=True)
        self.apply_model_eval = self.__make_apply_model(train=False)
        self.update_model = self.__make_update_model()

        self.training_history: str = (
            "Please run training for this attribute to be specified!"
        )
        self.state: str = "Please run training for this attribute to be specified!"

    def __get_loss(self) -> None:
        """Define loss function."""
        self.loss = partial(
            self.loss_dict[self.train_config["loss"]]["fun"],
            **self.loss_dict[self.train_config["loss"]]["kwargs"],
        )

    def __make_apply_model(self, train: bool = True) -> Callable:
        """Compile forward pass with loss aplication"""

        @jax.jit
        def apply_model_core(
            state: train_state.TrainState, features: jnp.ndarray, labels: jnp.ndarray
        ) -> tuple[Any, float] | float:
            def loss_fn(params: dict) -> tuple[float, jnp.ndarray]:
                pred = state.apply_fn(params, features)
                loss = self.loss(pred, labels)
                loss = jnp.mean(loss)
                return loss, pred

            if train:
                grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
                (loss, _pred), grads = grad_fn(state.params)
                return grads, loss
            else:
                loss, _pred = loss_fn(state.params)
                return loss

        return apply_model_core

    def __make_update_model(self) -> Callable:
        """Compile gradient application"""

        @jax.jit
        def update_model(
            state: train_state.TrainState, grads: dict
        ) -> train_state.TrainState:
            return state.apply_gradients(grads=grads)

        return update_model

    def __try_mlflow(self, run_id: str = "runid") -> None:
        """Helper function to initialize mlflow

        Arguments
        ---------
            run_id (str):
                The run id.
        """
        try:
            if mlflow.active_run() is None:
                mlflow.start_run(run_id=run_id)
            self.mlflow_on = True

            # Log params
            mlflow.log_params(self.train_config)

        except NameError:  # pragma: no cover
            print("No mlflow found, proceeding without logging")
        except Exception as e:  # pragma: no cover
            print(f"MLflow initialization failed: {e}")

    def create_train_state(self, rng: jax.random.PRNGKey) -> train_state.TrainState:
        """Create initial train state"""
        params = self.model.init(rng, jnp.ones((1, self.train_dl.dataset.input_dim)))
        lr_schedule = optax.warmup_cosine_decay_schedule(
            init_value=self.lr_dict["init_value"],
            peak_value=self.lr_dict["peak_value"],
            warmup_steps=self.train_dl.dataset.__len__(),
            decay_steps=self.train_dl.dataset.__len__() * self.train_config["n_epochs"],
            end_value=self.lr_dict["end_value"],
        )
        tx = optax.adam(learning_rate=lr_schedule)
        return train_state.TrainState.create(
            apply_fn=self.model.apply, params=params, tx=tx
        )

    def run_epoch(
        self,
        state: train_state.TrainState,
        train: bool = True,
        verbose: int = 1,
        epoch: int = 0,
        max_epochs: int = 0,
    ) -> tuple[train_state.TrainState, float]:
        """Run one epoch of training or validation
        Arguments
        ---------
            state (flax.core.frozen_dict.FrozenDict):
                The state dictionary.
            train (bool):
                Whether the model should is in training mode or not.
            verbose (int):
                The verbosity level.
            epoch (int):
                The current epoch.
            max_epochs (int):
                The maximum number of epochs.

        Returns
        -------
            tuple (flax.core.frozen_dict.FrozenDict, float):
                The state dictionary and the mean epoch loss.
        """
        if train:
            tmp_dataloader = self.train_dl
            train_str = "Training"
        else:
            tmp_dataloader = self.valid_dl
            train_str = "Validation"

        epoch_loss = []

        cnt_max = tmp_dataloader.__len__()  # total steps per epoch

        # Run training for one epoch
        start_time = time()
        for step, (X, y) in enumerate(tmp_dataloader):
            X_jax = jnp.array(X)
            y_jax = jnp.array(y)

            if train:
                grads, loss = self.apply_model_train(state, X_jax, y_jax)
                state = self.update_model(state, grads)
            else:
                loss = self.apply_model_eval(state, X_jax, y_jax)

            epoch_loss.append(loss)

            # Log training progress
            if (step % 100) == 0:
                if verbose == 2:  # pragma: no cover
                    print(
                        train_str
                        + " - Step: "
                        + str(step)
                        + " of "
                        + str(cnt_max)
                        + " - Loss: "
                        + str(loss)
                    )

                if self.mlflow_on:
                    with contextlib.suppress(Exception):
                        mlflow.log_metric("loss", float(loss), step=int(state.step))

                elif verbose == 1:  # pragma: no cover
                    if (step % 1000) == 0:
                        print(
                            train_str
                            + " - Step: "
                            + str(step)
                            + " of "
                            + str(cnt_max)
                            + " - Loss: "
                            + str(loss)
                        )
                else:
                    pass

        end_time = time()
        print(
            "Epoch "
            + str(epoch)
            + "/"
            + str(max_epochs)
            + " time: "
            + str(end_time - start_time)
            + "s"
        )

        mean_epoch_loss = np.mean(epoch_loss)
        return state, mean_epoch_loss

    def train_and_evaluate(
        self,
        output_folder: str | Path = "data/",
        output_file_id: str = "fileid",
        run_id: str = "runid",
        mlflow_on: bool = False,
        save_outputs: bool = True,
        verbose: int = 1,
        network_type: str | None = None,
        export_onnx: bool = True,
    ) -> train_state.TrainState:
        """Train and evaluate JAXMLP model.
        Arguments
        ---------

            output_folder (str):
                Path to the output folder.
            output_file_id (str):
                The file id.
            run_id (str):
                The run id.
            mlflow_on (bool):
                Whether to use mlflow or not.
            save_outputs (bool):
                Whether to save all files or not.
            verbose (int):
                The verbosity level.
            network_type (str | None):
                The network type ('lan', 'cpn', 'opn', ...), used in output
                filenames. When None it is inferred from train_output_type —
                which cannot distinguish cpn from opn (both use logits), so
                callers that know the type should pass it.
            export_onnx (bool):
                Whether to export the trained network to ONNX alongside the
                flax state (single-trial contract; the artifact HSSM consumes).
        Returns
        -------
            flax.core.frozen_dict.FrozenDict:
                The final state dictionary (model state).
        """
        output_folder = Path(output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)

        if mlflow_on:
            self.__try_mlflow(run_id=run_id)

        # Identify network type. Inference from train_output_type is a
        # fallback only: logits cannot distinguish cpn from opn, which used to
        # mislabel OPN artifacts as cpn.
        if network_type is None:
            if self.model.train_output_type == "logprob":
                network_type = "lan"
            elif self.model.train_output_type == "logits":
                network_type = "cpn"
            else:  # pragma: no cover - unreachable: JaxMLP.setup() raises on
                # train_output_type values outside network_type_dict
                network_type = "unknown"
                print(
                    'Model type identified as "unknown" because '
                    "the training_output_type attribute"
                    ' of the supplied jax model is neither "logprob", nor "logits"'
                )

        # Initialize Training history
        training_history = _create_training_history(self.train_config["n_epochs"])

        # Initialize network
        if not isinstance(self.seed, int):
            raise ValueError(  # noqa: TRY004 - ValueError is the tested public contract
                "seed argument is not an integer, "
                + "please specify a valid seed to make this code reproducible!"
            )
        else:
            rng = jax.random.PRNGKey(self.seed)

        rng, init_rng = jax.random.split(rng)
        state = self.create_train_state(init_rng)

        # Training loop over epochs
        for epoch in range(self.train_config["n_epochs"]):
            print("Epoch: " + str(epoch) + " of " + str(self.train_config["n_epochs"]))
            state, train_loss = self.run_epoch(
                state,
                train=True,
                verbose=verbose,
                epoch=epoch,
                max_epochs=self.train_config["n_epochs"],
            )

            state, test_loss = self.run_epoch(
                state,
                train=False,
                verbose=verbose,
                epoch=epoch,
                max_epochs=self.train_config["n_epochs"],
            )

            # Collect loss in training history
            training_history.iloc[epoch] = [int(epoch), float(test_loss)]

            if self.mlflow_on:
                # Per-epoch metrics under the cross-backend schema names
                # (HSSMSpine _docs/mlflow-schema.md), matching the torch trainer.
                # The per-100-step `loss` metric above is kept as-is.
                with contextlib.suppress(Exception):
                    mlflow.log_metrics(
                        {
                            "train_loss": float(train_loss),
                            "val_loss": float(test_loss),
                        },
                        step=int(epoch),
                    )

            print(
                "Epoch: {} / {}, test_loss: {}".format(
                    epoch, self.train_config["n_epochs"], test_loss
                )
            )

        # Set some final attributes
        self.training_history = training_history
        self.state = state

        # Saving
        full_path = str(
            output_folder / (run_id + "_" + network_type + "_" + output_file_id + "_")
        )

        if save_outputs:
            training_history_path = f"{full_path}_jax_training_history.csv"
            training_history.to_csv(training_history_path)
            print("Saving training history to: " + training_history_path)

            # Serialize parameter state
            byte_output = flax.serialization.to_bytes(state.params)

            # Write to file
            train_state_path = f"{full_path}_train_state.jax"
            with open(train_state_path, "wb") as state_file:
                state_file.write(byte_output)
            print("Saving model parameters to: " + train_state_path)

            config_path = f"{full_path}_train_config.pickle"
            with open(config_path, "wb") as config_file:
                pickle.dump(self.train_config, config_file)
            print("Saving training config to: " + config_path)

            data_details_path = f"{full_path}_data_details.pickle"
            with open(data_details_path, "wb") as data_details_file:
                pickle.dump(
                    {
                        "train_data_generator_config": self.train_dl.dataset.data_generator_config,
                        "train_data_model_config": self.train_dl.dataset.data_model_config,
                        "train_data_file_ids": self.train_dl.dataset.file_ids,
                        "valid_data_generator_config": self.valid_dl.dataset.data_generator_config,
                        "valid_data_model_config": self.valid_dl.dataset.data_model_config,
                        "valid_data_file_ids": self.valid_dl.dataset.file_ids,
                    },
                    data_details_file,
                )
            print("Saving training data details to: " + data_details_path)

            # ONNX export (single-trial contract) — the artifact HSSM consumes.
            # Mirrors the torch trainer's _save_onnx step; previously the jax
            # path produced only flax bytes, which nothing downstream reads.
            onnx_path = None
            if export_onnx:
                try:
                    from functools import partial as _partial

                    from lanfactory.onnx.jax_export import export_forward_to_onnx

                    # Export the EVAL head, not the raw training head: for
                    # logits networks (cpn/opn) eval applies logsigmoid, which
                    # is what the torch exporters emit and what HSSM consumes
                    # as log-likelihood. Parameters are head-independent, so
                    # the trained state applies to the eval twin unchanged.
                    eval_model = JaxMLP(
                        layer_sizes=self.model.layer_sizes,
                        activations=self.model.activations,
                        train_output_type=self.model.train_output_type,
                        train=False,
                    )
                    onnx_path = f"{full_path}_model.onnx"
                    export_forward_to_onnx(
                        _partial(eval_model.apply, state.params),
                        input_shape=int(self.train_dl.dataset.input_dim),
                        output_onnx_file=onnx_path,
                        model_name=network_type,
                    )
                    print("Saving ONNX export to: " + onnx_path)
                except Exception as e:
                    onnx_path = None
                    print(f"Failed to export ONNX: {e}")

            if self.mlflow_on:
                try:
                    mlflow.log_artifact(
                        training_history_path, artifact_path="training_output"
                    )
                    mlflow.log_artifact(
                        train_state_path, artifact_path="training_output"
                    )
                    mlflow.log_artifact(config_path, artifact_path="training_output")
                    mlflow.log_artifact(
                        data_details_path, artifact_path="training_output"
                    )
                    if onnx_path is not None:
                        mlflow.log_artifact(onnx_path, artifact_path="training_output")
                    mlflow.end_run()
                except Exception as e:
                    print(f"Failed to log artifacts to MLflow: {e}")

        return state
