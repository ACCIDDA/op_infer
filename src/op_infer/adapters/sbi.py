"""Bounded native sbi NPE adapter for masked cohorts and seed ensembles.

This adapter wraps native sbi density estimation;
it implements neither flows nor posterior calibration. CPU or one explicitly
selected CUDA device, float32, single-round training and full-real parameter
support are the qualified scope.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import tempfile
import warnings
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from op_infer.adapters._sbi_training import (
    CHECKED_COHORTS,
    bank_digest,
    borrow_simulations,
    require_checkpoint_runtime,
    restore_training,
    training_checkpoints,
)
from op_infer.adapters.rng import torch_generators
from op_infer.posterior import (
    ArtifactReference,
    BackendVersion,
    Coordinate,
    Posterior,
    Provenance,
    SampledVariable,
)
from op_infer.rng import RandomKey  # noqa: TC001 - Pydantic field resolution

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from types import ModuleType

    from torch import Tensor
    from torch.distributions import Distribution
    from torch.nn import Module


__all__ = [
    "NpeEnsemble",
    "NpeFit",
    "NpeSettings",
    "build_masked_set_embedding",
    "fit_npe",
    "load_npe",
    "npe_settings_reference",
    "save_npe",
    "sbi_backend_versions",
]


class NpeSettings(BaseModel):
    """Immutable architecture, training controls, named parameters and task key.

    Examples:
        >>> settings = NpeSettings(
        ...     key=RandomKey(seed=2026, stream="training"),
        ...     parameter_names=("theta", "latent"),
        ...     n_max=3,
        ...     feature_dim=2,
        ... )
        >>> settings.parameter_names, settings.n_max
        (('theta', 'latent'), 3)
        >>> npe_settings_reference(settings).kind
        'sbi-npe-settings-v1'
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    key: RandomKey
    parameter_names: tuple[str, ...]
    n_max: int = Field(ge=1)
    feature_dim: int = Field(ge=1)
    latent_dim: int = Field(default=16, ge=1)
    embedding_dim: int = Field(default=16, ge=1)
    hidden_features: int = Field(default=32, ge=1)
    num_transforms: int = Field(default=3, ge=1)
    mask_probability: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    batch_size: int = Field(default=128, ge=2)
    validation_fraction: float = Field(default=0.1, gt=0.0, lt=1.0, allow_inf_nan=False)
    max_epochs: int = Field(default=200, ge=1)
    stop_after_epochs: int = Field(default=20, ge=1)
    learning_rate: float = Field(default=5e-4, gt=0.0, allow_inf_nan=False)
    model: Literal["maf"] = "maf"
    device: str = Field(
        default="cpu",
        pattern=r"^(cpu|cuda:(0|[1-9][0-9]*))$",
        exclude_if=lambda value: value == "cpu",
    )

    @model_validator(mode="after")
    def _names(self) -> NpeSettings:
        """Return settings with a complete distinct scalar parameter layout.

        Raises:
            ValueError: Parameter names are missing or repeated.
        """
        if not self.parameter_names or len(set(self.parameter_names)) != len(
            self.parameter_names
        ):
            msg = "NPE requires distinct nonempty parameter names"
            raise ValueError(msg)
        for name in self.parameter_names:
            Coordinate(name=name, labels=(0,))
        return self


def _native() -> tuple[ModuleType, ModuleType, ModuleType]:
    """Load optional native Torch and sbi dependencies on first use.

    Returns:
        Torch, sbi inference, and sbi neural network modules.

    Raises:
        ImportError: The optional sbi extra is missing.
    """
    try:
        return (
            importlib.import_module("torch"),
            importlib.import_module("sbi.inference"),
            importlib.import_module("sbi.neural_nets"),
        )
    except ImportError as error:
        msg = "Install op_infer[sbi] for the native NPE adapter"
        raise ImportError(msg) from error


def sbi_backend_versions(*, device: str = "cpu") -> tuple[BackendVersion, ...]:
    """Return exact runtime and, for CUDA, device identities."""
    versions = tuple(
        BackendVersion(
            name=name,
            version=platform.python_version()
            if name == "python"
            else importlib.metadata.version(name),
        )
        for name in ("numpy", "python", "sbi", "torch")
    )
    target = _npe_device(device)
    if target.type == "cpu":
        return versions
    torch, _inference, _nets = _native()
    capability = torch.cuda.get_device_capability(target)
    return (
        BackendVersion(
            name="cuda-device",
            version=(
                f"{torch.cuda.get_device_name(target)}; "
                f"capability={capability[0]}.{capability[1]}"
            ),
        ),
        BackendVersion(name="cuda-runtime", version=str(torch.version.cuda)),
        *versions,
    )


def npe_settings_reference(settings: NpeSettings) -> ArtifactReference:
    """Return the canonical architecture/control/key identity expected in provenance."""
    return ArtifactReference.from_bytes(
        settings.model_dump_json().encode(), kind="sbi-npe-settings-v1"
    )


def _npe_device(device: str) -> Any:  # noqa: ANN401
    """Return one available qualified CPU or explicit CUDA device.

    Raises:
        ValueError: The requested CUDA device is unavailable.
    """
    torch, _inference, _nets = _native()
    try:
        target = torch.device(device)
    except (RuntimeError, ValueError) as error:
        msg = f"Invalid NPE device: {device}"
        raise ValueError(msg) from error
    if target.type == "cuda" and (
        not torch.cuda.is_available()
        or target.index is None
        or target.index >= torch.cuda.device_count()
    ):
        msg = f"NPE CUDA device is unavailable: {device}"
        raise ValueError(msg)
    return target


@contextmanager
def _torch_scope(key: RandomKey, *, device: str = "cpu") -> Iterator[None]:
    """Install addressed CPU/CUDA streams and restore both ambient states."""
    torch, _inference, _nets = _native()
    target = _npe_device(device)
    cpu_generator = torch_generators((key,))[0]
    cuda_generator = (
        torch_generators((key,), device=target)[0] if target.type == "cuda" else None
    )
    cuda_devices = [target.index] if target.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.set_rng_state(cpu_generator.get_state())
        if cuda_generator is not None:
            torch.cuda.set_rng_state(cuda_generator.get_state(), device=target)
        dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            yield
        finally:
            torch.set_default_dtype(dtype)


def _presence(features: Tensor, settings: NpeSettings) -> Tensor:
    """Return per-cohort presence while refusing partial NaN rows and infinities.

    Raises:
        ValueError: The design shape or absence encoding is invalid.
    """
    torch, _inference, _nets = _native()
    if features.ndim != 3 or tuple(features.shape[-2:]) != (
        settings.n_max,
        settings.feature_dim,
    ):
        msg = "Expected (batch, design units, features) for this NPE design"
        raise ValueError(msg)
    missing = torch.isnan(features)
    absent = missing.all(-1)
    if bool((missing.any(-1) & ~absent).any()) or bool(torch.isinf(features).any()):
        msg = (
            "Missing units require all-NaN rows; "
            "partial NaNs and infinities are invalid"
        )
        raise ValueError(msg)
    return cast("Tensor", ~absent)


def build_masked_set_embedding(settings: NpeSettings) -> Module:
    """Build per-cohort mean/count pooling with training-only unit removal.

    Returns:
        A native Torch module mapping (batch, units, features) to embeddings.
        State dictionaries are portable through this factory; no local class
        object is serialized.
    """
    torch, _inference, _nets = _native()

    class MaskedSetEmbedding(torch.nn.Module):  # type: ignore[misc, name-defined]
        def __init__(self) -> None:
            super().__init__()
            options = {"dtype": torch.float32, "device": "cpu"}
            self.unit = torch.nn.Sequential(
                torch.nn.Linear(
                    settings.feature_dim, settings.hidden_features, **options
                ),
                torch.nn.ReLU(),
                torch.nn.Linear(
                    settings.hidden_features, settings.latent_dim, **options
                ),
                torch.nn.ReLU(),
            )
            self.head = torch.nn.Sequential(
                torch.nn.Linear(
                    settings.latent_dim + 1, settings.embedding_dim, **options
                ),
                torch.nn.ReLU(),
            )

        def forward(self, features: Tensor) -> Tensor:
            """Embed each cohort using its own presence count."""
            present = _presence(features, settings)
            if self.training and settings.mask_probability > 0:
                remove = (
                    torch.rand(
                        len(features), device=features.device, dtype=torch.float32
                    )
                    < settings.mask_probability
                ) & (present.sum(-1) > 1)
                scores = torch.rand(
                    present.shape, device=features.device, dtype=torch.float32
                ).masked_fill(~present, -1.0)
                victim = scores.argmax(-1)
                present = present.clone()
                present[
                    torch.arange(len(features), device=features.device)[remove],
                    victim[remove],
                ] = False
            return cast("Tensor", self.head(self._pool(features, present)))

        def _pool(self, features: Tensor, present: Tensor) -> Tensor:
            weights = present.unsqueeze(-1).to(features.dtype)
            encoded = self.unit(torch.nan_to_num(features, nan=0.0)) * weights
            count = weights.sum(1)
            pooled = encoded.sum(1) / count.clamp_min(1.0)
            return cast("Tensor", torch.cat((pooled, count / settings.n_max), dim=-1))

        def inactive(self, features: Tensor) -> float:
            """Find the largest share of rows for which a layer is zero.

            The rows are present units in the first two layers, and cohorts in the
            last one. A layer is zero for a row if all its ReLU units are. It then
            passes on nothing about the row, and the row gives it no gradient.

            Returns:
                1 if a layer is zero for all rows. Training does not repair this.
            """
            present = _presence(features, settings)
            rows, shares = features[present], []
            for layer in self.unit:
                rows = layer(rows)
                if isinstance(layer, torch.nn.ReLU):
                    shares.append(rows)
            shares.append(self.head(self._pool(features, present)))
            return max(
                float((rows == 0).all(-1).to(torch.float32).mean())
                for rows in shares
                if len(rows)
            )

    return cast("Module", MaskedSetEmbedding())


def _native_builder(nets: ModuleType, settings: NpeSettings) -> Any:  # noqa: ANN401
    """Return the native function that builds the density estimator from a bank."""
    return nets.posterior_nn(
        model=settings.model,
        embedding_net=build_masked_set_embedding(settings),
        hidden_features=settings.hidden_features,
        num_transforms=settings.num_transforms,
        z_score_theta="independent",
        z_score_x="none",
    )


def _unconditioned(estimator: object, settings: NpeSettings) -> str | None:
    """Find a parameter that does not depend on the data.

    The first parameter of a masked autoregressive transform receives no data, and the
    native network shuffles the order between transforms. A parameter that comes first
    in all of them never depends on the data. One parameter alone is not affected.

    Returns:
        Its name, or None if the order cuts off no parameter.

    Raises:
        RuntimeError: The native network has another structure than expected.
    """
    names = settings.parameter_names
    if len(names) == 1:
        return None
    orders = [
        module._permutation.tolist()  # noqa: SLF001
        for module in cast("Any", estimator).modules()
        if type(module).__name__ == "RandomPermutation"
    ]
    if len(orders) != settings.num_transforms or any(
        sorted(order) != list(range(len(names))) for order in orders
    ):
        msg = "The native density estimator has an unexpected parameter order"
        raise RuntimeError(msg)
    current = list(range(len(names)))
    first = {0}
    # The order after the last transform has no transform to affect.
    for order in orders[:-1]:
        current = [current[index] for index in order]
        first.add(current[0])
    return names[first.pop()] if len(first) == 1 else None


# A new embedding may have no layer that is zero for a larger share of the data.
_LARGEST_INACTIVE_SHARE = 0.9
_ATTEMPTS = 100


def _inactive_share(estimator: object, observations: Tensor) -> float:
    """Find the share of the first training cohorts that a layer is zero for.

    Args:
        estimator: Native density estimator with a set embedding.
        observations: Training cohorts in the order of the native split. At most
            ``CHECKED_COHORTS`` are used.

    Returns:
        Largest share of the layers, as from ``inactive``. Uses no random numbers.
    """
    torch, _inference, _nets = _native()
    network = cast("Any", estimator)
    embedding = next(m for m in network.modules() if hasattr(m, "inactive"))
    device = next(embedding.parameters()).device
    with torch.no_grad():
        return float(embedding.inactive(observations[:CHECKED_COHORTS].to(device)))


def _warn_inactive(native: Any, observations: Tensor) -> None:  # noqa: ANN401
    """Warn if no parameter depends on the data, before or after training."""
    rows = observations[native.train_indices[:CHECKED_COHORTS]]
    if _inactive_share(native._neural_net, rows) == 1:  # noqa: SLF001
        warnings.warn(
            "All units of a layer of the set embedding are zero for the training "
            "data, so no parameter depends on their values. Use a lower learning_rate, "
            "larger hidden_features, latent_dim and embedding_dim, or standardized "
            "features. A checkpoint of version 0.0.4 or earlier can have this from the "
            "start: fit again without it",
            stacklevel=3,
        )


def _conditioned_builder(
    nets: ModuleType, settings: NpeSettings
) -> Callable[[Tensor, Tensor], object]:
    """Build native networks until every parameter can depend on the data.

    Neither the parameter order nor an inactive embedding may prevent it. Each attempt
    takes the next random numbers of the fitting key. A network that is accepted at once
    is therefore the same as the native one.

    Returns:
        A builder for the native trainer.
    """
    # The embedding is drawn here, before the trainer divides the simulations.
    native = _native_builder(nets, settings)

    def build(theta: Tensor, observations: Tensor) -> object:
        builder = native
        for _ in range(_ATTEMPTS):
            estimator = builder(theta, observations)
            while _unconditioned(estimator, settings) is not None:
                estimator = builder(theta, observations)
            if _inactive_share(estimator, observations) <= _LARGEST_INACTIVE_SHARE:
                return estimator
            # This draws another embedding, which the networks above have in common.
            builder = _native_builder(nets, settings)
        msg = (
            "A layer of the set embedding is zero for more than "
            f"{_LARGEST_INACTIVE_SHARE:.0%} of the training data in {_ATTEMPTS} "
            "initializations. Standardize the features or use larger hidden_features, "
            "latent_dim and embedding_dim"
        )
        raise ValueError(msg)

    return build


@dataclass(frozen=True)
class NpeFit:
    """Native density estimator with its exact fit identity; no gate verdict."""

    estimator: object = field(repr=False)
    settings: NpeSettings
    provenance: Provenance
    n_simulations: int
    epochs: int


def _weights_digest(weights: dict[str, Any]) -> str:
    """Return a complete native tensor-state integrity digest."""
    digest = hashlib.sha256()
    for name, value in sorted(weights.items()):
        array = value.detach().cpu().numpy()
        digest.update(str((name, array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return "sha256:" + digest.hexdigest()


def _state_digest(estimator: object) -> str:
    """Return a deterministic native state-dictionary integrity digest."""
    return _weights_digest(cast("Any", estimator).state_dict())


def _require_provenance(settings: NpeSettings, provenance: Provenance) -> None:
    """Check declared estimator settings and exact installed backend identities.

    Raises:
        ValueError: Runtime or settings differ from the caller's provenance.
    """
    if provenance.estimator_settings != npe_settings_reference(
        settings
    ) or provenance.backend_versions != sbi_backend_versions(device=settings.device):
        msg = "NPE provenance settings or backend versions mismatch"
        raise ValueError(msg)


def _prepare_bank(
    theta: Tensor,
    observations: Tensor,
    prior: Distribution,
    settings: NpeSettings,
    *,
    borrow_bank: bool,
) -> tuple[Tensor, Tensor]:
    """Validate the effective training bank in bounded chunks.

    Raises:
        ValueError: Array layout, prior support/device or absence encoding differ.
    """
    torch, _inference, _nets = _native()
    target = _npe_device(settings.device)
    if type(borrow_bank) is not bool:
        msg = "borrow_bank must be a boolean"
        raise ValueError(msg)
    if borrow_bank and any(
        not isinstance(value, torch.Tensor)
        or value.device.type != "cpu"
        or value.dtype != torch.float32
        or not value.is_contiguous()
        or value.requires_grad
        for value in (theta, observations)
    ):
        msg = "Borrowed banks require contiguous CPU float32 tensors without gradients"
        raise ValueError(msg)
    theta = torch.as_tensor(theta, dtype=torch.float32, device="cpu")
    observations = torch.as_tensor(observations, dtype=torch.float32, device="cpu")
    if (
        theta.ndim != 2
        or theta.shape != (len(observations), len(settings.parameter_names))
        or len(theta) < 10
    ):
        msg = "NPE needs at least ten finite, aligned named parameter/observation rows"
        raise ValueError(msg)
    support: Any = prior.support
    while hasattr(support, "base_constraint"):
        support = support.base_constraint
    if support is not torch.distributions.constraints.real:
        msg = (
            "Masked direct NPE requires full-real prior support; "
            "transform bounded parameters first"
        )
        raise ValueError(msg)
    # Validation must not allocate boolean masks for the whole mapped bank.
    rows = max(
        1,
        (8 * 1024 * 1024)
        // (
            (settings.n_max * settings.feature_dim + len(settings.parameter_names)) * 4
        ),
    )
    for start in range(0, len(theta), rows):
        parameters = theta[start : start + rows]
        _presence(observations[start : start + rows], settings)
        try:
            prior_log_prob = prior.log_prob(parameters.to(target))
        except RuntimeError as error:
            msg = "The native prior must use the declared NPE device"
            raise ValueError(msg) from error
        if not bool(torch.isfinite(parameters).all()) or not bool(
            torch.isfinite(prior_log_prob).all()
        ):
            msg = "Training parameters must lie in the supplied prior's finite support"
            raise ValueError(msg)
    return theta, observations


def fit_npe(  # noqa: PLR0913
    theta: Tensor,
    observations: Tensor,
    *,
    prior: Distribution,
    settings: NpeSettings,
    provenance: Provenance,
    checkpoint_path: str | Path | None = None,
    resume_from: str | Path | None = None,
    until_epoch: int | None = None,
    checkpoint_interval: int = 1,
    borrow_bank: bool = False,
) -> NpeFit:
    """Train one native sbi NPE on a prespecified, prior-coherent simulation bank.

    Used by masked-cohort design workflows. The caller
    owns the prior/observation/acceptance provenance. Full-real parameter support
    is required because masked inference samples the estimator directly, bypassing
    DirectPosterior's prior-support rejection. Transform bounded parameters before
    fitting and record that transformation in prior/parameter provenance.

    ``checkpoint_path`` saves resumable native training boundaries, distinct from
    ``save_npe`` inference snapshots. ``resume_from`` requires the same ordered
    effective training bank, complete provenance, settings and runtime. The
    optional ``until_epoch`` is a cumulative completed-epoch limit for this call;
    the original native budget permits ``settings.max_epochs + 1`` epochs.
    With two or more parameters, the native network can leave one of them independent
    of the data. Such a network is built again with the next random numbers of the
    training key; a network with one transform is refused. The network is also built
    again if all units of a layer of the set embedding are zero for more than 90% of the
    first 256 training simulations, which happens with few units. If training makes a
    layer zero for all of them, a warning says that the fit ignores the data.
    Chunk boundaries do not change the declared full budget or early-stop rule.
    Checkpoints require qualified sbi 0.27.0/0.28.0 and serialized CPU calls,
    like native fitting.
    ``borrow_bank=True`` retains contiguous CPU float32 tensors (including native
    tensors backed by copy-on-write NumPy memory maps) without full observation
    copies. Keep their storage immutable for the duration of fitting. Native
    parameter standardization still materializes the training theta subset.

    Args:
        theta: Aligned simulation-by-parameter training targets.
        observations: Simulation-by-unit-by-feature data, with all-NaN absent units.
        prior: Native full-real-support prior used to generate the training bank,
            with distribution tensors on the declared execution device.
        settings: Fixed architecture, full native epoch budget and training key.
        provenance: Independently supplied scientific/settings/runtime contract.
        checkpoint_path: Optional atomic output for resumable training boundaries.
        resume_from: Previous training checkpoint, requiring the same effective bank.
        until_epoch: Optional cumulative completed-epoch limit, at least two.
        checkpoint_interval: Positive interval between checkpointed complete epochs;
            the first epoch and requested chunk limit are also saved.
        borrow_bank: Retain original CPU float32 observation storage without full
            bank copies; requires contiguous tensors and qualified sbi 0.27.0/0.28.0.

    Returns:
        Native float32 fit on the declared device, retaining named variables and
        exact provenance.

    Raises:
        ValueError: Data, prior support or provenance do not meet this contract, two or
            more parameters have only one transform, a parameter does not depend on
            the data in the checkpoint to resume, or 100 initializations of the set
            embedding have a layer that is zero for more than 90% of the data.
    """
    _torch, inference, nets = _native()
    _require_provenance(settings, provenance)
    if len(settings.parameter_names) > 1 and settings.num_transforms < 2:
        msg = (
            "Two or more parameters need num_transforms >= 2. With one transform, the "
            "first parameter does not depend on the data"
        )
        raise ValueError(msg)
    target = _npe_device(settings.device)
    limit = settings.max_epochs + 1 if until_epoch is None else until_epoch
    if (
        type(limit) is not int
        or not 2 <= limit <= settings.max_epochs + 1
        or type(checkpoint_interval) is not int
        or checkpoint_interval < 1
        or (until_epoch is not None and checkpoint_path is None)
    ):
        msg = (
            "Use integer epoch controls within the full budget, until_epoch >= 2 "
            "and a checkpoint path"
        )
        raise ValueError(msg)
    checkpointed = checkpoint_path is not None or resume_from is not None
    if checkpointed and target.type != "cpu":
        msg = "NPE training checkpoints currently require device='cpu'"
        raise ValueError(msg)
    if checkpointed or borrow_bank:
        require_checkpoint_runtime()
    theta, observations = _prepare_bank(
        theta, observations, prior, settings, borrow_bank=borrow_bank
    )
    bank = bank_digest(theta, observations) if checkpointed else ""
    with (
        tempfile.TemporaryDirectory(prefix="op-infer-npe-") as logs,
        _torch_scope(settings.key, device=settings.device),
        closing(
            importlib.import_module("torch.utils.tensorboard").SummaryWriter(logs)
        ) as writer,
    ):
        builder = _conditioned_builder(nets, settings)
        tracker = importlib.import_module("sbi.utils.tracking").TensorBoardTracker(
            writer
        )
        native = inference.NPE(
            prior=prior,
            density_estimator=builder,
            device=settings.device,
            show_progress_bars=False,
            tracker=tracker,
        )
        if borrow_bank:
            borrow_simulations(native, theta, observations)
        else:
            native.append_simulations(
                theta,
                observations,
                exclude_invalid_x=False,
                data_device="cpu",
            )
        if len(native.get_simulations()[0]) != len(theta):
            msg = "Native sbi unexpectedly excluded simulation rows"
            raise RuntimeError(msg)
        if resume_from is not None:
            restore_training(
                native,
                resume_from,
                settings=settings,
                provenance=provenance,
                bank=bank,
                n_simulations=len(theta),
                until_epoch=limit,
            )
            network = cast("Any", native)._neural_net  # noqa: SLF001
            name = _unconditioned(network, settings)
            if name is not None:
                msg = f"In this checkpoint {name!r} does not depend on the data; refit"
                raise ValueError(msg)
            _warn_inactive(native, observations)
        with training_checkpoints(
            native,
            path=checkpoint_path,
            settings=settings,
            provenance=provenance,
            bank=bank,
            until_epoch=limit,
            interval=checkpoint_interval,
        ):
            estimator = native.train(
                training_batch_size=settings.batch_size,
                validation_fraction=settings.validation_fraction,
                max_num_epochs=limit - 1,
                stop_after_epochs=settings.stop_after_epochs,
                learning_rate=settings.learning_rate,
                show_train_summary=False,
                resume_training=resume_from is not None,
            )
        estimator.eval()
        _warn_inactive(native, observations)
    return NpeFit(estimator, settings, provenance, len(theta), int(native.epoch))


def _ensemble_reference(members: tuple[NpeFit, ...]) -> ArtifactReference:
    """Return the ordered native member/settings/state identities."""
    payload = [
        {
            "settings": m.settings.model_dump(mode="json"),
            "provenance": m.provenance.identity,
            "state": _state_digest(m.estimator),
        }
        for m in members
    ]
    return ArtifactReference.from_bytes(
        json.dumps(payload, sort_keys=True).encode(), kind="sbi-seed-ensemble-v1"
    )


@dataclass(frozen=True)
class NpeEnsemble:
    """Equal-weight native seed members, distinct from MCMC chains.

    Members must agree on prior, model, design, code, target and all settings
    except the training key. Gate-driven retraining creates a new ensemble and
    provenance; it never turns a failed calibration result into a pass by itself.
    """

    members: tuple[NpeFit, ...]

    def __post_init__(self) -> None:
        """Validate the complete common scientific and training contract.

        Raises:
            ValueError: Members are absent, mismatched or share effective seeds.
        """
        if not isinstance(self.members, tuple) or not self.members:
            msg = "NPE ensembles require a nonempty immutable tuple of members"
            raise ValueError(msg)
        first = self.members[0]
        controls = first.settings.model_dump(exclude={"key"})
        for member in self.members:
            _require_provenance(member.settings, member.provenance)
            if member.settings.model_dump(exclude={"key"}) != controls:
                msg = "NPE ensemble settings mismatch"
                raise ValueError(msg)
            member.provenance.require_match(
                first.provenance.model_copy(
                    update={
                        "estimator_settings": member.provenance.estimator_settings,
                    }
                )
            )
        torch_generators(tuple(m.settings.key for m in self.members))

    def sample(
        self,
        observation: Tensor,
        *,
        per_seed: int,
        key: RandomKey,
    ) -> Posterior[Tensor]:
        """Draw exactly per_seed samples from every native estimator.

        Returns:
            Native named posterior with separate seed/draw coordinates and
            conditioning/member/sampling provenance. Latent-state variables can
            be named parameters and are retained for subsequent forecasting.

        Raises:
            ValueError: Observation layout or draw count is invalid.
        """
        torch, _inference, _nets = _native()
        settings = self.members[0].settings
        if isinstance(per_seed, bool) or not isinstance(per_seed, int) or per_seed < 2:
            msg = "per_seed must be an integer >= 2"
            raise ValueError(msg)
        target = _npe_device(settings.device)
        condition = torch.as_tensor(observation, dtype=torch.float32, device=target)
        if condition.ndim != 2:
            msg = "Sample one cohort (design units, features) at a time"
            raise ValueError(msg)
        torch_generators((*tuple(m.settings.key for m in self.members), key))
        condition = condition.unsqueeze(0)
        _presence(condition, settings)
        parts = []
        with _torch_scope(key, device=settings.device), torch.no_grad():
            for member in self.members:
                estimator = cast("Any", member.estimator).eval()
                parts.append(
                    estimator.sample((per_seed,), condition=condition).reshape(
                        per_seed, len(settings.parameter_names)
                    )
                )
        values = torch.stack(parts)
        if not bool(torch.isfinite(values).all()):
            msg = "NPE produced non-finite draws; retain a failed fit/sample record"
            raise ValueError(msg)
        references = {
            "ensemble": _ensemble_reference(self.members).model_dump(mode="json"),
            "sample_key": key.model_dump(mode="json"),
            "per_seed": per_seed,
            "condition": hashlib.sha256(
                condition.detach().cpu().numpy().tobytes()
            ).hexdigest(),
        }
        provenance = self.members[0].provenance.model_copy(
            update={
                "estimator_stage": "reporting",
                "estimator_settings": ArtifactReference.from_bytes(
                    json.dumps(references, sort_keys=True).encode(),
                    kind="sbi-reporting-samples-v1",
                ),
            }
        )
        return Posterior(
            tuple(
                SampledVariable(name, values[:, :, i], ())
                for i, name in enumerate(settings.parameter_names)
            ),
            (
                Coordinate(
                    name="seed",
                    labels=tuple(
                        m.settings.key.model_dump_json() for m in self.members
                    ),
                ),
                Coordinate(name="draw", labels=tuple(range(per_seed))),
            ),
            provenance,
            sample_axis="seed",
        )


def save_npe(fit: NpeFit, path: str | Path) -> None:
    """Save state tensors and primitive metadata, never a native estimator object."""
    torch, _inference, _nets = _native()
    _require_provenance(fit.settings, fit.provenance)
    payload = {
        "schema_version": 1,
        "settings": fit.settings.model_dump_json(),
        "provenance": fit.provenance.model_dump_json(),
        "n_simulations": fit.n_simulations,
        "epochs": fit.epochs,
        "state_digest": _state_digest(fit.estimator),
        "state": cast("Any", fit.estimator).state_dict(),
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, scratch = tempfile.mkstemp(
        dir=destination.parent, prefix="npe-", suffix=".tmp.pt"
    )
    os.close(descriptor)
    try:
        torch.save(payload, scratch)
        Path(scratch).replace(destination)
    finally:
        Path(scratch).unlink(missing_ok=True)


def load_npe(path: str | Path, *, expected: Provenance) -> NpeFit:
    """Load tensor-only weights after independently supplied provenance matches.

    Returns:
        Reconstructed native estimator in evaluation mode.

    Raises:
        ValueError: Schema, provenance, runtime, settings or weight integrity differ.
    """
    torch, _inference, nets = _native()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema_version") != 1:
        msg = "Unknown NPE artifact schema"
        raise ValueError(msg)
    provenance = Provenance.load_json(payload["provenance"], expected=expected)
    if _weights_digest(payload["state"]) != payload["state_digest"]:
        msg = "NPE state integrity mismatch"
        raise ValueError(msg)
    settings = NpeSettings.model_validate_json(payload["settings"])
    _require_provenance(settings, provenance)
    target = _npe_device(settings.device)
    with _torch_scope(settings.key, device=settings.device):
        builder = _native_builder(nets, settings)
        dummy_theta = torch.stack(
            (
                -torch.ones(len(settings.parameter_names)),
                torch.ones(len(settings.parameter_names)),
            )
        )
        dummy_x = torch.zeros(
            (2, settings.n_max, settings.feature_dim), dtype=torch.float32
        )
        estimator = builder(dummy_theta, dummy_x)
        estimator.load_state_dict(payload["state"], strict=True)
        estimator.to(target)
        estimator.eval()
    if _state_digest(estimator) != payload["state_digest"]:
        msg = "NPE state integrity mismatch"
        raise ValueError(msg)
    name = _unconditioned(estimator, settings)
    if name is not None:
        warnings.warn(
            f"In the fit {str(path)!r}, {name!r} does not depend on the data: its "
            "posterior is a Gaussian with the mean and standard deviation of its "
            "prior. Fit again with this version",
            stacklevel=2,
        )
    return NpeFit(
        estimator,
        settings,
        provenance,
        int(payload["n_simulations"]),
        int(payload["epochs"]),
    )
