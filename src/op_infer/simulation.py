"""Identified forward-to-observation composition without implicit array transfers."""

from __future__ import annotations

import inspect
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from array_api_compat import array_namespace

from op_infer.posterior import ArtifactReference
from op_infer.priors import JointPrior
from op_infer.rng import RandomKey, SimulationStreams

if TYPE_CHECKING:
    import numpy as np

    from op_infer.forward import ForwardDesign, ForwardModel
    from op_infer.observe import ObservationModel

__all__ = ["ObservationChannel", "SimulationResult", "StatisticalModel"]


_RESERVED = frozenset({"latent", "observed", "mask", "key", "sample_shape"})
_KINDS = frozenset({"integral", "real floating"})


def _cell_data_declaration(model: ObservationModel) -> dict[str, dict[str, str]]:
    """Return a law's required/optional per-cell scoring data, empty if undeclared."""
    declared: dict[str, dict[str, str]] = {}
    for group in ("required", "optional"):
        attribute = f"{group}_cell_data"
        # Static lookup: an AttributeError raised inside a declaration propagates.
        absent = inspect.getattr_static(model, attribute, None) is None
        fields = {} if absent else getattr(model, attribute)
        if not isinstance(fields, Mapping) or any(
            not isinstance(name, str)
            or not name.isidentifier()
            or name in _RESERVED
            or kind not in _KINDS
            for name, kind in fields.items()
        ):
            msg = (
                "Observation cell-data declarations map log_prob keyword names "
                "to 'integral' or 'real floating'"
            )
            raise TypeError(msg)
        declared[group] = dict(fields)
    if declared["required"].keys() & declared["optional"].keys():
        msg = "Observation cell data cannot be both required and optional"
        raise TypeError(msg)
    return declared


def _route_cell_data(
    name: str,
    declared: dict[str, dict[str, str]],
    supplied: Mapping[str, object],
    latent: Any,  # noqa: ANN401
    observed: Any,  # noqa: ANN401
) -> dict[str, object]:
    """Validate one channel's per-cell arrays against its law and selected cells."""
    kinds = {**declared["required"], **declared["optional"]}
    if not isinstance(supplied, Mapping):
        msg = f"Cell data for channel {name!r} must be a mapping of named arrays"
        raise TypeError(msg)
    missing = sorted(declared["required"].keys() - supplied.keys())
    unexpected = sorted(supplied.keys() - kinds.keys())
    if missing or unexpected:
        msg = (
            f"Channel {name!r} requires cell data {sorted(declared['required'])} "
            f"and accepts {sorted(declared['optional'])}; missing {missing}, "
            f"unexpected {unexpected}"
        )
        raise ValueError(msg)
    xp = array_namespace(latent, observed)
    shape = tuple(xp.broadcast_arrays(latent, observed)[0].shape)
    for key, value in supplied.items():
        array: Any = value
        kind = kinds[key]
        if (
            not hasattr(array, "dtype")
            or array_namespace(array).__name__ != xp.__name__
            or not xp.isdtype(array.dtype, kind)
        ):
            msg = f"Channel {name!r} cell data {key!r} must be a native {kind} array"
            raise TypeError(msg)
        if tuple(array.shape) != shape:
            msg = (
                f"Channel {name!r} cell data {key!r} has shape "
                f"{tuple(array.shape)}; its selected cells have shape {shape}"
            )
            raise ValueError(msg)
    return dict(supplied)


@dataclass(frozen=True, slots=True)
class ObservationChannel:
    """Bind one named measurement stream to a selected latent output.

    A law declaring ``required_cell_data`` or ``optional_cell_data`` receives
    those per-cell arrays through ``StatisticalModel.log_prob(cell_data=...)``.
    """

    name: str
    latent_output: str
    model: ObservationModel

    def __post_init__(self) -> None:
        """Refuse malformed per-cell data declarations before composition."""
        _cell_data_declaration(self.model)


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Keep parameters, latent values and random measurements distinguishable.

    Arrays are borrowed native values, not immutable snapshots. The pipeline
    reference identifies declarations/execution provenance, not the result bytes.
    Retain streams and serialize/harden arrays at an explicit artifact boundary.
    """

    parameters: Mapping[str, object]
    latent: Mapping[str, object]
    measurements: Mapping[str, object]
    streams: SimulationStreams
    pipeline: ArtifactReference


@dataclass(frozen=True, slots=True)
class StatisticalModel:
    """Reuse an identified forward, ordered prior and statistical observations.

    Calling ``simulate`` uses explicitly supplied native parameters. The separate
    ``sample_numpy`` convenience draws the declared prior on its parameter stream;
    it does not move NumPy draws into JAX/Torch implicitly. ``log_prob`` returns
    per-channel per-cell terms (one per vector for ``MultinomialObservation``);
    consumers choose their own unit/event reduction.
    """

    forward: ForwardModel
    prior: JointPrior
    channels: tuple[ObservationChannel, ...]

    def __post_init__(self) -> None:
        """Refuse prior/layout or latent-channel mismatches before simulation."""
        JointPrior.model_validate(self.prior)
        if self.prior.reference != self.forward.provenance.prior:
            msg = "Statistical model prior identity differs from forward provenance"
            raise ValueError(msg)
        if self.prior.parameter_names != self.forward.parameter_names:
            msg = "Statistical model parameter order differs from forward layout"
            raise ValueError(msg)
        names = [channel.name for channel in self.channels]
        if (
            not isinstance(self.channels, tuple)
            or not names
            or len(set(names)) != len(names)
        ):
            msg = "Declare nonempty unique observation channel names"
            raise ValueError(msg)
        for channel in self.channels:
            if (
                not isinstance(channel.name, str)
                or not channel.name.strip()
                or channel.latent_output not in self.forward.output_names
            ):
                msg = "Observation channels require names and declared latent outputs"
                raise ValueError(msg)
            ArtifactReference.model_validate(channel.model.reference)

    @property
    def reference(self) -> ArtifactReference:
        """Identify the complete ordered pipeline, including statistical outputs.

        This supplements existing provenance; it never silently relabels an old
        bank, replaces its likelihood target or certifies supplied identities.
        """
        channels = []
        for channel in self.channels:
            entry: dict[str, object] = {
                "name": channel.name,
                "latent_output": channel.latent_output,
                "model": channel.model.reference.model_dump(mode="json"),
            }
            declared = _cell_data_declaration(channel.model)
            # Omitted when empty, so channels without cell data keep their bytes.
            if declared["required"] or declared["optional"]:
                entry["cell_data"] = declared
            channels.append(entry)
        data = {
            "schema_version": 1,
            "forward_provenance": self.forward.provenance.identity,
            "prior": self.prior.reference.model_dump(mode="json"),
            "channels": channels,
        }
        payload = json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return ArtifactReference.from_bytes(
            payload.encode(), kind="statistical-pipeline-v1"
        )

    def simulate(
        self,
        parameters: Mapping[str, object],
        design: ForwardDesign,
        streams: SimulationStreams,
    ) -> SimulationResult:
        """Evaluate latent outputs and independently address each noise channel.

        Channels whose law declares any per-cell scoring data (for example
        censoring status and limits, or a routed scale) are refused: their
        reports are not generated here, and a routed scale could make scoring
        differ from the static sampling law.
        """
        SimulationStreams.model_validate(streams)
        reported = [
            channel.name
            for channel in self.channels
            if any(_cell_data_declaration(channel.model).values())
        ]
        if reported:
            msg = (
                f"Channels {reported} declare per-cell scoring data that simulate "
                "does not generate; sample each law and report its data explicitly"
            )
            raise ValueError(msg)
        latent = self.forward(parameters, design, streams.simulation)
        measurements = {}
        for channel in self.channels:
            key = RandomKey(
                seed=streams.seed,
                index=streams.index,
                stream=f"simulation/observation/{channel.name.encode('utf-8').hex()}",
            )
            measurements[channel.name] = channel.model.sample(
                latent[channel.latent_output], key
            )
        return SimulationResult(
            parameters, latent, measurements, streams, self.reference
        )

    def sample_numpy(
        self, design: ForwardDesign, streams: SimulationStreams
    ) -> SimulationResult:
        """Draw the prior then execute a NumPy-compatible forward; never retry."""
        parameters: dict[str, np.ndarray[Any, Any]] = self.prior.sample(
            streams.parameters
        )
        return self.simulate(parameters, design, streams)

    def log_prob(  # noqa: PLR0913
        self,
        parameters: Mapping[str, object],
        design: ForwardDesign,
        key: RandomKey,
        observed: Mapping[str, object],
        *,
        masks: Mapping[str, object] | None = None,
        cell_data: Mapping[str, Mapping[str, object]] | None = None,
    ) -> dict[str, object]:
        """Evaluate the same observation target used by simulation, without draws.

        ``cell_data`` maps each channel whose law declares per-cell data to its
        named arrays. Required names must all be present; every array needs the
        declared dtype kind, the latent namespace and exactly the shape of the
        channel's selected cells. Mismatches raise before scoring.
        """
        names = {channel.name for channel in self.channels}
        if set(observed) != names or (masks is not None and set(masks) != names):
            msg = "Observed and mask channel names must match the declared layout"
            raise ValueError(msg)
        declared = {
            channel.name: _cell_data_declaration(channel.model)
            for channel in self.channels
        }
        if cell_data is not None and not isinstance(cell_data, Mapping):
            msg = "Cell data must be a mapping from channel names to named arrays"
            raise TypeError(msg)
        supplied = {} if cell_data is None else dict(cell_data)
        accepting = {name for name, d in declared.items() if any(d.values())}
        requiring = {name for name, d in declared.items() if d["required"]}
        missing = sorted(requiring - supplied.keys())
        unexpected = sorted(supplied.keys() - accepting)
        if missing or unexpected:
            accepted = sorted(accepting) or "no channels (none declare cell data)"
            msg = (
                f"Cell data accepted for {accepted}; missing channels {missing}, "
                f"unexpected channels {unexpected}"
            )
            raise ValueError(msg)
        latent = self.forward(parameters, design, key)
        routed = {
            channel.name: _route_cell_data(
                channel.name,
                declared[channel.name],
                supplied[channel.name],
                latent[channel.latent_output],
                observed[channel.name],
            )
            for channel in self.channels
            if channel.name in supplied
        }
        terms = {}
        for channel in self.channels:
            terms[channel.name] = channel.model.log_prob(
                latent[channel.latent_output],
                observed[channel.name],
                mask=None if masks is None else masks[channel.name],
                **routed.get(channel.name, {}),
            )
        return terms
