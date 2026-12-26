"""Native run identity and preflight failures, available without NumPyro/JAX."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from op_infer.adapters import numpyro as adapter
from op_infer.adapters.numpyro import (
    InitialValue,
    MedianInitialization,
    NutsSettings,
    SiteLayout,
    UniformInitialization,
    ValueInitialization,
    fit_nuts,
)
from op_infer.posterior import (
    ArtifactReference,
    BackendVersion,
    Coordinate,
    LikelihoodTargetReference,
    Provenance,
    Qualification,
)
from op_infer.rng import RandomKey
from tests.test_provenance import reference

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType


@contextmanager
def default_precision(jax: ModuleType) -> Iterator[None]:
    """Hold JAX at the default single precision that ``settings()`` records.

    Fixtures record ``enable_x64=False`` and the adapter refuses a process whose
    precision differs. Scoping the precision here keeps native-fit tests valid
    when ``JAX_ENABLE_X64=1`` is exported, without changing the adapter check.
    """
    enable_x64 = getattr(jax, "enable_x64", None)
    if enable_x64 is None:
        enable_x64 = importlib.import_module("jax.experimental").enable_x64
    with enable_x64(new_val=False):
        yield


def settings(**updates: object) -> NutsSettings:
    """Validate a bounded scalar fit configuration from explicit Python metadata."""
    return NutsSettings.model_validate(
        {
            "key": RandomKey(seed=2026, stream="fit"),
            "sites": (SiteLayout(name="theta"),),
            "num_warmup": 100,
            "num_samples": 512,
            "num_chains": 2,
            **updates,
        }
    )


def fit_provenance(
    config: NutsSettings,
    *,
    versions: tuple[BackendVersion, ...] = (
        BackendVersion(name="fixture", version="metadata-only"),
    ),
) -> Provenance:
    """Record the normal-location fixture without claiming automatic qualification."""
    target = reference("theta~Normal(0,1); y_i|theta~Normal(theta,1); Lebesgue")
    return Provenance(
        schema_version=1,
        prior=reference("theta~Normal(0,1)"),
        design=reference("observed [.5,1.5,1,2]; four independent observations"),
        simulator=reference("native normal-location fixture source-v1"),
        target=LikelihoodTargetReference(
            kind="analytic",
            intended=target,
            evaluated=target,
            qualification=Qualification(
                status="unqualified",
                scope=target,
                reason="Explicit caller model identity; no automatic certification",
                evidence=(),
            ),
        ),
        numerical=None,
        estimator_stage="reference_fit",
        estimator_settings=config.reference,
        backend_versions=versions,
        commit=reference("immutable normal-location fixture source"),
    )


def unused_model(*_args: object, **_kwargs: object) -> None:
    """Preflight failures must occur before the model can be evaluated."""
    pytest.fail("Preflight failure reached the expensive model")


def test_settings_round_trip_and_immutable_reference() -> None:
    """All resolved settings survive serialization with the same artifact identity."""
    config = settings()
    restored = NutsSettings.model_validate_json(config.model_dump_json())
    assert config == restored
    assert config.reference == restored.reference
    assert config.reference.kind == "numpyro-nuts-settings-v1"
    assert config.reference == ArtifactReference.from_bytes(
        config.manifest_json().encode(), kind="numpyro-nuts-settings-v1"
    )
    assert (
        NutsSettings.model_validate_json(
            json.dumps(json.loads(config.manifest_json())["settings"])
        )
        == config
    )
    assert config.reference != settings(num_samples=513).reference
    with pytest.raises(ValidationError):
        config.num_chains = 9
    invalid = config.model_copy(update={"num_chains": 0})
    with pytest.raises(ValidationError):
        _ = invalid.reference


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_samples", 3),
        ("num_samples", True),
        ("num_samples", 4.5),
        ("num_chains", 0),
        ("num_warmup", 0),
        ("target_accept_prob", 0.0),
        ("target_accept_prob", 1.0),
        ("target_accept_prob", float("nan")),
        ("target_accept_prob", float("inf")),
        ("max_tree_depth", 0),
        ("dense_mass", "yes"),
        ("enable_x64", 1),
        ("schema_version", 2),
        ("schema_version", True),
        ("schema_version", 1.0),
        ("unexpected", "ignored"),
    ],
)
def test_invalid_native_settings(field: str, value: object) -> None:
    """Bad controls fail before native execution or a settings reference exists."""
    with pytest.raises(ValidationError):
        settings(**{field: value})


@pytest.mark.parametrize(
    "updates",
    [
        {"sites": ()},
        {"sites": (SiteLayout(name="theta"), SiteLayout(name="theta"))},
        {"sites": (SiteLayout(name="chain"),)},
        {"sites": (SiteLayout(name="theta", dims=("unit",)),)},
        {"coordinates": (Coordinate(name="unit", labels=("a", "b")),)},
        {"coordinates": (Coordinate(name="draw", labels=(0,)),)},
    ],
)
def test_incomplete_layout_fails_early(updates: dict[str, object]) -> None:
    """Portable, complete layouts are required before asking a native sampler to run."""
    with pytest.raises(ValidationError):
        settings(**updates)


def test_portable_native_names_and_repeated_event_axes() -> None:
    """A native dotted name cannot silently be renamed into a posterior identifier."""
    with pytest.raises(ValidationError):
        SiteLayout(name="native.dotted")
    with pytest.raises(ValidationError):
        settings(
            sites=(SiteLayout(name="theta", dims=("unit", "unit")),),
            coordinates=(Coordinate(name="unit", labels=("a", "b")),),
        )


def test_settings_provenance_mismatch_prevents_model_access() -> None:
    """A changed random stream or sampling budget cannot inherit the old identity."""
    config = settings()
    changed = settings(key=RandomKey(seed=2027, stream="fit"))
    with pytest.raises(ValueError, match="Estimator settings provenance mismatch"):
        fit_nuts(unused_model, settings=changed, provenance=fit_provenance(config))


@pytest.mark.parametrize(
    "name", ["rng_key", "extra_fields", "init_params", "collect_warmup"]
)
@pytest.mark.parametrize("collect", [False, True])
def test_model_inputs_cannot_override_run_controls(name: str, *, collect: bool) -> None:
    """Dynamic model kwargs cannot silently change the declared native algorithm."""
    config = settings(collect_warmup=collect)
    with pytest.raises(ValueError, match="run controls"):
        fit_nuts(
            unused_model,
            settings=config,
            provenance=fit_provenance(config),
            model_kwargs={name: None},
        )


def test_augmented_target_requires_its_qualified_adapter() -> None:
    """Ordinary parameter-only NUTS cannot acquire a pseudo-marginal claim."""
    config = settings()
    original = fit_provenance(config)
    changed = original.model_copy(
        update={
            "target": original.target.model_copy(
                update={"kind": "augmented_pseudo_marginal"}
            )
        }
    )
    with pytest.raises(ValueError, match="pseudo-marginal"):
        fit_nuts(unused_model, settings=config, provenance=changed)


def test_backend_version_mismatch_prevents_model_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A different installed backend cannot inherit an expected fit identity."""
    config = settings()
    monkeypatch.setattr(
        adapter,
        "numpyro_backend_versions",
        lambda: (BackendVersion(name="jax", version="changed"),),
    )
    with pytest.raises(ValueError, match="Backend versions provenance mismatch"):
        fit_nuts(unused_model, settings=config, provenance=fit_provenance(config))


def test_missing_numpyro_is_actionable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Core-only environments can import metadata and get a useful optional error."""
    original = importlib.metadata.version

    def version(name: str) -> str:
        if name == "numpyro":
            raise importlib.metadata.PackageNotFoundError(name)
        return original(name)

    monkeypatch.setattr(importlib.metadata, "version", version)
    with pytest.raises(ImportError, match=r"op_infer\[numpyro\]"):
        adapter.numpyro_backend_versions()


def test_settings_reference_covers_event_coordinate_order() -> None:
    """Coordinate labels/order and output interpretation are part of estimator reuse."""
    original = settings(
        sites=(SiteLayout(name="theta", dims=("unit",)),),
        coordinates=(Coordinate(name="unit", labels=("b", "a")),),
    )
    changed = settings(
        sites=original.sites,
        coordinates=(Coordinate(name="unit", labels=("a", "b")),),
    )
    assert original.reference != changed.reference


def test_warmup_recording_is_optional_and_identified() -> None:
    """Default manifests remain unchanged; optional collection gets its own identity."""
    original = settings()
    collected = settings(collect_warmup=True)
    assert '"collect_warmup"' not in original.manifest_json()
    assert '"collect_warmup":true' in collected.manifest_json()
    assert original.reference != collected.reference


# Digest of ``settings()`` before chain execution/initialization became selectable.
_DEFAULT_DIGEST = (
    "sha256:f3cabccf5cbb01496009739e9d5e8e9f1beaa90706e1a0bb9cdc2e79c5ee6c39"
)

_THREE_SITES = (
    SiteLayout(name="theta"),
    SiteLayout(name="trajectory"),
    SiteLayout(name="extra"),
)

_VALUE_START = ValueInitialization(values=(InitialValue(name="theta", value=0.5),))


def test_execution_defaults_keep_the_existing_identity() -> None:
    """Explicit defaults resolve to the historical manifest and digest."""
    original = settings()
    explicit = settings(
        chain_method="sequential",
        initialization=UniformInitialization(radius=2),
        jit_model_args=False,
        thinning=1,
        retain_sites=None,
    )
    assert original.reference.digest == _DEFAULT_DIGEST
    assert explicit.reference == original.reference
    assert explicit.manifest_json() == original.manifest_json()
    recorded = json.loads(original.manifest_json())
    assert recorded["chain_method"] == "sequential"
    assert recorded["initialization"] == "init_to_uniform(radius=2.0)"
    assert "jit_model_args" not in recorded
    assert recorded["thinning"] == 1
    assert "excluded_sites" not in recorded
    assert not {
        "chain_method",
        "initialization",
        "jit_model_args",
        "thinning",
        "retain_sites",
    } & set(recorded["settings"])


@pytest.mark.parametrize(
    ("updates", "native"),
    [
        ({"chain_method": "vectorized"}, {"chain_method": "vectorized"}),
        ({"chain_method": "parallel"}, {"chain_method": "parallel"}),
        (
            {"initialization": UniformInitialization(radius=0.5)},
            {"initialization": "init_to_uniform(radius=0.5)"},
        ),
        (
            {"initialization": MedianInitialization()},
            {"initialization": "init_to_median(num_samples=15)"},
        ),
        (
            {"initialization": _VALUE_START},
            {"initialization": "init_to_value(values=settings.initialization.values)"},
        ),
        ({"jit_model_args": True}, {"jit_model_args": True}),
        ({"thinning": 2}, {"thinning": 2}),
        (
            {
                "sites": (SiteLayout(name="theta"), SiteLayout(name="trajectory")),
                "retain_sites": ("theta",),
            },
            {"excluded_sites": ["trajectory"]},
        ),
    ],
)
def test_execution_choices_change_manifest_and_digest(
    updates: dict[str, object], native: dict[str, object]
) -> None:
    """Each non-default execution choice is a distinct, round-tripped identity."""
    config = settings(**updates)
    recorded = json.loads(config.manifest_json())
    assert config.reference != settings().reference
    assert {name: recorded[name] for name in native} == native
    assert set(updates) <= set(recorded["settings"])
    restored = NutsSettings.model_validate_json(json.dumps(recorded["settings"]))
    assert restored == config
    assert restored.reference == config.reference


def test_execution_choices_have_pairwise_distinct_digests() -> None:
    """Combinations do not alias one another's settings identities."""
    choices = [
        settings(chain_method=method, initialization=start, jit_model_args=jit)
        for method in ("sequential", "vectorized")
        for start in (UniformInitialization(), MedianInitialization(), _VALUE_START)
        for jit in (False, True)
    ]
    assert len({config.reference for config in choices}) == len(choices)


@pytest.mark.parametrize(
    "updates",
    [
        {"chain_method": "pmap"},
        {"chain_method": "parallel", "jit_model_args": True},
        {"jit_model_args": 1},
        {"initialization": {"kind": "uniform", "radius": 0.0}},
        {"initialization": {"kind": "uniform", "radius": float("inf")}},
        {"initialization": {"kind": "median", "num_samples": 0}},
        {"initialization": {"kind": "feasible"}},
        {"initialization": {"kind": "value", "values": ()}},
        {
            "initialization": {
                "kind": "value",
                "values": ({"name": "missing", "value": 1.0},),
            }
        },
        {
            "initialization": {
                "kind": "value",
                "values": ({"name": "theta", "value": float("nan")},),
            }
        },
        {
            "initialization": {
                "kind": "value",
                "values": ({"name": "theta", "value": (1.0,)},),
            }
        },
        {
            "initialization": {
                "kind": "value",
                "values": (
                    {"name": "theta", "value": 1.0},
                    {"name": "theta", "value": 2.0},
                ),
            }
        },
        {"thinning": 0},
        {"thinning": 3},
        {"thinning": 256},
        {"collect_warmup": True, "thinning": 2},
        {"batch_size": 64},
        {"retain_sites": ()},
        {"retain_sites": ("theta",)},
        {"retain_sites": ("missing",)},
        {"sites": _THREE_SITES, "retain_sites": ("theta", "theta")},
        {"sites": _THREE_SITES, "retain_sites": ("trajectory", "theta")},
    ],
)
def test_invalid_execution_choices(updates: dict[str, object]) -> None:
    """Unknown methods, ineffective combinations and bad starts fail before fitting."""
    with pytest.raises(ValidationError):
        settings(**updates)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"thinning": 3}, "num_samples must be a multiple of thinning"),
        ({"num_samples": 4, "thinning": 2}, "must retain at least 4 draws"),
        ({"thinning": 256}, "must retain at least 4 draws"),
        ({"collect_warmup": True, "thinning": 2}, "collect_warmup requires thinning=1"),
    ],
)
def test_thinning_refusals_name_the_failed_condition(
    updates: dict[str, object], message: str
) -> None:
    """Each thinning refusal reports the condition that actually failed."""
    with pytest.raises(ValidationError, match=message):
        settings(**updates)


def test_vector_initial_values_follow_the_declared_layout() -> None:
    """A vector start is a flat row-major tuple sized by its event coordinates."""
    layout = {
        "sites": (SiteLayout(name="theta", dims=("unit",)),),
        "coordinates": (Coordinate(name="unit", labels=("a", "b")),),
    }
    start = ValueInitialization(values=(InitialValue(name="theta", value=(0.0, 1.0)),))
    assert settings(**layout, initialization=start).initialization == start
    for value in (0.0, (0.0, 1.0, 2.0)):
        with pytest.raises(ValidationError, match="declared layout"):
            settings(
                **layout,
                initialization=ValueInitialization(
                    values=(InitialValue(name="theta", value=value),)
                ),
            )
