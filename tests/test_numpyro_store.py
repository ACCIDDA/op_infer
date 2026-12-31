"""Collector contract controls with no native transitions or adaptation.

The separate fixed-budget qualification supplies real NumPyro parity evidence;
these fakes isolate storage failure ordering, ownership and batch lifetimes.
"""

from __future__ import annotations

import importlib
import os
import struct
import subprocess
import sys
import weakref
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, cast

import numpy as np
import pytest

from op_infer.adapters.numpyro import NutsSettings, SiteLayout, numpyro_backend_versions
from op_infer.adapters.numpyro_store import (
    fit_nuts_to_store,
    numpyro_collection_reference,
    numpyro_host_collection_reference,
    numpyro_model_arguments_reference,
)
from op_infer.adapters.posterior_store import (
    CollectionPolicy,
    DrawRange,
    LocalArtifact,
    PosteriorStore,
    PosteriorStorePlan,
    VariableLayout,
    iter_posterior_shards,
)
from op_infer.posterior import ArtifactReference, Coordinate
from op_infer.rng import RandomKey
from tests.test_numpyro_settings import fit_provenance

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from numpy.typing import NDArray

jax = pytest.importorskip("jax")
pytest.importorskip("numpyro")
pytest.importorskip("arviz_base")
pytest.importorskip("netCDF4")
collector = importlib.import_module("op_infer.adapters.numpyro_store")
_masked_array_factory: Any = np.ma.array


@pytest.fixture
def qualified() -> Iterator[None]:
    """Require the exact opt-in mode rather than claiming a different runtime."""
    try:
        numpyro_collection_reference()
    except NotImplementedError as error:
        pytest.skip(str(error))
    context = getattr(jax, "enable_x64", None)
    if context is None:
        context = importlib.import_module("jax.experimental").enable_x64
    with context():
        yield


def _settings(chains: int = 2) -> NutsSettings:
    return NutsSettings(
        key=RandomKey(seed=14, stream="collector-contract-fake"),
        sites=(SiteLayout(name="theta"),),
        enable_x64=True,
        num_chains=chains,
        num_warmup=32,
        num_samples=13,
    )


def _plan(settings: NutsSettings, args: tuple[object, ...] = ()) -> PosteriorStorePlan:
    variables = (
        VariableLayout(group="posterior", name="theta", dtype="<f8"),
        *(
            VariableLayout(group="sample_stats", name=name, dtype=dtype)
            for name, dtype in (
                ("accept_prob", "<f8"),
                ("diverging", "|b1"),
                ("num_steps", "<i8"),
                ("potential_energy", "<f8"),
                ("energy", "<f8"),
            )
        ),
    )
    return PosteriorStorePlan(
        fit_id="fake-collector-control",
        provenance=fit_provenance(settings, versions=numpyro_backend_versions()),
        model_arguments=numpyro_model_arguments_reference(args),
        members=Coordinate(name="chain", labels=tuple(range(settings.num_chains))),
        draws=DrawRange(start=0, stop=settings.num_samples),
        variables=variables,
        collection=CollectionPolicy(
            chunk_size=4, implementation=numpyro_collection_reference()
        ),
    )


class _State(NamedTuple):
    i: int
    rng_key: object


class _FakeMCMC:
    """Only produce manufactured arrays; never invoke a native sampler."""

    instances: ClassVar[list[_FakeMCMC]] = []

    def __init__(self, kernel: Any, **options: Any) -> None:  # noqa: ANN401 -- native constructor boundary
        self.sampler = kernel
        self.progress_bar = options["progress_bar"]
        self.num_samples = options["num_samples"]
        self.num_chains = options["num_chains"]
        self.num_warmup = options["num_warmup"]
        self.initial_samples = self.num_samples
        self._states_grouped: dict[str, Any] | None = None
        self._states_flat: dict[str, Any] | None = None
        self._cache: dict[str, object] = {}
        self._init_state_cache: dict[str, object] = {}
        self._last_state: _State | None = None
        self._warmup_state: _State | None = None
        self.calls: list[int] = []
        self.weak_arrays: list[weakref.ReferenceType[NDArray[Any]]] = []
        self.instances.append(self)

    @property
    def last_state(self) -> _State:
        assert self._last_state is not None
        return self._last_state

    @property
    def post_warmup_state(self) -> _State:
        assert self._warmup_state is not None
        return self._warmup_state

    @post_warmup_state.setter
    def post_warmup_state(self, value: _State) -> None:
        self._warmup_state = value

    def _collect(self, start: int) -> None:
        shape = (
            (self.num_chains, self.num_samples)
            if self.num_chains > 1
            else (self.num_samples,)
        )
        draws = np.broadcast_to(
            np.arange(start, start + self.num_samples, dtype=np.float64), shape
        ).copy()
        stats = {
            name: np.zeros(shape, dtype=dtype)
            for name, dtype in (
                ("accept_prob", np.float64),
                ("diverging", np.bool_),
                ("num_steps", np.int64),
                ("potential_energy", np.float64),
                ("energy", np.float64),
            )
        }
        # Manufactured adverse values must survive exact snapshot readback.
        draws[..., 0] = np.nan
        stats["energy"][..., 0] = np.inf
        stats["diverging"][..., 0] = True
        self.weak_arrays.extend(
            weakref.ref(value) for value in (draws, *stats.values())
        )
        state = {"z": {"theta": draws}, **stats}
        if self.num_chains == 1:
            self._states_flat = state
        else:
            self._states_grouped = state

    def warmup(self, key: object, *_args: object, **_kwargs: object) -> None:
        self._last_state = self._warmup_state = _State(self.num_warmup, key)
        self._collect(0)

    def run(self, key: object, *_args: object, **_kwargs: object) -> None:
        assert self._states_flat is self._states_grouped is None
        assert all(item() is None for item in self.weak_arrays)
        self.calls.append(self.num_samples)
        self._collect(self.post_warmup_state.i - self.num_warmup)
        self._last_state = _State(self.post_warmup_state.i + self.num_samples, key)

    def _values(self, *, group_by_chain: bool) -> dict[str, Any]:
        assert group_by_chain is (self.num_chains > 1)
        values = self._states_grouped if group_by_chain else self._states_flat
        assert values is not None
        return values

    def get_samples(self, *, group_by_chain: bool) -> dict[str, Any]:
        return cast("dict[str, Any]", self._values(group_by_chain=group_by_chain)["z"])

    def get_extra_fields(self, *, group_by_chain: bool) -> dict[str, Any]:
        return {
            key: value
            for key, value in self._values(group_by_chain=group_by_chain).items()
            if key != "z"
        }


@pytest.mark.usefixtures("qualified")
@pytest.mark.parametrize("chains", [1, 2])
def test_bounded_publication_release_partial_and_adverse_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, chains: int
) -> None:
    """Unused warmup/prior batches die before runs; partial/adverse data stay exact."""
    monkeypatch.setattr(importlib.import_module("numpyro.infer"), "MCMC", _FakeMCMC)
    settings = _settings(chains)
    plan = _plan(settings)
    result = fit_nuts_to_store(
        lambda: None, settings=settings, plan=plan, root=tmp_path
    )
    native = _FakeMCMC.instances[-1]
    assert native.initial_samples == 4
    assert native.calls == [4, 4, 4, 1]
    assert native.last_state.i == 45
    assert native._states_flat is native._states_grouped is None  # noqa: SLF001 -- lifetime assertion
    assert all(item() is None for item in native.weak_arrays)
    assert result.shards == 4
    assert result.draws_per_chain == 13
    assert result.divergences_per_chain == (4,) * chains
    assert result.nonfinite_values == result.nonfinite_statistics == 4 * chains
    assert result.diagnostics == "not_assessed"
    assert result.adequacy_status == "not_assessed"
    assert not hasattr(result, "native")
    assert not hasattr(result, "posterior")
    lengths = []
    for shard in iter_posterior_shards(result.store, expected=plan, root=tmp_path):
        values = shard.draws[0].values
        lengths.append(values.shape[1])
        assert np.isnan(np.asarray(values)[:, 0]).all()
    assert lengths == [4, 4, 4, 1]


def test_argument_identity_and_detached_readonly_ownership() -> None:
    """Content/type/order/shape/dtype are bound; caller aliases cannot change copies."""
    source = np.arange(6, dtype=np.float64).reshape(2, 3)
    before = numpyro_model_arguments_reference((source,), {"a": 1, "b": 2})
    args, _kwargs, expected = collector._arguments((source,), {"a": 1, "b": 2})  # noqa: SLF001 -- ownership boundary
    assert before == expected
    owned = np.asarray(args[0])
    assert not np.shares_memory(source, owned)
    assert not owned.flags.writeable
    source[:] = -1
    np.testing.assert_array_equal(owned, np.arange(6).reshape(2, 3))
    assert before != numpyro_model_arguments_reference((source,), {"a": 1, "b": 2})
    assert before != numpyro_model_arguments_reference((owned,), {"b": 2, "a": 1})
    assert before != numpyro_model_arguments_reference(
        (owned.astype(np.float32),), {"a": 1, "b": 2}
    )
    assert before != numpyro_model_arguments_reference(
        (owned.reshape(6),), {"a": 1, "b": 2}
    )
    assert numpyro_model_arguments_reference(
        (0.0,)
    ) != numpyro_model_arguments_reference((-0.0,))


@pytest.mark.parametrize(
    "value",
    [
        object(),
        np.asarray([1j]),
        np.asarray(["text"]),
        {1: "a"},
        np.float64(1),
        _masked_array_factory([1.0], mask=[True]),
    ],
)
def test_unsupported_arguments_refused(value: object) -> None:
    """No object serialization, complex downcast or dictionary key coercion."""
    with pytest.raises(TypeError):
        numpyro_model_arguments_reference((value,))


def test_cycles_and_counter_overflow_refused() -> None:
    """Malformed container topology is refused before owned-array construction."""
    source: list[object] = []
    source.append(source)
    with pytest.raises(ValueError, match="acyclic"):
        numpyro_model_arguments_reference((source,))
    with pytest.raises(ValueError, match="int64"):
        numpyro_model_arguments_reference((2**64,))


def test_release_fails_closed_without_mutating_native_state() -> None:
    """The narrow private reference release never guesses an unknown native layout."""
    native = SimpleNamespace(_states_flat={"z": object()}, _states_grouped=None)
    before = dict(native.__dict__)
    with pytest.raises(RuntimeError, match="backing-field"):
        collector._release(native)  # noqa: SLF001 -- exact release negative control
    assert native.__dict__ == before


@pytest.mark.usefixtures("qualified")
@pytest.mark.parametrize(
    "mismatch", ["dtype", "identity", "counter", "arguments", "collection"]
)
def test_binding_refuses_before_native_constructor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mismatch: str
) -> None:
    """Known metadata failures cannot spend model or adaptation work."""

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Preflight reached native constructor")

    settings = _settings()
    if mismatch == "counter":
        settings = settings.model_copy(update={"num_samples": 2**31 - 1})
    plan = _plan(settings)
    if mismatch == "dtype":
        variables = tuple(
            item.model_copy(update={"dtype": "<f8"})
            if item.name == "diverging"
            else item
            for item in plan.variables
        )
        plan = plan.model_copy(update={"variables": variables})
    if mismatch == "identity":
        plan = plan.model_copy(
            update={
                "model_arguments": ArtifactReference.from_bytes(
                    b"different", kind="numpyro-model-arguments-v1"
                )
            }
        )
    if mismatch == "collection":
        plan = plan.model_copy(
            update={
                "collection": plan.collection.model_copy(
                    update={
                        "implementation": ArtifactReference.from_bytes(
                            b"prior collector source",
                            kind="numpyro-bounded-collection-v1",
                        )
                    }
                )
            }
        )
    monkeypatch.setattr(importlib.import_module("numpyro.infer"), "MCMC", forbidden)
    with pytest.raises(ValueError, match=r"dtype|identity mismatch|int32"):
        fit_nuts_to_store(
            forbidden,
            settings=settings,
            plan=plan,
            root=tmp_path,
            model_args=((1,) if mismatch == "arguments" else ()),
        )


@pytest.mark.usefixtures("qualified")
def test_constructor_layout_checked_before_model_or_warmup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Native private-layout changes refuse before any model evaluation."""

    class Changed(_FakeMCMC):
        def __init__(self, kernel: Any, **options: Any) -> None:  # noqa: ANN401
            super().__init__(kernel, **options)
            del self._states_flat

        def warmup(self, *_args: object, **_kwargs: object) -> None:
            pytest.fail("Changed layout reached warmup")

    monkeypatch.setattr(importlib.import_module("numpyro.infer"), "MCMC", Changed)
    settings = _settings()
    with pytest.raises(RuntimeError, match="constructor backing-field"):
        fit_nuts_to_store(
            lambda: pytest.fail("Model reached"),
            settings=settings,
            plan=_plan(settings),
            root=tmp_path,
        )


@pytest.mark.usefixtures("qualified")
@pytest.mark.parametrize("refusal", ["owner", "availability"])
def test_store_refusals_precede_native_constructor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, refusal: str
) -> None:
    """Store ownership and required payloads are resolved before model work."""

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Store refusal reached native constructor")

    monkeypatch.setattr(importlib.import_module("numpyro.infer"), "MCMC", forbidden)
    settings = _settings()
    plan = _plan(settings)
    if refusal == "availability":
        plan = plan.model_copy(
            update={
                "required_artifacts": (
                    LocalArtifact(
                        reference=ArtifactReference.from_bytes(
                            b"missing", kind="fixed-input"
                        ),
                        relative_path="missing.npz",
                        bytes=7,
                    ),
                )
            }
        )
        with pytest.raises((ValueError, FileNotFoundError)):
            fit_nuts_to_store(forbidden, settings=settings, plan=plan, root=tmp_path)
    else:
        with PosteriorStore(tmp_path, plan), pytest.raises(BlockingIOError):
            fit_nuts_to_store(forbidden, settings=settings, plan=plan, root=tmp_path)


@pytest.mark.usefixtures("qualified")
@pytest.mark.parametrize("phase", ["copy", "sync", "effects", "publication"])
def test_phase_failure_retains_prefix_and_prevents_next_chunk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, phase: str
) -> None:
    """Any second-batch phase failure stops with the first verified prefix."""
    monkeypatch.setattr(importlib.import_module("numpyro.infer"), "MCMC", _FakeMCMC)
    target: Any  # Exact injected module/class boundary.
    if phase == "copy":
        target, name, fail_on = collector, "_copy_batch", 2
    elif phase == "publication":
        target, name, fail_on = PosteriorStore, "append", 2
    else:
        target, name, fail_on = (
            jax,
            ("block_until_ready" if phase == "sync" else "effects_barrier"),
            3,
        )  # Warmup plus first successful retained batch.
    original = getattr(target, name)
    calls = 0

    def injected(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- injected native phase
        nonlocal calls
        calls += 1
        if calls == fail_on:
            msg = "injected phase failure"
            raise OSError(msg)
        return original(*args, **kwargs)

    monkeypatch.setattr(target, name, injected)
    settings = _settings()
    plan = _plan(settings)
    with pytest.raises(OSError, match="injected phase"):
        fit_nuts_to_store(lambda: None, settings=settings, plan=plan, root=tmp_path)
    native = _FakeMCMC.instances[-1]
    assert native.calls == [4, 4]
    with PosteriorStore(tmp_path, plan) as store:
        assert store.generation == 1
        assert store.committed_draws == 4

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Recovered prefix reached native constructor")

    monkeypatch.setattr(importlib.import_module("numpyro.infer"), "MCMC", forbidden)
    with pytest.raises(ValueError, match="durable native restart"):
        fit_nuts_to_store(forbidden, settings=settings, plan=plan, root=tmp_path)


@pytest.mark.usefixtures("qualified")
@pytest.mark.parametrize("delegates", [False, True])
def test_qualification_observer_and_typed_rng_evidence_without_transitions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, delegates: bool
) -> None:
    """Exercise recorder/state serialization with manufactured arrays only."""
    driver = importlib.import_module("examples.qualify_numpyro_store")

    class Delegating(_FakeMCMC):
        warming = False

        def warmup(self, key: object, *args: object, **kwargs: object) -> None:
            self._last_state = self._warmup_state = _State(self.num_warmup, key)
            self.warming = True
            self.run(key, *args, **kwargs)
            self.warming = False

        def run(self, key: object, *args: object, **kwargs: object) -> None:
            if self.warming:
                self._states_flat = {"z": {"theta": np.empty(0)}}
                return
            super().run(key, *args, **kwargs)

    monkeypatch.setattr(
        importlib.import_module("numpyro.infer"),
        "MCMC",
        Delegating if delegates else _FakeMCMC,
    )
    settings, args, kwargs, provenance = driver._case("scalar", 1)  # noqa: SLF001
    plan = driver._plan(settings, args, kwargs, provenance, 4)  # noqa: SLF001
    result, common, final, observations = driver._bounded(  # noqa: SLF001
        tmp_path, settings, args, kwargs, plan
    )
    assert result.shards == 4
    assert common.i == 32
    assert final[0]["leaf_000"] == 45
    assert final[1]["leaves"][1]["rng_implementation"] == "threefry2x32"
    assert [item["chunk"] for item in observations] == [4, 4, 4, 1]
    assert (tmp_path / "result.json").is_file()
    with np.load(tmp_path / "post-warmup-state.npz", allow_pickle=False) as state:
        assert state["leaf_001"].dtype == np.uint32


def test_qualification_metadata_failure_retains_receipt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Missing optional metadata fails with a durable no-fit failure record."""
    driver = importlib.import_module("examples.qualify_numpyro_store")
    output = tmp_path / "failed-command"
    monkeypatch.setattr("sys.argv", ["qualify_numpyro_store.py", str(output)])

    def missing(_name: str) -> str:
        msg = "injected missing package metadata"
        raise ImportError(msg)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    with pytest.raises(ImportError, match="injected missing"):
        driver.main()
    assert (output / "failed.json").is_file()


@pytest.mark.usefixtures("qualified")
def test_qualification_cache_growth_is_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Recording a growing native cache cannot produce qualification success."""
    driver = importlib.import_module("examples.qualify_numpyro_store")

    class Growing(_FakeMCMC):
        def run(self, key: object, *args: object, **kwargs: object) -> None:
            super().run(key, *args, **kwargs)
            self._cache[str(len(self.calls))] = object()

    monkeypatch.setattr(importlib.import_module("numpyro.infer"), "MCMC", Growing)
    settings, args, kwargs, provenance = driver._case("scalar", 1)  # noqa: SLF001
    plan = driver._plan(settings, args, kwargs, provenance, 4)  # noqa: SLF001
    with pytest.raises(RuntimeError, match="cache identities changed or grew"):
        driver._bounded(tmp_path, settings, args, kwargs, plan)  # noqa: SLF001


def test_state_equality_includes_structure() -> None:
    """Identical numeric leaves do not establish identical native tree structure."""
    driver = importlib.import_module("examples.qualify_numpyro_store")
    left = driver._state((np.asarray(1),))  # noqa: SLF001
    right = driver._state([np.asarray(1)])  # noqa: SLF001
    assert not driver._equal_state(left, right)  # noqa: SLF001


def test_fixed_benchmark_registry_and_full_batch_control_scope() -> None:
    """Registry identities cannot quietly omit workers or replace fixed seeds."""
    benchmark = importlib.import_module("examples.benchmark_numpyro_store")
    cases = benchmark._cases()  # noqa: SLF001
    assert len(cases) == 14
    assert [item["worker_id"] for item in cases] == list(range(14))
    assert {(item["total"], item["chunk"], item["seed"]) for item in cases[:12]} == {
        (total, chunk, seed)
        for total in (512, 4096)
        for chunk in (32, 128)
        for seed in (14, 71, 113)
    }
    assert [(item["total"], item["chunk"], item["seed"]) for item in cases[12:]] == [
        (512, 512, 14),
        (4096, 4096, 14),
    ]


@pytest.mark.usefixtures("qualified")
@pytest.mark.parametrize("oversized", [False, True])
def test_benchmark_observes_actual_numeric_buffers_without_transitions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, oversized: bool
) -> None:
    """A successful-looking receipt cannot hide an oversized visible buffer."""
    benchmark = importlib.import_module("examples.benchmark_numpyro_store")
    controls = importlib.import_module("examples.qualify_numpyro_store")
    monkeypatch.setattr(benchmark, "_status", lambda: {"Threads": 4, "VmRSS": 123})

    def bounded(
        _output: object,
        settings: NutsSettings,
        _args: object,
        _kwargs: object,
        plan: PosteriorStorePlan,
        *,
        dispatch: str = "compiled",
    ) -> tuple[SimpleNamespace, None, None, list[dict[str, int]]]:
        assert dispatch == "compiled"
        count = plan.collection.chunk_size
        actual = count + int(oversized)
        shape = (2, actual)
        values = {
            name: np.zeros(shape, dtype=dtype)
            for name, dtype in (
                ("accept_prob", "<f8"),
                ("diverging", "|b1"),
                ("num_steps", "<i8"),
                ("potential_energy", "<f8"),
                ("energy", "<f8"),
            )
        }
        native = SimpleNamespace(
            sampler=object(),
            _cache={},
            _init_state_cache={},
            _states_flat=None,
            _states_grouped={"z": {"theta": np.zeros((2, actual, 2))}, **values},
        )
        shards = settings.num_samples // count
        for _ in range(1 + shards):
            controls._cache_identity(native)  # noqa: SLF001 -- exercise observer hook
        return (
            SimpleNamespace(draws_per_chain=settings.num_samples, shards=shards),
            None,
            None,
            [{"chunk": count}] * shards,
        )

    monkeypatch.setattr(controls, "_bounded", bounded)
    result = benchmark.run(tmp_path, 0)
    assert result["passed"] is not oversized
    assert result["native_routes"] == 1


def test_benchmark_cli_help_uses_documented_module_invocation() -> None:
    """Installed package invocation resolves its examples without PYTHONPATH help."""
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-m", "examples.benchmark_numpyro_store", "--help"],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "{0,1,2,3,4,5,6,7,8,9,10,11,12,13}" in result.stdout


def test_benchmark_requires_an_identifiable_control_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A missing module-file identity refuses before the benchmark's model route."""
    benchmark = importlib.import_module("examples.benchmark_numpyro_store")
    controls = importlib.import_module("examples.qualify_numpyro_store")
    output = tmp_path / "unavailable-source"
    monkeypatch.setattr("sys.argv", ["benchmark", str(output), "0"])
    monkeypatch.setattr(controls, "__file__", None)
    with pytest.raises(RuntimeError, match="source file is unavailable"):
        benchmark.main()
    assert (output / "failed.json").is_file()


def test_python_float_input_identity_preserves_every_binary64_bit() -> None:
    """Quiet-NaN payload/sign bits remain observable and independently bound."""
    patterns = (
        "0000000000000000",
        "8000000000000000",
        "3ff0000000000000",
        "bff0000000000000",
        "0000000000000001",
        "8000000000000001",
        "0010000000000000",
        "7fefffffffffffff",
        "ffefffffffffffff",
        "7ff0000000000000",
        "fff0000000000000",
        "7ff8000000000001",
        "7ff8000000000002",
        "fff8000000000001",
    )
    references = []
    for pattern in patterns:
        value = struct.unpack(">d", bytes.fromhex(pattern))[0]
        args, kwargs, reference = collector._arguments((value,), {"value": value})  # noqa: SLF001 -- immutable argument ownership
        assert args[0] is value
        assert kwargs["value"] is value
        assert struct.pack(">d", cast("float", args[0])).hex() == pattern
        assert reference == numpyro_model_arguments_reference(
            (value,), {"value": value}
        )
        nested_args, nested_kwargs, _ = collector._arguments(  # noqa: SLF001 -- recursive immutable ownership
            ([value],), {"nested": (value,)}
        )
        assert cast("list[object]", nested_args[0])[0] is value
        assert cast("tuple[object, ...]", nested_kwargs["nested"])[0] is value
        references.append(reference.model_dump_json())
    assert len(set(references)) == len(patterns)
    assert numpyro_model_arguments_reference(
        (1.0,)
    ) != numpyro_model_arguments_reference((1,))
    assert numpyro_model_arguments_reference(
        (1.0,)
    ) != numpyro_model_arguments_reference((True,))


@pytest.mark.usefixtures("qualified")
@pytest.mark.parametrize("chains", [1, 2])
def test_host_dispatch_keeps_batch_lifetimes_and_separate_identity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, chains: int
) -> None:
    """Opt-in dispatch retains the same complete batches and full continuation."""
    monkeypatch.setattr(importlib.import_module("numpyro.infer"), "MCMC", _FakeMCMC)
    settings = _settings(chains)
    compiled = _plan(settings)
    host_reference = numpyro_host_collection_reference()
    assert host_reference != numpyro_collection_reference()
    plan = compiled.model_copy(
        update={
            "collection": compiled.collection.model_copy(
                update={"implementation": host_reference}
            ),
        }
    )
    result = fit_nuts_to_store(
        lambda: None,
        settings=settings,
        plan=plan,
        root=tmp_path,
        dispatch="native_host",
    )
    native = _FakeMCMC.instances[-1]
    assert native.progress_bar is True
    assert native.calls == [4, 4, 4, 1]
    assert native.last_state.i == 45
    assert all(item() is None for item in native.weak_arrays)
    assert result.shards == 4
    assert result.nonfinite_values == 4 * chains


@pytest.mark.usefixtures("qualified")
@pytest.mark.parametrize("variable", ["CI", "PYTEST_XDIST_WORKER"])
@pytest.mark.parametrize("value", ["", "0", "true"])
def test_native_environment_override_refused_before_model_or_value_trace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, variable: str, value: str
) -> None:
    """Use actual native constructors, with zero transitions or model evaluation."""
    fitting = importlib.import_module("op_infer.adapters.numpyro")
    settings = _settings().model_copy(
        update={
            "initialization": fitting.ValueInitialization(
                values=(fitting.InitialValue(name="theta", value=0.0),)
            ),
        }
    )
    compiled = _plan(settings)
    plan = compiled.model_copy(
        update={
            "collection": compiled.collection.model_copy(
                update={
                    "implementation": numpyro_host_collection_reference(),
                }
            ),
        }
    )
    monkeypatch.setenv(variable, value)

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail(
            "Host dispatch refusal evaluated the model or ValueInitialization trace"
        )

    monkeypatch.setattr(fitting, "_check_latent_values", forbidden)
    with pytest.raises(RuntimeError, match="host dispatch was disabled"):
        fit_nuts_to_store(
            forbidden,
            settings=settings,
            plan=plan,
            root=tmp_path,
            dispatch="native_host",
        )
    assert os.environ[variable] == value


@pytest.mark.usefixtures("qualified")
@pytest.mark.parametrize("dispatch", ["unknown", "native_host"])
def test_dispatch_and_plan_mismatch_refused_before_native_constructor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    dispatch: Any,  # noqa: ANN401 -- invalid mode boundary
) -> None:
    """Unknown dispatch or a compiled plan cannot select an implicit fallback."""

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Dispatch preflight reached native construction")

    monkeypatch.setattr(importlib.import_module("numpyro.infer"), "MCMC", forbidden)
    settings = _settings()
    with pytest.raises(ValueError, match=r"dispatch|identity mismatch"):
        fit_nuts_to_store(
            forbidden,
            settings=settings,
            plan=_plan(settings),
            root=tmp_path,
            dispatch=dispatch,
        )


def test_qualification_rejects_equal_numeric_values_with_different_bits() -> None:
    """Parity cannot erase signed zero, NaN payload, dtype or native shape."""
    controls = importlib.import_module("examples.qualify_numpyro_store")
    positive = np.asarray([0.0], dtype=np.float64)
    assert not controls._equal({"x": positive}, {"x": -positive})  # noqa: SLF001 -- qualification acceptance boundary
    first = np.asarray([0x7FF8000000000001], dtype=np.uint64).view(np.float64)
    second = np.asarray([0x7FF8000000000002], dtype=np.uint64).view(np.float64)
    assert not controls._equal({"x": first}, {"x": second})  # noqa: SLF001 -- payload preservation
    assert controls._equal({"x": first}, {"x": first.copy()})  # noqa: SLF001 -- exact NaN bytes remain admissible
    assert not controls._equal({"x": positive}, {"x": positive.reshape(1, 1)})  # noqa: SLF001 -- native shape
    assert not controls._equal({"x": positive}, {"x": positive.astype(np.float32)})  # noqa: SLF001 -- native dtype


@pytest.mark.usefixtures("qualified")
@pytest.mark.parametrize("failure", ["setup", "ordinary", "bounded"])
def test_host_qualification_retains_all_routes_after_fatal_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str
) -> None:
    """Manufactured failures cannot silently shrink the sixteen-route denominator."""
    controls = importlib.import_module("examples.qualify_numpyro_store")

    def fail(*_args: object, **_kwargs: object) -> None:
        msg = "manufactured qualification failure, zero native transitions"
        raise RuntimeError(msg)

    if failure == "setup":
        monkeypatch.setattr(controls, "_case", fail)
    else:
        monkeypatch.setattr(
            controls.fitting,
            "fit_nuts",
            fail
            if failure == "ordinary"
            else lambda *_args, **_kwargs: SimpleNamespace(
                posterior=None, native=SimpleNamespace(last_state=None)
            ),
        )
        monkeypatch.setattr(controls, "_posterior_arrays", lambda _value: {})
        monkeypatch.setattr(controls, "_state", lambda _value: ({}, {}))
        monkeypatch.setattr(controls, "_save_state", lambda *_args: None)
        monkeypatch.setattr(controls, "_bounded", fail)
    result = controls._correctness(tmp_path, "native_host")  # noqa: SLF001 -- fatal qualification boundary
    assert not result["passed"]
    assert len(result["route_ledger"]) == 16
    assert len({r["route_id"] for r in result["route_ledger"]}) == 16
    expected_attempts = {"setup": 0, "ordinary": 1, "bounded": 2}[failure]
    assert result["attempted_execution_routes"] == expected_attempts
    statuses = [r["status"] for r in result["route_ledger"]]
    assert statuses.count("completed") == int(failure == "bounded")
    assert statuses.count("failed") == int(failure != "setup")
    assert statuses.count("not_run_after_fatal_error") == 16 - expected_attempts
    assert len(result["cases"]) == 6


@pytest.mark.usefixtures("qualified")
def test_host_qualification_preflight_retains_all_unattempted_routes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A fatal source preflight records all sixteen routes before model work."""
    import json  # noqa: PLC0415 -- evidence readback

    controls = importlib.import_module("examples.qualify_numpyro_store")
    output = tmp_path / "preflight-failure"
    monkeypatch.setattr(
        sys, "argv", ["qualify", str(output), "--dispatch", "native_host"]
    )

    def fail() -> None:
        msg = "manufactured source preflight failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(controls.collector, "numpyro_host_collection_reference", fail)
    with pytest.raises(RuntimeError, match="manufactured source"):
        controls.main()
    ledger = json.loads((output / "route-ledger.json").read_text())
    assert len(ledger) == 16
    assert all(row["status"] == "not_run_after_fatal_preflight" for row in ledger)
    assert (output / "failed.json").is_file()
