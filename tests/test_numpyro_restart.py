"""Manufactured codec/publication/continuation controls; zero native transitions."""

from __future__ import annotations

import copy
import importlib
import io
import json
import zipfile
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pytest
from pydantic import ValidationError

from op_infer.adapters import _numpyro_state as codec
from op_infer.adapters import numpyro_resumable as adapter
from op_infer.adapters import posterior_store as old_storage
from op_infer.adapters import resumable_store as storage
from tests.test_numpyro_store import _FakeMCMC, _plan, _settings

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from numpy.typing import NDArray

# Heterogeneous manufactured native trees deliberately exercise exact classes.
# ruff: noqa: ANN401, SLF001

jax = pytest.importorskip("jax")
pytest.importorskip("numpyro")
pytest.importorskip("arviz_base")
pytest.importorskip("netCDF4")


@pytest.fixture
def qualified_restart() -> Iterator[None]:
    """Only claim the exact new runtime; qualification rejects skipped controls."""
    try:
        adapter.numpyro_state_codec_reference()
    except NotImplementedError as error:
        pytest.skip(str(error))
    with jax.enable_x64():
        yield


def _state(chains: int = 2, stop: int = 0) -> Any:
    hmc, adapt = codec._classes()
    shape = () if chains == 1 else (chains,)
    xp = importlib.import_module("jax.numpy")
    key = jax.random.key(314)
    if chains != 1:
        key = jax.random.split(key, chains)
    scalar = xp.ones(shape, dtype=xp.float64)
    mass = {("theta",): scalar}
    adapted = adapt(
        scalar,
        mass,
        mass,
        mass,
        (scalar,) * 5,
        {("theta",): (scalar, scalar, scalar)},
        xp.zeros(shape, dtype=xp.int64),
        key,
    )
    return hmc(
        xp.full(shape, 32 + stop, dtype=xp.int64),
        {"theta": scalar * stop},
        {"theta": scalar},
        scalar,
        scalar,
        None,
        None,
        xp.zeros(shape, dtype=xp.int64),
        scalar,
        scalar,
        xp.zeros(shape, dtype=xp.bool_),
        adapted,
        key,
    )


def _resume_plan(chains: int = 2) -> storage.ResumableStorePlan:
    settings = _settings(chains)
    original = _plan(settings)
    posterior = original.model_copy(
        update={
            "collection": original.collection.model_copy(
                update={"implementation": adapter.numpyro_resumable_reference()}
            )
        }
    )
    return storage.ResumableStorePlan(
        posterior=posterior, codec=adapter.numpyro_state_codec_reference(), warmup=32
    )


@pytest.mark.usefixtures("qualified_restart")
@pytest.mark.parametrize("chains", [1, 2])
def test_exact_full_native_tree_roundtrip(tmp_path: Path, chains: int) -> None:
    """Every leaf, full key and allowlisted class survives numeric serialization."""
    limits = storage.CheckpointLimits()
    tree, arrays = codec._encode(_state(chains), limits)
    path = tmp_path / "state.npz"
    writer: Any = np.savez_compressed
    writer(path, **arrays)
    loaded = codec._load_arrays(path, tree, limits)
    restored = codec._restore(tree, loaded, limits)
    again, values = codec._encode(restored, limits)
    assert again == tree
    assert len(arrays) == 24
    for name in arrays:
        assert values[name].dtype == arrays[name].dtype
        assert values[name].shape == arrays[name].shape
        assert values[name].tobytes() == arrays[name].tobytes()
    assert type(restored) is codec._classes()[0]
    assert type(restored.adapt_state) is codec._classes()[1]
    assert restored.i.shape == (() if chains == 1 else (chains,))


@pytest.mark.usefixtures("qualified_restart")
@pytest.mark.parametrize("weak", [False, True])
@pytest.mark.parametrize("scalar", [False, True])
def test_weak_type_signed_zero_nan_payload_and_subnormal(
    *, weak: bool, scalar: bool
) -> None:
    """Weak reconstruction never roundtrips native values through Python scalars."""
    bits = np.asarray(
        [0, 2**63, 0x7FF8000000000037, 1, 0x8000000000000001], dtype=np.uint64
    )
    convert = importlib.import_module("jax._src.lax.lax")._convert_element_type
    source: NDArray[np.float64] = bits.view(np.float64)
    if scalar:
        source = source[2:3].reshape(())
    value = convert(source, source.dtype, weak_type=weak)
    state = _state(1)._replace(energy=value, z=OrderedDict(theta=value))
    tree, arrays = codec._encode(state, storage.CheckpointLimits())
    restored = codec._restore(tree, arrays, storage.CheckpointLimits())
    assert bool(restored.energy.weak_type) is weak
    assert restored.energy.shape == source.shape
    assert np.asarray(restored.energy).tobytes() == source.tobytes()
    assert type(restored.z) is OrderedDict


@pytest.mark.usefixtures("qualified_restart")
@pytest.mark.parametrize("implementation", ["threefry2x32", "rbg", "unsafe_rbg"])
def test_typed_rng_implementation_and_all_words(implementation: str) -> None:
    """Codec keys remain typed; only threefry is admitted by the fit entry point."""
    key = jax.random.key(914, impl=implementation)
    tree, arrays = codec._encode(
        _state(1)._replace(rng_key=key), storage.CheckpointLimits()
    )
    restored = codec._restore(tree, arrays, storage.CheckpointLimits())
    assert str(jax.random.key_impl(restored.rng_key)) == implementation
    assert (
        np.asarray(jax.random.key_data(restored.rng_key)).tobytes()
        == np.asarray(jax.random.key_data(key)).tobytes()
    )


@pytest.mark.usefixtures("qualified_restart")
@pytest.mark.parametrize(
    "change",
    ["dtype", "weak", "shape", "duplicate", "class", "depth", "numeric_budget"],
)
def test_malformed_tree_refused_before_reconstruction(
    change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unknown/corrupt tree metadata cannot trigger native reconstruction."""
    limits = storage.CheckpointLimits()
    tree, arrays = codec._encode(_state(), limits)
    leaf = tree["items"][0]
    if change == "dtype":
        leaf["dtype"] = "O"
    elif change == "weak":
        leaf["weak_type"] = 1
    elif change == "shape":
        leaf["shape"] = [2**62]
    elif change == "duplicate":
        tree["items"][1]["items"][0][1]["name"] = leaf["name"]
    elif change == "class":
        tree["kind"] = "metadata.import.ArbitraryClass"
    elif change == "depth":
        limits = limits.model_copy(update={"depth": 1})
    else:
        limits = limits.model_copy(update={"numeric_bytes": 1})
    monkeypatch.setattr(
        codec, "_classes", lambda: pytest.fail("reconstruction reached")
    )
    with pytest.raises((ValueError, TypeError)):
        codec._restore(tree, arrays, limits)


@pytest.mark.usefixtures("qualified_restart")
@pytest.mark.parametrize(
    "change",
    ["duplicate", "path", "extra", "shape", "object", "stored", "compressed_budget"],
)
def test_npz_preflight_before_numeric_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """ZIP member identities and bounded NPY headers precede np.load."""
    limits = storage.CheckpointLimits()
    tree, arrays = codec._encode(_state(), limits)
    path = tmp_path / "corrupt.npz"
    with zipfile.ZipFile(
        path,
        "w",
        compression=zipfile.ZIP_STORED if change == "stored" else zipfile.ZIP_DEFLATED,
    ) as archive:
        for index, (name, value) in enumerate(arrays.items()):
            stream = io.BytesIO()
            payload = value
            if index == 0 and change == "shape":
                payload = np.zeros(3, dtype=value.dtype)
            if index == 0 and change == "object":
                payload = np.asarray([object()], dtype=object)
            np.save(stream, payload)
            filename = (
                f"../{name}.npy" if index == 0 and change == "path" else f"{name}.npy"
            )
            archive.writestr(filename, stream.getvalue())
            if index == 0 and change == "duplicate":
                with pytest.warns(UserWarning, match="Duplicate name"):
                    archive.writestr(filename, stream.getvalue())
        if change == "extra":
            archive.writestr("unexpected.npy", b"payload")
    if change == "compressed_budget":
        limits = limits.model_copy(update={"compressed_bytes": 1})
    monkeypatch.setattr(
        np, "load", lambda *_a, **_k: pytest.fail("numeric loader reached")
    )
    with pytest.raises((ValueError, TypeError)):
        codec._load_arrays(path, tree, limits)


class _FakeRestart(_FakeMCMC):
    warmups: ClassVar[int] = 0

    def warmup(self, key: object, *_args: object, **_kwargs: object) -> None:
        assert key is not None
        type(self).warmups += 1
        self._last_state = self._warmup_state = _state(self.num_chains)
        self._collect(0)

    def run(self, key: object, *_args: object, **options: object) -> None:
        assert self._states_flat is self._states_grouped is None
        assert all(item() is None for item in self.weak_arrays)
        old: Any = self.post_warmup_state
        assert key is old.rng_key
        if not self.calls and "init_params" in options:
            assert options["init_params"] is old.z
        self.calls.append(self.num_samples)
        start = int(np.asarray(old.i).reshape(-1)[0]) - self.num_warmup
        self._collect(start)
        self._last_state = _state(self.num_chains, start + self.num_samples)


@pytest.mark.usefixtures("qualified_restart")
@pytest.mark.parametrize("chains", [1, 2])
def test_manufactured_full_collector_and_completed_fast_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chains: int
) -> None:
    """All batches release, counters persist and completed calls construct no MCMC."""
    monkeypatch.setattr(importlib.import_module("numpyro.infer"), "MCMC", _FakeRestart)
    settings, plan = _settings(chains), _resume_plan(chains)
    before = _FakeRestart.warmups
    result = adapter.fit_nuts_resumable(
        lambda: pytest.fail("model executed"),
        settings=settings,
        plan=plan,
        root=tmp_path,
    )
    native = _FakeRestart.instances[-1]
    assert native.calls == [4, 4, 4, 1]
    assert result.warmup_performed
    assert result.divergences_per_chain == (4,) * chains
    assert result.nonfinite_values == result.nonfinite_statistics == 4 * chains
    assert all(ref() is None for ref in native.weak_arrays)
    assert _FakeRestart.warmups == before + 1
    assert [
        s.draws[0].values.shape[1]
        for s in storage.iter_resumable_shards(
            result.store, expected=plan, root=tmp_path
        )
    ] == [4, 4, 4, 1]
    monkeypatch.setattr(
        importlib.import_module("numpyro.infer"),
        "MCMC",
        lambda *_a, **_k: pytest.fail("completed MCMC constructed"),
    )
    again = adapter.fit_nuts_resumable(
        lambda: pytest.fail("completed model executed"),
        settings=settings,
        plan=plan,
        root=tmp_path,
    )
    assert again.store == result.store
    assert again.resumed_from_draw == 13
    assert not again.warmup_performed


@pytest.mark.usefixtures("qualified_restart")
@pytest.mark.parametrize(
    "phase",
    [
        "baseline_state_verified",
        "baseline_committed",
        "posterior_flushed",
        "state_verified",
        "generation_committed",
        "completion_committed",
    ],
)
def test_manufactured_publication_failure_and_single_explicit_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    """Uncommitted state is orphan evidence; committed state resumes without warmup."""
    monkeypatch.setattr(importlib.import_module("numpyro.infer"), "MCMC", _FakeRestart)
    plan, settings = _resume_plan(), _settings()
    before = _FakeRestart.warmups

    def fail(_store: storage._ResumableStore, observed: str) -> None:
        if phase == observed:
            msg = f"manufactured {phase}"
            raise OSError(msg)

    monkeypatch.setattr(storage._ResumableStore, "_event", fail)
    with pytest.raises(OSError, match="manufactured"):
        adapter.fit_nuts_resumable(
            lambda: None, settings=settings, plan=plan, root=tmp_path
        )
    assert list((tmp_path / "attempts").glob("*-failed.json"))
    monkeypatch.setattr(storage._ResumableStore, "_event", lambda *_a: None)
    result = adapter.fit_nuts_resumable(
        lambda: None, settings=settings, plan=plan, root=tmp_path
    )
    assert result.draws_per_chain == 13
    assert _FakeRestart.warmups == before + (
        2 if phase == "baseline_state_verified" else 1
    )
    assert result.divergences_per_chain == (4, 4)
    assert result.nonfinite_values == result.nonfinite_statistics == 8
    if phase in {"generation_committed", "completion_committed"}:
        assert result.resumed_from_draw == (
            4 if phase == "generation_committed" else 13
        )


@pytest.mark.usefixtures("qualified_restart")
def test_mixed_schema_and_explicit_null_refused() -> None:
    """Adding continuation metadata never changes canonical schema1 bytes."""
    original = _plan(_settings())
    before = old_storage._bytes(original)
    assert (
        old_storage._bytes(old_storage.PosteriorStorePlan.model_validate_json(before))
        == before
    )
    malformed = json.loads(before)
    malformed["codec"] = None
    with pytest.raises(ValidationError):
        old_storage.PosteriorStorePlan.model_validate_json(json.dumps(malformed))
    new = _resume_plan()
    malformed = json.loads(old_storage._bytes(new))
    malformed["schema_version"] = 1
    with pytest.raises(ValidationError):
        storage.ResumableStorePlan.model_validate_json(json.dumps(malformed))
    missing = copy.deepcopy(malformed)
    missing["schema_version"] = 2
    del missing["codec"]
    with pytest.raises(ValidationError):
        storage.ResumableStorePlan.model_validate_json(json.dumps(missing))
