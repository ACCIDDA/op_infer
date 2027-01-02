"""Real CPU NPE, masked-cohort semantics and guarded tensor snapshots."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import warnings
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from op_infer.adapters.sbi import (
    NpeEnsemble,
    NpeFit,
    NpeSettings,
    _conditioned_builder,
    _inactive_share,
    _native_builder,
    _torch_scope,
    _unconditioned,
    build_masked_set_embedding,
    fit_npe,
    load_npe,
    npe_settings_reference,
    save_npe,
    sbi_backend_versions,
)
from op_infer.rng import RandomKey
from tests.test_provenance import provenance, reference

if TYPE_CHECKING:
    from torch import Tensor

torch = pytest.importorskip("torch")
pytest.importorskip("sbi")


def _settings(index: int = 0, **kwargs: Any) -> NpeSettings:  # noqa: ANN401
    return NpeSettings(
        key=RandomKey(seed=73, stream="training", index=index),
        parameter_names=("theta", "latent"),
        n_max=3,
        feature_dim=1,
        hidden_features=8,
        latent_dim=4,
        embedding_dim=4,
        num_transforms=2,
        max_epochs=2,
        batch_size=32,
        **kwargs,
    )


def _provenance(settings: NpeSettings) -> Any:  # noqa: ANN401
    return provenance().model_copy(
        update={
            "estimator_settings": npe_settings_reference(settings),
            "backend_versions": sbi_backend_versions(device=settings.device),
        }
    )


def test_embedding_uses_each_cohorts_count_and_native_gradients() -> None:
    """Analytic mean+count values detect the sbi batched-count failure."""
    settings = NpeSettings(
        key=RandomKey(seed=1, stream="test"),
        parameter_names=("theta",),
        n_max=3,
        feature_dim=1,
        hidden_features=1,
        latent_dim=1,
        embedding_dim=1,
    )
    embedding = build_masked_set_embedding(settings).eval()
    with torch.no_grad():
        for module in embedding.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight.fill_(1.0)
                module.bias.zero_()
    features = torch.tensor(
        [[[1.0], [3.0], [float("nan")]], [[2.0], [2.0], [2.0]]], requires_grad=True
    )
    result = embedding(features)
    np.testing.assert_allclose(
        result.detach().numpy()[:, 0], [2.0 + 2.0 / 3.0, 3.0], rtol=1e-6
    )
    torch.testing.assert_close(result, embedding(features[:, [2, 0, 1]]))
    result.sum().backward()
    np.testing.assert_allclose(features.grad.numpy()[0, :, 0], [0.5, 0.5, 0.0])


def test_augmentation_is_training_only_and_partial_missing_is_an_error() -> None:
    """A constant cohort isolates the training-only change in normalized count."""
    settings = _settings(mask_probability=1.0)
    embedding = build_masked_set_embedding(settings)
    with torch.no_grad():
        for module in embedding.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight.fill_(1.0)
                module.bias.zero_()
    features = torch.ones((2, 3, 1))
    embedding.eval()
    before = embedding(features)
    embedding.train()
    augmented = embedding(features)
    assert bool((augmented < before).all())
    embedding.eval()
    torch.testing.assert_close(before, embedding(features))
    other = settings.model_copy(update={"feature_dim": 2})
    invalid = torch.ones((2, 3, 2))
    invalid[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="partial NaNs"):
        build_masked_set_embedding(other)(invalid)


@pytest.fixture(scope="module")
def native_fits() -> tuple[tuple[NpeFit, ...], Tensor]:
    """Fit two small native flows; epoch limits are not calibration evidence."""
    generator = torch.Generator().manual_seed(9)
    theta = torch.randn((96, 2), generator=generator)
    observations = (
        theta[:, 0, None, None]
        + 0.3 * theta[:, 1, None, None]
        + torch.randn((96, 3, 1), generator=generator)
    )
    observations[::2, 1, :] = float("nan")
    prior = torch.distributions.Independent(
        torch.distributions.Normal(torch.zeros(2), torch.ones(2)), 1
    )
    fits = []
    for index in (0, 1):
        settings = _settings(index)
        rng_before = torch.random.get_rng_state().clone()
        fit = fit_npe(
            theta,
            observations,
            prior=prior,
            settings=settings,
            provenance=_provenance(settings),
        )
        torch.testing.assert_close(torch.random.get_rng_state(), rng_before)
        assert fit.n_simulations == 96
        fits.append(fit)
    return tuple(fits), observations[0]


def test_equal_weight_seed_posterior_retains_latent_variables(
    native_fits: tuple[tuple[NpeFit, ...], Tensor],
) -> None:
    """Every training seed contributes exactly the declared independent draws."""
    fits, observed = native_fits
    ensemble = NpeEnsemble(fits)
    key = RandomKey(seed=73, stream="reporting", index=8)
    rng_before = torch.random.get_rng_state().clone()
    posterior = ensemble.sample(observed, per_seed=12, key=key)
    torch.testing.assert_close(torch.random.get_rng_state(), rng_before)
    assert posterior.sample_axis == "seed"
    assert [v.name for v in posterior.draws] == ["theta", "latent"]
    assert all(v.values.shape == (2, 12) for v in posterior.draws)
    assert posterior.estimator_stage == "reporting"
    replay = ensemble.sample(observed, per_seed=12, key=key)
    for left, right in zip(posterior.draws, replay.draws, strict=True):
        torch.testing.assert_close(left.values, right.values, rtol=0.0, atol=0.0)
    with pytest.raises(ValueError, match="collide"):
        NpeEnsemble((fits[0], fits[0]))


def test_tensor_artifacts_replay_and_refuse_provenance_or_integrity_changes(
    native_fits: tuple[tuple[NpeFit, ...], Tensor],
    tmp_path: Path,
) -> None:
    """Weights-only reconstruction preserves draws and checks caller expectations."""
    fits, observed = native_fits
    fit = fits[0]
    path = tmp_path / "fit.pt"
    save_npe(fit, path)
    restored = load_npe(path, expected=fit.provenance)
    key = RandomKey(seed=73, stream="reporting", index=0)
    before = NpeEnsemble((fit,)).sample(observed, per_seed=8, key=key)
    after = NpeEnsemble((restored,)).sample(observed, per_seed=8, key=key)
    torch.testing.assert_close(
        before.draws[0].values, after.draws[0].values, rtol=0.0, atol=0.0
    )
    changed = fit.provenance.model_copy(update={"design": reference("another design")})
    with pytest.raises(ValueError, match="Provenance mismatch"):
        load_npe(path, expected=changed)
    payload = torch.load(path, weights_only=True)
    name = next(iter(payload["state"]))
    payload["state"][name] = payload["state"][name] + 1
    torch.save(payload, path)
    with pytest.raises(ValueError, match="integrity"):
        load_npe(path, expected=fit.provenance)


def test_bounded_prior_and_incompatible_members_fail(
    native_fits: tuple[tuple[NpeFit, ...], Tensor],
) -> None:
    """Direct estimator sampling cannot silently bypass bounded prior support."""
    fits, _observed = native_fits
    settings = _settings()
    prior = torch.distributions.Independent(
        torch.distributions.Uniform(-torch.ones(2), torch.ones(2)), 1
    )
    with pytest.raises(ValueError, match="full-real"):
        fit_npe(
            torch.zeros((16, 2)),
            torch.zeros((16, 3, 1)),
            prior=prior,
            settings=settings,
            provenance=_provenance(settings),
        )
    different = fits[1].provenance.model_copy(
        update={"simulator": reference("different model")}
    )
    with pytest.raises(ValueError, match="Provenance mismatch"):
        NpeEnsemble((fits[0], replace(fits[1], provenance=different)))


@pytest.mark.parametrize(
    "device",
    [
        "cuda",
        "cuda:-1",
        "cuda:00",
        "cuda:1.5",
        "cuda:\u0660",
        "cuda:\uff10",
        "mps",
    ],
)
def test_settings_require_cpu_or_indexed_cuda(device: str) -> None:
    """Device identity cannot depend on an ambient CUDA selection."""
    with pytest.raises(ValueError, match="device"):
        _settings(device=device)


def test_default_cpu_serialization_remains_backward_compatible() -> None:
    """The new CPU default preserves existing settings and artifact identities."""
    assert "device" not in _settings().model_dump()
    assert _settings(device="cuda:0").model_dump()["device"] == "cuda:0"


def test_oversized_cuda_index_has_a_stable_adapter_error() -> None:
    """Backend parser limits cannot leak a backend-specific exception."""
    settings = _settings(device=f"cuda:{'9' * 100}")
    with pytest.raises(ValueError, match="Invalid NPE device"):
        sbi_backend_versions(device=settings.device)


def test_unavailable_cuda_device_fails_before_training() -> None:
    """An indexed but absent CUDA target cannot fall back to CPU."""
    index = torch.cuda.device_count()
    settings = _settings(device=f"cuda:{index}")
    prior = torch.distributions.Independent(
        torch.distributions.Normal(torch.zeros(2), torch.ones(2)), 1
    )
    with pytest.raises(ValueError, match="CUDA device is unavailable"):
        fit_npe(
            torch.zeros((16, 2)),
            torch.zeros((16, 3, 1)),
            prior=prior,
            settings=settings,
            provenance=_provenance(settings),
        )


def test_fixed_work_benchmark_executes_a_real_cpu_worker(tmp_path: Path) -> None:
    """The retained worker must execute native fitting rather than a skipped stub."""
    root = Path(__file__).parents[1]
    output = tmp_path / "worker.json"
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(root / "examples" / "benchmark_npe_pipeline.py"),
            str(tmp_path / "bank"),
            "--worker",
            "--device",
            "cpu",
            "--storage",
            "mapped",
            "--stage",
            "train",
            "--worker-output",
            str(output),
            "--rows",
            "96",
            "--units",
            "3",
            "--features",
            "1",
            "--max-epochs",
            "1",
            "--batch-size",
            "32",
            "--sample-draws",
            "8",
            "--calibration-replicates",
            "2",
            "--calibration-draws",
            "8",
        ],
        check=True,
        cwd=root,
    )
    record = json.loads(output.read_text())
    assert record["completed_epochs"] == 2
    assert len(record["training_trace"]["train_epochs"]) == 2
    assert record["training_trace"]["split_digests"]
    assert record["workload"]["sample_draws"] == 8
    assert "op_infer/rng.py" in record["source_identity"]["manifest"]
    assert record["source_identity"]["reference"]["kind"] == "source-manifest-v1"
    assert record["draw_digest"].startswith("sha256:")
    assert record["calibration_timing_only"]["replicates"] == 2
    assert record["bank_digests_verified_after_execution"] == {
        "theta": record["manifest"]["theta"]["digest"],
        "observations": record["manifest"]["observations"]["digest"],
    }


def _affected_keys(
    native: Any,  # noqa: ANN401
    theta: Tensor,
    observations: Tensor,
) -> list[int]:
    """Find keys for which the native network ignores the data for a parameter."""
    found = []
    for index in range(40):
        settings = _settings(index)
        with _torch_scope(settings.key):
            estimator = native(theta, observations, settings)
        if _unconditioned(estimator, settings) is not None:
            found.append(index)
    return found


def _native_network(
    theta: Tensor, observations: Tensor, settings: NpeSettings
) -> object:
    nets = importlib.import_module("sbi.neural_nets")
    return _native_builder(nets, settings)(theta, observations)


def _responses(estimator: Any, observations: Tensor) -> np.ndarray[Any, Any]:  # noqa: ANN401
    """Measure how far the draws of each parameter move with the observation."""
    estimator.eval()
    draws = []
    with torch.no_grad():
        for row in observations[:12]:
            torch.manual_seed(4)
            draws.append(estimator.sample((50,), condition=row[None])[:, 0].numpy())
    moved: np.ndarray[Any, Any] = np.asarray(draws).std(axis=0).max(axis=0)
    return moved


def test_every_parameter_depends_on_the_data() -> None:
    """Parameter orders that cut off a parameter are found and replaced."""
    generator = torch.Generator().manual_seed(9)
    theta = torch.randn((96, 2), generator=generator)
    observations = 5 * torch.randn((96, 3, 1), generator=generator)
    prior = torch.distributions.Independent(
        torch.distributions.Normal(torch.zeros(2), torch.ones(2)), 1
    )
    affected = _affected_keys(_native_network, theta, observations)
    # Two transforms of two parameters have the same order with probability one half.
    assert 10 <= len(affected) <= 30
    for index in (*affected[:3], *sorted(set(range(40)) - set(affected))[:3]):
        settings = _settings(index)
        with torch.random.fork_rng():
            with _torch_scope(settings.key):
                native = _native_network(theta, observations, settings)
            moved = _responses(native, observations)
        name = _unconditioned(native, settings)
        assert (moved.min() < 1e-5) == (name is not None)
        if name is not None:
            assert settings.parameter_names[int(moved.argmin())] == name
        with torch.random.fork_rng():
            fit = fit_npe(
                theta,
                observations,
                prior=prior,
                settings=settings,
                provenance=_provenance(settings),
            )
            assert _responses(fit.estimator, observations).min() > 1e-5


def test_unaffected_keys_keep_the_native_network() -> None:
    """The check itself draws no random numbers."""
    theta, observations = torch.randn((20, 2)), torch.randn((20, 3, 1))
    affected = _affected_keys(_native_network, theta, observations)
    index = next(i for i in range(40) if i not in affected)
    settings = _settings(index)
    nets = importlib.import_module("sbi.neural_nets")
    states = []
    for factory in (_native_builder, _conditioned_builder):
        with _torch_scope(settings.key):
            states.append(
                cast("Any", factory(nets, settings)(theta, observations)).state_dict()
            )
    for name, value in states[0].items():
        torch.testing.assert_close(value, states[1][name], rtol=0.0, atol=0.0)


def _small(index: int) -> NpeSettings:
    """Use few units, all of which are zero at the start for some keys."""
    return _settings(index).model_copy(
        update={"hidden_features": 4, "latent_dim": 2, "embedding_dim": 2}
    )


def _inactive_keys(theta: Tensor, observations: Tensor) -> list[int]:
    """Find keys with a layer that is zero for all data, apart from the order."""
    found = []
    for index in range(60):
        settings = _small(index)
        with _torch_scope(settings.key):
            estimator = _native_network(theta, observations, settings)
        if _unconditioned(estimator, settings) is None and (
            _inactive_share(estimator, observations) == 1
        ):
            found.append(index)
    return found


def _mixed_sizes() -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(9)
    observations = torch.randn((96, 3, 1), generator=generator)
    observations[::2, 2] = torch.nan
    return torch.randn((96, 2), generator=generator), observations


def _inputs(settings: NpeSettings) -> dict[str, Any]:
    return {
        "prior": torch.distributions.Independent(
            torch.distributions.Normal(torch.zeros(2), torch.ones(2)), 1
        ),
        "settings": settings,
        "provenance": _provenance(settings),
    }


def test_an_inactive_embedding_is_replaced() -> None:
    """Some small networks are zero for all data, and training does not repair it."""
    theta, observations = _mixed_sizes()
    affected = _inactive_keys(theta, observations)
    assert 3 <= len(affected) <= 40
    for index in affected[:4]:
        settings = _small(index)
        with torch.random.fork_rng():
            with _torch_scope(settings.key):
                native = _native_network(theta, observations, settings)
            # Cohorts of one size differ only in their values.
            assert _responses(native, observations[1::2]).max() < 1e-5
            fits = [
                fit_npe(theta, observations, **_inputs(settings), borrow_bank=borrow)
                for borrow in (False, True)
            ]
            assert _responses(fits[0].estimator, observations[1::2]).min() > 1e-5
        # Borrowed storage shows the same cohorts to the check.
        states = [cast("Any", fit.estimator).state_dict() for fit in fits]
        for name, value in states[0].items():
            torch.testing.assert_close(value, states[1][name], rtol=0.0, atol=0.0)


@pytest.mark.parametrize("index", [2, 16])
def test_borrowed_storage_gives_the_same_network(index: int) -> None:
    """These keys are sensitive to the cohorts that the check of the start sees."""
    theta, observations = _mixed_sizes()
    settings = _small(index)
    first, second = (
        cast(
            "Any",
            fit_npe(
                theta, observations, **_inputs(settings), borrow_bank=borrow
            ).estimator,
        ).state_dict()
        for borrow in (False, True)
    )
    for name, value in first.items():
        torch.testing.assert_close(value, second[name], rtol=0.0, atol=0.0)


def _embedding(observations: Tensor) -> Any:  # noqa: ANN401
    with torch.random.fork_rng():
        torch.manual_seed(1)
        embedding = build_masked_set_embedding(_settings())
    assert cast("Any", embedding).inactive(observations) < 1
    return embedding


@pytest.mark.parametrize("layer", ["unit.0", "unit.2", "head.0"])
def test_each_layer_of_the_embedding_is_checked(layer: str) -> None:
    """A unit network without output hides behind cohorts of different sizes."""
    _, observations = _mixed_sizes()
    embedding = _embedding(observations)
    linear = embedding.get_submodule(layer)
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.fill_(-1.0)
        assert embedding.inactive(observations) == 1
        varied = (embedding(observations) != embedding(observations[:1])).any()
        # The head still tells cohorts of two units from those of three.
        assert bool(varied) is (layer != "head.0")


def test_the_inactive_share_counts_present_units_and_cohorts() -> None:
    """Values that are equal for all cohorts do not count as inactive."""
    observations = torch.full((4, 3, 1), torch.nan)
    observations[:, 0] = torch.tensor([[1.0], [1.0], [1.0], [-1.0]])
    observations[3, 1] = -1.0
    embedding = _embedding(observations[:3])
    with torch.no_grad():
        for linear in (embedding.unit[0], embedding.unit[2], embedding.head[0]):
            linear.weight.fill_(1.0)
            linear.bias.zero_()
        # Two of five units are negative.
        assert embedding.inactive(observations) == pytest.approx(0.4)
        embedding.head[0].bias.fill_(-1.0)
        # The head is positive only for cohorts with a positive unit.
        assert embedding.inactive(observations) == pytest.approx(0.4)
        embedding.head[0].bias.fill_(-100.0)
        assert embedding.inactive(observations) == 1


@pytest.mark.parametrize("share", [0.95, 0.5])
def test_almost_inactive_embeddings_are_replaced(
    share: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Few active cohorts hardly train a layer, which can then become inactive."""
    settings = _settings()
    nets = importlib.import_module("sbi.neural_nets")
    shares = iter([share, 0.0])
    monkeypatch.setattr(
        "op_infer.adapters.sbi._inactive_share", lambda *_: next(shares)
    )
    with _torch_scope(settings.key):
        _conditioned_builder(nets, settings)(torch.randn(9, 2), torch.randn(9, 3, 1))
    assert len(list(shares)) == (0 if share > 0.9 else 1)


def test_data_without_an_active_network_are_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a fixed number of attempts, and not in an endless loop."""
    settings = _settings()
    nets = importlib.import_module("sbi.neural_nets")
    theta, observations = torch.randn((20, 2)), torch.randn((20, 3, 1))
    monkeypatch.setattr("op_infer.adapters.sbi._inactive_share", lambda *_: 1.0)
    with (
        _torch_scope(settings.key),
        pytest.raises(ValueError, match="Standardize the features"),
    ):
        _conditioned_builder(nets, settings)(theta, observations)


def test_resuming_an_inactive_checkpoint_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkpoint of an earlier version can have the defect."""
    theta, observations = _mixed_sizes()
    settings = _small(_inactive_keys(theta, observations)[0]).model_copy(
        update={"max_epochs": 4}
    )
    path = tmp_path / "checkpoint.pt"
    with monkeypatch.context() as patch:
        patch.setattr("op_infer.adapters.sbi._conditioned_builder", _native_builder)
        with pytest.warns(UserWarning, match="no parameter depends on their values"):
            fit_npe(
                theta,
                observations,
                **_inputs(settings),
                checkpoint_path=path,
                until_epoch=2,
            )
    with pytest.warns(UserWarning, match="no parameter depends on their values"):
        fit_npe(theta, observations, **_inputs(settings), resume_from=path)


def test_resuming_a_sorted_bank_checks_the_training_cohorts(tmp_path: Path) -> None:
    """The first rows of a bank can differ from the ones that the network was built for.

    All of the first 256 rows are equal here, and a layer may be zero for them.
    """
    generator = torch.Generator().manual_seed(3)
    theta = torch.randn((1024, 2), generator=generator)
    observations = torch.randn((1024, 3, 1), generator=generator)
    observations[:300] = -4.0
    with warnings.catch_warnings():
        warnings.filterwarnings("error", "All units of a layer")
        for index in range(12):
            settings = _small(index).model_copy(
                update={"max_epochs": 2, "batch_size": 256, "learning_rate": 1e-4}
            )
            inputs = _inputs(settings)
            path = tmp_path / f"{index}.pt"
            first = fit_npe(
                theta, observations, **inputs, checkpoint_path=path, until_epoch=2
            )
            fit_npe(theta, observations, **inputs, resume_from=path)
            if _inactive_share(first.estimator, observations) == 1:
                return
    pytest.fail("No network is inactive for the first rows")


def test_training_that_deactivates_the_embedding_warns() -> None:
    """Large steps can push all units of a layer below zero."""
    theta, observations = _mixed_sizes()
    warned = set()
    for index in range(12):
        settings = _small(index).model_copy(update={"learning_rate": 0.5})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = fit_npe(theta, observations, **_inputs(settings))
        share = _inactive_share(fit.estimator, observations)
        # Between these, only the cohorts of the validation split are active.
        if share == 1 or share < 0.8:
            found = any("lower learning_rate" in str(w.message) for w in caught)
            assert found is (share == 1)
            warned.add(found)
    assert warned == {False, True}


def test_one_transform_needs_a_single_parameter() -> None:
    """One order always leaves the first of several parameters without data."""
    settings = _settings().model_copy(update={"num_transforms": 1})
    prior = torch.distributions.Independent(
        torch.distributions.Normal(torch.zeros(2), torch.ones(2)), 1
    )
    with pytest.raises(ValueError, match="num_transforms >= 2"):
        fit_npe(
            torch.zeros((96, 2)),
            torch.zeros((96, 3, 1)),
            prior=prior,
            settings=settings,
            provenance=_provenance(settings),
        )
    alone = settings.model_copy(update={"parameter_names": ("theta",)})
    assert _unconditioned(object(), alone) is None


def test_loading_an_affected_fit_warns(
    native_fits: tuple[tuple[NpeFit, ...], Tensor],
    tmp_path: Path,
) -> None:
    """Fits saved by earlier versions can have the defect."""
    fit = native_fits[0][0]
    theta, observations = torch.randn((20, 2)), torch.randn((20, 3, 1))
    index = _affected_keys(_native_network, theta, observations)[0]
    settings = _settings(index)
    with _torch_scope(settings.key):
        estimator = _native_network(theta, observations, settings)
    old = NpeFit(
        estimator, settings, _provenance(settings), fit.n_simulations, fit.epochs
    )
    save_npe(old, tmp_path / "old.pt")
    with pytest.warns(UserWarning, match=r"old\.pt.* does not depend on the data"):
        load_npe(tmp_path / "old.pt", expected=old.provenance)


def test_resuming_an_affected_checkpoint_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """More epochs cannot repair a parameter that receives no data."""
    theta, observations = torch.randn((96, 2)), torch.randn((96, 3, 1))
    index = _affected_keys(_native_network, theta, observations)[0]
    settings = _settings(index).model_copy(update={"max_epochs": 4})
    inputs: dict[str, Any] = {
        "prior": torch.distributions.Independent(
            torch.distributions.Normal(torch.zeros(2), torch.ones(2)), 1
        ),
        "settings": settings,
        "provenance": _provenance(settings),
    }
    path = tmp_path / "checkpoint.pt"
    with monkeypatch.context() as patch:
        patch.setattr("op_infer.adapters.sbi._conditioned_builder", _native_builder)
        fit_npe(theta, observations, **inputs, checkpoint_path=path, until_epoch=2)
    with pytest.raises(ValueError, match="does not depend on the data; refit"):
        fit_npe(theta, observations, **inputs, resume_from=path)
