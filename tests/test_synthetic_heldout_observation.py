"""Manufactured native observation and failed-forward evidence; no fitted model."""

from __future__ import annotations

import importlib
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from op_infer.rng import RandomKey
from tests.test_provenance import provenance

if TYPE_CHECKING:
    from pathlib import Path

# A fixed tensor and fixed forward results replace scientific generation entirely.
# ruff: noqa: ANN401, SLF001


def _runner() -> Any:
    pytest.importorskip("jax")
    pytest.importorskip("op_engine")
    return importlib.import_module("examples.run_synthetic_heldout")


@pytest.mark.parametrize("invalid", [False, True])
def test_observe_exact_original_tensor_and_original_finite_guard(
    tmp_path: Path, *, invalid: bool
) -> None:
    """A fixed estimator tensor crosses the unchanged adapter once, even on NaN."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("sbi")
    runner = _runner()
    native = runner.native
    settings = native.NpeSettings(
        key=RandomKey(seed=867150, stream="synthetic-smoke.npe"),
        parameter_names=tuple(runner.POPULATION_NAMES),
        n_max=4,
        feature_dim=2,
    )
    identity = provenance().model_copy(
        update={
            "estimator_settings": native.npe_settings_reference(settings),
            "backend_versions": native.sbi_backend_versions(),
        }
    )
    values = torch.arange(768, dtype=torch.float32).reshape(256, 1, 3)
    if invalid:
        values[3, 0, 1] = float("nan")

    class FixedEstimator:
        calls = 0

        def eval(self) -> FixedEstimator:
            return self

        def state_dict(self) -> dict[str, Any]:
            return {"fixed": torch.zeros(1)}

        def sample(self, shape: tuple[int, ...], **options: Any) -> Any:
            self.calls += 1
            assert shape == (256,)
            assert options["condition"].shape == (1, 4, 2)
            return values

    estimator = FixedEstimator()
    fit = native.NpeFit(estimator, settings, identity, 512, 20)
    features = np.ones((4, 2), dtype=np.float32)
    key = runner.addressed("conditional", 0)
    if invalid:
        with pytest.raises(ValueError, match="NPE produced non-finite"):
            runner._condition_observed(fit, features, key, tmp_path)
        with np.load(tmp_path / "invalid-native-draws.npz") as arrays:
            saved = arrays["native_unreshaped"]
            assert saved.dtype == np.dtype(np.float32)
            assert saved.shape == (256, 1, 3)
            assert saved.tobytes() == values.numpy().tobytes()
    else:
        result = runner._condition_observed(fit, features, key, tmp_path)
        assert (
            result.draws[0].values[0].numpy().tobytes()
            == values[:, 0, 0].numpy().tobytes()
        )
        assert not (tmp_path / "invalid-native-draws.npz").exists()
    assert estimator.calls == 1
    # The patch restores the original bound method after either adapter outcome.
    restored_method: Any = estimator.sample
    assert restored_method.__func__ is FixedEstimator.sample
    record = json.loads((tmp_path / "native-sample-observation.json").read_text())
    assert record["finite"] is (not invalid)
    assert record["native_calls"] == 1


def test_failed_forward_retains_exact_result_without_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Save the failed result before propagating the original refusal unchanged."""
    runner = _runner()
    theta = np.arange(7, dtype=np.float64)
    values = np.asarray([np.nan, -0.0])
    flags = np.asarray([True, False])
    count = 0

    def forward(_theta: Any) -> tuple[Any, Any]:
        nonlocal count
        count += 1
        return values, flags

    def generate(_problem: Any, call: Any, parameters: Any, *_rest: Any) -> Any:
        assert call(parameters)[0] is values
        msg = "manufactured original numerical refusal"
        raise ValueError(msg)

    monkeypatch.setattr(runner, "generate_cohort", generate)
    monkeypatch.setattr(runner, "synchronize", lambda _value: None)
    path = tmp_path / "failed.npz"
    with pytest.raises(ValueError, match="original numerical refusal"):
        runner._generate(
            None, forward, theta, runner.addressed("simulation", 0), None, path
        )
    assert count == 1
    with np.load(path) as arrays:
        assert arrays["theta"].tobytes() == theta.tobytes()
        assert arrays["forward_values"].tobytes() == values.tobytes()
        assert arrays["forward_flags"].tobytes() == flags.tobytes()


def test_partial_projection_retains_completed_draws_and_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One failed draw closes its group without discarding earlier generated values."""
    runner = _runner()
    ledger = runner.PhaseLedger(tmp_path, 0)
    for name in ("generation", "conditioning", "rank"):
        ledger.start(name)
        ledger.finish(name)
    calls = {"four_unit_forward": 1, "conditioning": 1}
    generated = 0

    def generate(*_args: Any) -> Any:
        nonlocal generated
        generated += 1
        if generated == 3:
            msg = "manufactured projection refusal"
            raise ValueError(msg)
        values = dict.fromkeys(runner.CHANNELS, np.full((4, 2), generated, dtype=float))
        cells = {name: {"status": np.zeros((4, 2), dtype=np.int32)} for name in values}
        return SimpleNamespace(values=values, cell_data=cells), {
            "theta": np.arange(7.0)
        }

    monkeypatch.setattr(runner, "_generate", generate)
    with pytest.raises(ValueError, match="projection refusal"):
        runner._project(
            0, tmp_path, np.ones((256, 3)), None, None, None, ledger, {}, calls
        )
    ledger.close_failure("manufactured projection refusal")
    assert calls["four_unit_forward"] == 4
    assert ledger.entries["rank"]["status"] == "completed"
    assert ledger.entries["primary/2"]["status"] == "failed"
    with np.load(tmp_path / "projections/failed-partial-primary-00.npz") as arrays:
        assert arrays["draw_ids"].tolist() == [0, 1]
        assert arrays["new_unit_slot"].tolist() == [[0, 1, 2, 3]] * 2
        assert arrays["log_x_values"][:, 0, 0].tolist() == [1, 2]
    assert not list((tmp_path / "projections").glob("primary-*.npz"))


@pytest.mark.parametrize("failure", ["none", "conditioning", "projection"])
def test_full_row_composition_with_manufactured_boundary_results(  # noqa: PLR0915 -- complete composition outcomes
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Exercise snapshots/SBC/phase/provenance wiring without a trajectory or draw."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("sbi")
    pytest.importorskip("trade_study")
    pytest.importorskip("arviz_base")
    runner = _runner()
    cohort_module = importlib.import_module("op_infer.cohort")
    posterior_module = importlib.import_module("op_infer.posterior")
    layout = cohort_module.CohortLayout(
        units=runner.UNITS,
        channels=tuple(
            cohort_module.ChannelLayout(name=n, size=5) for n in runner.CHANNELS
        ),
    )

    def cohort(value: float) -> Any:
        times = dict.fromkeys(
            runner.CHANNELS, np.tile(np.arange(5, dtype=float), (4, 1))
        )
        values = dict.fromkeys(runner.CHANNELS, np.full((4, 5), value))
        masks = dict.fromkeys(runner.CHANNELS, np.ones((4, 5), dtype=bool))
        cells = {
            name: {
                "status": np.zeros((4, 5), dtype=np.int32),
                "lower_limit": np.full((4, 5), -1.0),
                "upper_limit": np.full((4, 5), np.inf),
            }
            for name in runner.CHANNELS
        }
        return cohort_module.UnitCohort(layout, times, values, masks, cells)

    observed, fresh = cohort(0.0), cohort(0.5)
    settings = runner.native.NpeSettings(
        key=RandomKey(seed=867150, stream="synthetic-smoke.npe"),
        parameter_names=tuple(runner.POPULATION_NAMES),
        n_max=4,
        feature_dim=1,
    )
    original = provenance().model_copy(
        update={"estimator_settings": runner.native.npe_settings_reference(settings)}
    )
    fit = SimpleNamespace(
        settings=settings,
        provenance=original,
        estimator=SimpleNamespace(state_dict=lambda: {"fixed": torch.zeros(1)}),
    )
    observed_features = observed.features(
        columns=dict.fromkeys(runner.CHANNELS, ("status", "lower_limit"))
    )
    monkeypatch.setattr(runner, "_resources", lambda: {"manufactured": True})
    monkeypatch.setattr(
        runner,
        "_load_inputs",
        lambda *_args: (original, fit, observed, observed_features),
    )
    # Metadata construction is real; its evaluate entry point is never invoked.
    make_problem = runner.make_problem
    evaluations = 0

    def metadata_only(*args: Any, **options: Any) -> Any:
        problem = make_problem(*args, **options)

        def forbidden(_theta: Any) -> Any:
            nonlocal evaluations
            evaluations += 1
            msg = "Manufactured composition must never evaluate an ODE"
            raise AssertionError(msg)

        return SimpleNamespace(
            cohort=problem.cohort, model=problem.model, evaluate=forbidden
        )

    monkeypatch.setattr(runner, "make_problem", metadata_only)
    monkeypatch.setattr(
        type(runner.PRIOR),
        "sample",
        lambda self, _key: dict.fromkeys(self.parameter_names, np.asarray(0.0)),
    )
    generated = 0

    def generate(*_args: Any) -> Any:
        nonlocal generated
        generated += 1
        if failure == "projection" and generated == 4:
            msg = "manufactured row projection failure"
            raise ValueError(msg)
        return fresh, {"theta": np.arange(7, dtype=float)}

    monkeypatch.setattr(runner, "_generate", generate)
    conditioned = 0

    def condition(_fit: Any, features: Any, key: Any, _output: Any) -> Any:
        nonlocal conditioned
        conditioned += 1
        if failure == "conditioning":
            msg = "manufactured row conditioning failure"
            raise ValueError(msg)
        identity = runner._native_reporting_provenance(fit, features, key)
        return posterior_module.Posterior(
            tuple(
                posterior_module.SampledVariable(
                    name, torch.linspace(-0.1, 0.1, 256).reshape(1, 256), ()
                )
                for name in runner.POPULATION_NAMES
            ),
            (
                posterior_module.Coordinate(
                    name="seed", labels=(settings.key.model_dump_json(),)
                ),
                posterior_module.Coordinate(name="draw", labels=tuple(range(256))),
            ),
            identity,
            sample_axis="seed",
        )

    monkeypatch.setattr(runner, "_condition_observed", condition)
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.pt").write_bytes(b"manufactured metadata input; no trained model")
    design = tmp_path / "design.npz"
    runner.save_numeric(
        design,
        {
            f"{name}_{field}": getattr(observed, field)[name]
            for name in runner.CHANNELS
            for field in ("times", "masks")
        },
    )
    output = tmp_path / "row"
    if failure == "none":
        result = runner.run_row(
            3,
            output,
            model,
            tmp_path / "not-read-observed",
            design,
            runner.file_digest(design),
        )
        assert result["calls"] == {"four_unit_forward": 33, "conditioning": 1}
        assert len(list((output / "projections").glob("exact-comparison-*.json"))) == 16
        sidecar = json.loads((output / "native-reporting-sidecar.json").read_text())
        native_identity = runner.Provenance.model_validate_json(
            json.dumps(sidecar["provenance"])
        )
        derived = runner.Provenance.model_validate_json(
            json.dumps(sidecar["derivation"])
        )
        assert native_identity.design == original.design
        assert derived.design == fresh.reference
        assert derived.numerical != original.numerical
        assert derived.target.qualification.status == "unqualified"
        restored = runner.load_netcdf(output / "posterior.nc", expected=derived)
        assert all(
            variable.values.dtype == np.dtype(np.float32) for variable in restored.draws
        )
        assert sidecar["numeric_payload"]["sha256"] == runner.file_digest(
            output / "posterior.nc"
        )
    else:
        with pytest.raises((ValueError, RuntimeError), match=r"failed|failure"):
            runner.run_row(
                3,
                output,
                model,
                tmp_path / "not-read-observed",
                design,
                runner.file_digest(design),
            )
        assert not (output / "result.json").exists()
        assert (output / "failed.json").exists()
    if failure == "conditioning":
        error = json.loads((output / "conditioning-failed.json").read_text())
        assert error["error"] == "ValueError"
        assert "manufactured row conditioning failure" in error["traceback"]
        assert error["calls"]["conditioning"] == 1
    assert conditioned == 1
    assert generated == {"none": 33, "conditioning": 1, "projection": 4}[failure]
    assert evaluations == 0
    phase = json.loads(max(output.glob("phase-*.json")).read_text())["entries"]
    assert phase["adequacy"]["status"] == "unassessed"
    assert phase["rank"]["status"] == (
        "failed" if failure == "conditioning" else "completed"
    )
    sbc = json.loads((output / "sbc-execution.json").read_text())
    assert sbc["written"] == 1
    assert sbc["failed"] == (failure == "conditioning")


def test_failed_noise_retains_original_readings_and_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Observe one fixed NaN reading before the original generator refuses it."""
    runner = _runner()
    law_type = runner.CensoredNormalObservation
    readings = np.asarray([np.nan, -0.0], dtype=np.float64)
    sample_calls = 0

    def sample(_self: Any, _latent: Any, _key: Any, **_options: Any) -> Any:
        nonlocal sample_calls
        sample_calls += 1
        return readings

    def generate(_problem: Any, forward: Any, theta: Any, key: Any, *_args: Any) -> Any:
        forward(theta)
        law = law_type(scale=1.0)
        channel = key.model_copy(update={"stream": key.stream + "/log_x"})
        actual = law.sample(np.ones(2), channel)
        assert actual is readings
        reported, _status = law.censor(actual, lower_limit=np.full(2, -1.0))
        assert np.isnan(reported[0])
        msg = "manufactured original post-noise refusal"
        raise ValueError(msg)

    monkeypatch.setattr(law_type, "sample", sample)
    monkeypatch.setattr(runner, "generate_cohort", generate)
    monkeypatch.setattr(runner, "synchronize", lambda _value: None)
    path = tmp_path / "noise-failed.npz"
    with pytest.raises(ValueError, match="post-noise refusal"):
        runner._generate(
            None,
            lambda _theta: (np.zeros(2), np.ones(2, dtype=bool)),
            np.zeros(7),
            runner.addressed("simulation", 0),
            None,
            path,
        )
    assert sample_calls == 1
    with np.load(path) as arrays:
        assert arrays["log_x_noise_raw"].tobytes() == readings.tobytes()
        assert arrays["log_x_noise_reported"].tobytes() == readings.tobytes()
        assert arrays["log_x_noise_status"].tolist() == [0, 0]
