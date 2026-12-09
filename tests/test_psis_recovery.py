"""Native PSIS Gaussian references and immutable failed-attempt recovery controls."""

from __future__ import annotations

import importlib
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy.stats import norm

from op_infer.adapters.psis import PSISContext, PSISRefitRecovery, psis_unit
from op_infer.loo import LOORecord
from op_infer.posterior import ArtifactReference, Qualification
from op_infer.rng import RandomKey

if TYPE_CHECKING:
    from numpy.typing import NDArray

pytest.importorskip("arviz_stats")


def reference(text: str) -> ArtifactReference:
    """Bind the explicit synthetic test declaration."""
    return ArtifactReference.from_bytes(text.encode(), kind="psis-test-v1")


def context() -> PSISContext:
    """Bind a complete Gaussian example and exact full-data conditioning control."""
    posterior = reference("Normal posterior; mean=sum(y)/5,variance=1/5; quantile bank")
    return PSISContext(
        unit_id="u3",
        training_ids=("u0", "u1", "u2"),
        model=reference("theta~N(0,1); y_i|theta~N(theta,1)"),
        target=reference(
            "complete independent scalar units; heldout log predictive density"
        ),
        data_identity=reference("ordered y=(.2,-.1,.4,3)"),
        execution=reference("deterministic100000quantiles; shuffled734"),
        posterior=posterior,
        posterior_qualification=Qualification(
            status="qualified",
            scope=posterior,
            reason="Exact conjugate law; deterministic quadrature, not MCMC",
            evidence=(
                reference("Normal conjugacy parameters and finite quantile bank"),
            ),
        ),
    )


def bank() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return exact full-posterior quantiles and the last unit's native likelihood."""
    y = np.array([0.2, -0.1, 0.4, 3.0])
    draws = norm.ppf(
        (np.arange(100000) + 0.5) / 100000, loc=y.sum() / 5, scale=np.sqrt(0.2)
    )
    np.random.default_rng(734).shuffle(draws)
    return y, norm.logpdf(y[-1], loc=draws.reshape(2, -1))


def refit(c: PSISContext) -> LOORecord:
    """Declare the exact complement fit and predictive Normal target."""
    score = float(norm.logpdf(3.0, loc=(0.2 - 0.1 + 0.4) / 4, scale=np.sqrt(1.25)))
    return LOORecord(
        c.unit_id,
        c.training_ids,
        c.model,
        c.target,
        c.data_identity,
        reference("independent exact complement conditioning"),
        RandomKey(seed=19, stream="exact-refit"),
        RandomKey(seed=19, stream="exact-score"),
        "scored",
        score,
        reference("complement posterior mean=.125,variance=.25"),
        None,
    )


def test_native_psis_predictive_density_matches_exact_complement() -> None:
    """Native smoothing has the correct likelihood sign and unit conditioning."""
    _, likelihood = bank()
    original = likelihood.copy()
    result = psis_unit(likelihood, context=context(), max_pareto_k=0.7)
    assert result.record.status == "usable"
    assert result.record.usable_log_predictive == pytest.approx(
        refit(context()).score, abs=0.005
    )
    assert result.weights is not None
    assert not result.weights.flags.writeable
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_array_equal(likelihood, original)
    result.record.model_dump_json()


def test_failed_tail_keeps_plain_importance_diagnostic_and_independent_recovery() -> (
    None
):
    """An intentionally stringent fixed rule cannot be rescued by a finite IS value."""
    _, likelihood = bank()
    c = context()
    result = psis_unit(likelihood, context=c, max_pareto_k=0.000001)
    assert result.record.status == "failed"
    assert result.record.usable_log_predictive is None
    assert result.record.raw_log_predictive.status == "available"
    exact = refit(c)
    assert exact.fit_artifact is not None
    qualification = Qualification(
        status="qualified",
        scope=exact.fit_artifact,
        reason="Independent closed-form complement posterior and predictive Normal",
        evidence=(reference("analytic complement conditioning reference"),),
    )
    recovered = PSISRefitRecovery(
        original=result.record, refit=exact, qualification=qualification
    )
    assert recovered.original == result.record
    assert recovered.original.status == "failed"
    assert recovered.refit.score == exact.score
    assert (
        PSISRefitRecovery.model_validate_json(recovered.model_dump_json()) == recovered
    )
    with pytest.raises(ValueError, match="matching unit"):
        PSISRefitRecovery(
            original=result.record,
            refit=replace(exact, data_identity=reference("different dataset")),
            qualification=qualification,
        )
    with pytest.raises(ValueError, match="matching unit"):
        PSISRefitRecovery(
            original=result.record,
            refit=exact,
            qualification=qualification.model_copy(
                update={"scope": reference("unrelated fit")}
            ),
        )
    with pytest.raises(ValueError, match="matching unit"):
        PSISRefitRecovery(
            original=result.record,
            refit=exact,
            qualification=qualification.model_copy(update={"status": "unqualified"}),
        )


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_nonfinite_unit_likelihoods_keep_the_complete_draw_denominator(
    bad: float,
) -> None:
    """One bad draw cannot be filtered into an apparently usable unit score."""
    _, likelihood = bank()
    likelihood[0, 0] = bad
    result = psis_unit(likelihood, context=context(), max_pareto_k=0.7)
    assert result.record.status == "nonfinite"
    assert result.record.n_nonfinite == 1
    assert result.record.usable_log_predictive is None
    assert result.weights is None
    result.record.model_dump_json()


def test_constant_likelihood_has_an_undefined_tail_without_plain_is_fallback() -> None:
    """A finite harmonic mean does not turn an undefined native tail into success."""
    result = psis_unit(np.full((2, 1000), -2.0), context=context(), max_pareto_k=0.7)
    assert result.record.status in {"failed", "undefined"}
    assert result.record.usable_log_predictive is None
    assert result.record.raw_log_predictive.value == pytest.approx(-2.0)
    result.record.model_dump_json()


@pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
def test_native_refusal_is_retained_but_unexpected_fault_propagates(
    monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    """Keep declared numerical refusals without swallowing programming faults."""
    array_stats = importlib.import_module("arviz_stats.base").array_stats

    def fail(*_args: object, **_kwargs: object) -> None:
        message = "injected native failure"
        raise error_type(message)

    monkeypatch.setattr(array_stats, "psislw", fail)
    _, likelihood = bank()
    if error_type is RuntimeError:
        with pytest.raises(RuntimeError, match="injected native failure"):
            psis_unit(likelihood, context=context(), max_pareto_k=0.7)
    else:
        result = psis_unit(likelihood, context=context(), max_pareto_k=0.7)
        assert result.record.status == "failed"
        assert result.record.usable_log_predictive is None
        assert result.record.raw_log_predictive.status == "available"
        assert result.weights is None
        assert "injected native failure" in str(result.record.reason)
        result.record.model_dump_json()
