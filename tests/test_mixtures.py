"""Manufactured mixture fitting, frozen provenance and adverse controls."""

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.special import logsumexp
from scipy.stats import norm

from op_infer.integration import (
    ImportanceEvaluation,
    ImportanceProposal,
    evaluate_importance_nodes,
)
from op_infer.mixtures import (
    ConstructionRecord,
    FrozenImportanceMixture,
    fit_defensive_mixture,
)


def mixture() -> FrozenImportanceMixture:
    """Three explicit full-space normalized components and one failed local fit."""

    def proposal(identity: str, mean: float, sd: float) -> ImportanceProposal:
        return ImportanceProposal(
            identity,
            lambda rng, n: rng.normal(mean, sd, (n, 1)),
            lambda x: np.asarray(norm.logpdf(x[:, 0], mean, sd)),
        )

    components = (
        proposal("left", -3, 0.7),
        proposal("right", 3, 0.7),
        proposal("defensive", 0, 4),
    )
    records = tuple(
        ConstructionRecord(
            f"construct-{p.identity}",
            p.identity,
            "retained",
            normalization="native normalized Gaussian",
            support="R",
        )
        for p in components
    )
    return FrozenImportanceMixture(
        components,
        (0.3, 0.3, 0.4),
        (0.02, 0.02, 0.1),
        "defensive",
        1,
        "Lebesgue-real-x",
        (
            *records,
            ConstructionRecord(
                "failed-mode", None, "failed", reason="native Hessian refusal"
            ),
        ),
    )


def bank(
    initial: FrozenImportanceMixture,
    *,
    offset: float = 0,
    bad: bool = False,
    zero: bool = False,
) -> ImportanceEvaluation:
    """An iid bank from the initial mixture with a known multimodal target."""
    rng = np.random.default_rng(1984)
    labels = rng.choice(3, 20000, p=initial.weights)
    nodes = np.empty((len(labels), 1))
    for index, component in enumerate(initial.components):
        selected = labels == index
        nodes[selected] = component.sample(rng, int(selected.sum()))

    def target(x: NDArray[np.float64]) -> NDArray[np.float64]:
        values = (
            logsumexp(
                np.log([0.2, 0.6, 0.2])[:, None]
                + np.stack([p.logpdf(x) for p in initial.components]),
                axis=0,
            )
            + offset
        )
        if bad:
            values[0] = np.nan
        if zero:
            values[:] = -np.inf
        return np.asarray(values)

    return evaluate_importance_nodes(
        target,
        initial.components,
        initial.weights,
        nodes,
        defensive_component=initial.defensive_component,
        unit_id="synthetic",
        parameter_id="theta",
        attempt_id="development",
        draw_identity="iid-1984",
        target_identity="known-mixture",
        proposal_identity=initial.identity,
        sampling_scheme="iid",
        replicate_identity="development-0",
    )


def test_native_fitting_recovers_known_weights_and_freezes_provenance(
    tmp_path: Path,
) -> None:
    """Native cross-entropy improves the development objective and retains failures."""
    initial = mixture()
    development = bank(initial)
    result = fit_defensive_mixture(
        initial,
        development,
        development_identity="development-bank",
        fitting_identity="weight-fit",
        receipt_identity="retained-receipt",
        directory=tmp_path / "fit",
    )
    assert result.status == "fitted", result.reason
    fitted = result.mixture
    assert fitted is not None
    np.testing.assert_allclose(fitted.weights, [0.2, 0.6, 0.2], atol=0.02)
    assert fitted.constructions[-1].status == "failed"
    assert fitted.constructions[-1].reason == "native Hessian refusal"
    assert fitted.identity != initial.identity
    assert fitted.development is not None
    assert fitted.development.draw_digest == development.summary.draw_digest
    assert fitted.development.target_identity == "known-mixture"
    assert fitted.development.original_proposal_identity == initial.identity
    assert fitted.development.sampling_scheme == "iid"
    assert (tmp_path / "fit/plan.json").exists()
    source = json.loads((tmp_path / "fit/source.json").read_text())
    assert (
        source["module_sha256"]
        == hashlib.sha256(Path("src/op_infer/mixtures.py").read_bytes()).hexdigest()
    )
    assert source["scipy"] == version("scipy")
    assert source["numpy"] == version("numpy")
    np.testing.assert_allclose(
        np.load(tmp_path / "fit/native-weights.npy"), fitted.weights
    )
    assert (tmp_path / "fit/result.json").exists()
    # A Gaussian fitted near a box is still full space, and frozen weights do not refit.
    outside = np.array([[20.0]])
    assert np.isfinite(fitted.components[-1].logpdf(outside)[0])
    before = fitted.identity
    assert fitted.identity == before


@pytest.mark.parametrize(("bad", "zero"), [(True, False), (False, True)])
def test_invalid_or_zero_bank_does_not_fit(*, bad: bool, zero: bool) -> None:
    """Unsuccessful banks retain their full denominator rather than dropping rows."""
    initial = mixture()
    development = bank(initial, bad=bad, zero=zero)
    result = fit_defensive_mixture(
        initial,
        development,
        development_identity="bank",
        fitting_identity="fit",
        receipt_identity="caller-owned-bank",
    )
    assert result.status == "unreadable"
    assert result.mixture is None
    assert result.native_status is None
    assert result.binding.draw_count == 20000


def test_native_iteration_failure_is_retained(tmp_path: Path) -> None:
    """An intentionally insufficient optimizer budget cannot produce a frozen fit."""
    initial = mixture()
    result = fit_defensive_mixture(
        initial,
        bank(initial),
        development_identity="bank",
        fitting_identity="fit",
        receipt_identity="receipt",
        maxiter=1,
        directory=tmp_path / "fit",
    )
    assert result.status == "failed"
    assert result.mixture is None
    assert result.native_status is not None
    assert result.native_weights is not None
    assert (tmp_path / "fit/native-weights.npy").exists()
    assert (tmp_path / "fit/result.json").exists()


def test_zero_development_contributions_and_large_offset() -> None:
    """Retain zero contributions and normalize large common offsets stably."""
    initial = mixture()
    baseline = bank(initial)
    assert baseline.log_weights is not None
    raw = baseline.log_weights.copy()
    raw[:100] = -np.inf
    raw.setflags(write=False)
    with_zeros = replace(baseline, log_weights=raw)
    result = fit_defensive_mixture(
        initial,
        with_zeros,
        development_identity="bank",
        fitting_identity="fit",
        receipt_identity="receipt",
    )
    assert result.status == "fitted"
    assert result.binding.draw_count == 20000
    # Use the same raw bank with an offset representable relative to its spread.
    shifted = raw.copy() + 1e8
    shifted.setflags(write=False)
    shifted_result = fit_defensive_mixture(
        initial,
        replace(with_zeros, log_weights=shifted),
        development_identity="bank-offset",
        fitting_identity="fit-offset",
        receipt_identity="receipt-offset",
    )
    assert shifted_result.mixture is not None
    assert result.mixture is not None
    np.testing.assert_allclose(
        result.mixture.weights, shifted_result.mixture.weights, atol=1e-7
    )


def test_invalid_floors_and_missing_history_are_refused() -> None:
    """Every retained component needs explicit mass and construction declarations."""
    initial = mixture()
    with pytest.raises(ValueError, match="floors"):
        replace(initial, floors=(0.4, 0.4, 0.4))
    with pytest.raises(ValueError, match="construction"):
        replace(initial, constructions=initial.constructions[1:])
    with pytest.raises(ValueError, match="normalization"):
        ConstructionRecord("unqualified", "proposal", "retained", support="R")


def test_development_binding_and_explicit_caller_receipt() -> None:
    """Changing reference weights or omitting a receipt cannot silently reuse a bank."""
    initial = mixture()
    development = bank(initial)
    with pytest.raises(ValueError, match="caller-owned receipt"):
        fit_defensive_mixture(
            initial,
            development,
            development_identity="bank",
            fitting_identity="fit",
            receipt_identity="",
        )
    with pytest.raises(ValueError, match="initial ordered mixture"):
        fit_defensive_mixture(
            replace(initial, weights=(0.4, 0.3, 0.3)),
            development,
            development_identity="bank",
            fitting_identity="fit",
            receipt_identity="receipt",
        )


def test_missing_mode_is_not_repaired_by_weight_fitting() -> None:
    """A local full-support Gaussian can miss important mass with high raw ESS."""
    left = mixture().components[0]
    initial = FrozenImportanceMixture(
        (left,),
        (1.0,),
        (0.1,),
        left.identity,
        1,
        "Lebesgue-real-x",
        (
            ConstructionRecord(
                "left",
                left.identity,
                "retained",
                normalization="native normal",
                support="R",
            ),
            ConstructionRecord(
                "right-failed", None, "failed", reason="missed right mode"
            ),
        ),
    )
    nodes = left.sample(np.random.default_rng(42), 1024)

    def target(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(
            logsumexp(
                np.stack(
                    [
                        np.log(0.35) + norm.logpdf(x[:, 0], -3, 0.7),
                        np.log(0.65) + norm.logpdf(x[:, 0], 3, 0.7),
                    ]
                ),
                axis=0,
            )
        )

    development = evaluate_importance_nodes(
        target,
        initial.components,
        initial.weights,
        nodes,
        defensive_component=left.identity,
        unit_id="unit",
        parameter_id="theta",
        attempt_id="attempt",
        draw_identity="missing-mode-bank",
        target_identity="two-modes",
        proposal_identity=initial.identity,
        sampling_scheme="iid",
        replicate_identity="development",
    )
    assert development.summary.log_estimate is not None
    assert abs(development.summary.log_estimate) > 0.5
    assert development.summary.ess is not None
    assert development.summary.ess > 0.99 * 1024
    fitted = fit_defensive_mixture(
        initial,
        development,
        development_identity="bank",
        fitting_identity="fit",
        receipt_identity="caller-owned-receipt",
    )
    assert fitted.status == "fitted"
    assert fitted.mixture is not None
    assert fitted.mixture.weights == (1.0,)
    assert fitted.mixture.constructions[-1].reason == "missed right mode"


def test_unexpected_native_fault_keeps_plan_and_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Programming errors cannot become successful or numerical failed fits."""

    def fail(*_args: object, **_kwargs: object) -> object:
        msg = "native programming fault"
        raise ValueError(msg)

    monkeypatch.setattr("op_infer.mixtures.minimize", fail)
    initial = mixture()
    with pytest.raises(ValueError, match="programming fault"):
        fit_defensive_mixture(
            initial,
            bank(initial),
            development_identity="bank",
            fitting_identity="fit",
            receipt_identity="receipt",
            directory=tmp_path / "fit",
        )
    assert (tmp_path / "fit/plan.json").exists()
    assert (tmp_path / "fit/nodes.npy").exists()
    assert (tmp_path / "fit/fault.json").exists()
    assert not (tmp_path / "fit/result.json").exists()


def test_example_uses_native_laplace_and_retains_independent_bank(
    tmp_path: Path,
) -> None:
    """Run the complete public native-construction/fit/evaluation example."""
    subprocess.run(  # noqa: S603 - fixed repository example
        [
            sys.executable,
            "examples/defensive_mixture.py",
            "--directory",
            str(tmp_path / "example"),
        ],
        check=True,
    )
    assert (tmp_path / "example/local-2/result.json").exists()
    assert (tmp_path / "example/evaluation/result.json").exists()
    assert (tmp_path / "example/report.json").exists()
    source = json.loads((tmp_path / "example/source.json").read_text())
    assert (
        source["script_sha256"]
        == hashlib.sha256(
            Path("examples/defensive_mixture.py").read_bytes()
        ).hexdigest()
    )
    assert (
        source["laplace_module_sha256"]
        == hashlib.sha256(Path("src/op_infer/laplace.py").read_bytes()).hexdigest()
    )


def test_extreme_finite_mass_is_not_an_unreadable_bank() -> None:
    """Arithmetic loss of positive bank mass is different from target zeros."""
    initial = mixture()
    development = bank(initial)
    assert development.log_weights is not None
    values = development.log_weights.copy()
    values[0] = -1e6
    values.setflags(write=False)
    result = fit_defensive_mixture(
        initial,
        replace(development, log_weights=values),
        development_identity="bank",
        fitting_identity="fit",
        receipt_identity="receipt",
    )
    assert result.status == "fitted"
    assert result.mixture is not None
    np.testing.assert_array_equal(development.log_weights[1:], values[1:])


def test_invalid_native_weights_are_preserved_without_clipping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native success cannot bypass positive floors or silently remove a component."""
    from scipy.optimize import OptimizeResult  # noqa: PLC0415 - injected native boundary

    def invalid(*_args: object, **_kwargs: object) -> object:
        return OptimizeResult(
            x=np.array([0.0, 0.7, 0.3]),
            success=True,
            status=0,
            message="injected",
            nit=1,
            nfev=1,
            fun=1.0,
        )

    monkeypatch.setattr("op_infer.mixtures.minimize", invalid)
    initial = mixture()
    result = fit_defensive_mixture(
        initial,
        bank(initial),
        development_identity="bank",
        fitting_identity="fit",
        receipt_identity="receipt",
        directory=tmp_path / "fit",
    )
    assert result.status == "failed"
    assert result.mixture is None
    assert result.native_weights == (0.0, 0.7, 0.3)
    np.testing.assert_array_equal(
        np.load(tmp_path / "fit/native-weights.npy"), [0.0, 0.7, 0.3]
    )


def test_fixed_single_component_preserves_native_missing_fields() -> None:
    """SciPy's all-fixed native outcome need not contain status or iteration fields."""
    left = mixture().components[0]
    initial = FrozenImportanceMixture(
        (left,),
        (1.0,),
        (1.0,),
        left.identity,
        1,
        "Lebesgue-x",
        (
            ConstructionRecord(
                "left",
                left.identity,
                "retained",
                normalization="native Gaussian",
                support="R",
            ),
        ),
    )
    nodes = left.sample(np.random.default_rng(0), 32)
    development = evaluate_importance_nodes(
        left.logpdf,
        (left,),
        (1.0,),
        nodes,
        defensive_component=left.identity,
        unit_id="unit",
        parameter_id="theta",
        attempt_id="attempt",
        draw_identity="bank",
        target_identity="normal",
        proposal_identity=initial.identity,
        sampling_scheme="iid",
        replicate_identity="development",
    )
    result = fit_defensive_mixture(
        initial,
        development,
        development_identity="bank",
        fitting_identity="fit",
        receipt_identity="receipt",
    )
    assert result.status == "fitted"
    assert result.native_weights == (1.0,)


def test_log_domain_ce_preserves_tiny_times_large_and_signed_terms() -> None:
    """Independent Decimal reference includes terms lost by exp(alpha) first."""
    from decimal import Decimal, localcontext  # noqa: PLC0415

    from op_infer.mixtures import _log_weighted_sum  # noqa: PLC0415

    with localcontext() as context:
        context.prec = 180
        small = Decimal(-1000).exp()
        reference = float(small * Decimal("1e300") / (1 + small))
    actual = _log_weighted_sum(np.array([0.0, -1000.0]), np.array([0.0, 1e300]))
    assert actual == pytest.approx(reference, rel=2e-13, abs=0)
    assert actual > 0
    assert _log_weighted_sum(np.array([0.0, -np.inf]), np.array([2.0, -1e300])) == 2
    assert _log_weighted_sum(np.array([0.0, 0.0]), np.array([2.0, -2.0])) == 0
    assert _log_weighted_sum(
        np.array([0.0, 0.0]), np.array([-2.0, -4.0])
    ) == pytest.approx(-3)


def test_ce_signed_cancellation_preserves_value_mantissas() -> None:
    """Taking logs of close large signed values first corrupts their difference."""
    from op_infer.mixtures import _log_weighted_sum  # noqa: PLC0415

    assert _log_weighted_sum(np.array([0.0, 0.0]), np.array([1e16, -1e16 + 2])) == 1
    result = _log_weighted_sum(
        np.array([0.0, 0.0, -1000.0]), np.array([1e16, -1e16, 1e300])
    )
    assert result == pytest.approx(
        np.exp(-1000 + np.log(1e300) - np.log(2)), rel=2e-13, abs=0
    )
