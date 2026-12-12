"""Supplied-node references and staged failure persistence."""

import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.special import logsumexp
from scipy.stats import norm

from op_infer.integration import (
    ImportanceEvaluation,
    ImportanceProposal,
    NumericalIntegrationError,
    SamplingScheme,
    evaluate_importance_nodes,
    integrate_unit_importance,
)


def masked(values: object, mask: object) -> NDArray[np.float64]:
    """Exercise masked inputs across NumPy's typed and older untyped constructors."""
    constructor = cast("Callable[..., NDArray[np.float64]]", np.ma.MaskedArray)
    return constructor(values, mask=mask)


def normal(identity: str, mean: float = 0.0) -> ImportanceProposal:
    """A full-space normalized proposal for manufactured controls."""
    return ImportanceProposal(
        identity,
        lambda rng, n: rng.normal(mean, 1, (n, 1)),
        lambda x: np.asarray(norm.logpdf(x[:, 0], loc=mean)),
    )


def evaluate(
    target: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    proposals: tuple[ImportanceProposal, ...],
    nodes: NDArray[np.float64],
    *,
    directory: Path | None = None,
    scheme: SamplingScheme = "deterministic",
) -> ImportanceEvaluation:
    """Bind explicit manufactured measure and attempt declarations."""
    return evaluate_importance_nodes(
        target,
        proposals,
        tuple(1 / len(proposals) for _ in proposals),
        nodes,
        defensive_component=proposals[-1].identity,
        unit_id="unit",
        parameter_id="theta",
        attempt_id="attempt",
        draw_identity="bank",
        target_identity="target",
        proposal_identity="mixture",
        sampling_scheme=scheme,
        replicate_identity="rep",
        directory=directory,
    )


def test_direct_whole_mixture_formula_and_common_nodes() -> None:
    """The denominator is the complete mixture, not a chosen component."""
    nodes = np.array([[-2.0], [0.0], [1.0], [3.0]])
    proposals = (normal("left", -2), normal("defensive", 1))

    def target(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(norm.logpdf(x[:, 0], scale=2))

    result = evaluate(target, proposals, nodes)
    direct_q = np.log((norm.pdf(nodes[:, 0], -2) + norm.pdf(nodes[:, 0], 1)) / 2)
    expected = norm.logpdf(nodes[:, 0], scale=2) - direct_q
    assert result.log_weights is not None
    assert result.summary.log_estimate is not None
    np.testing.assert_allclose(result.log_weights, expected, atol=1e-14)
    assert result.summary.log_estimate == pytest.approx(logsumexp(expected) - np.log(4))
    tighter = evaluate(lambda x: target(x) + 0.01, proposals, nodes)
    assert tighter.summary.draw_digest == result.summary.draw_digest
    assert tighter.summary.log_estimate == pytest.approx(
        result.summary.log_estimate + 0.01
    )
    assert not np.shares_memory(nodes, result.nodes)
    for values in (
        result.nodes,
        result.target_log_values,
        result.mixture_log_density,
        result.log_weights,
        *result.component_log_densities,
    ):
        assert values is not None
        assert not values.flags.writeable
    nodes[:] = 100
    assert result.nodes[0, 0] == -2


def test_boxed_target_keeps_full_space_proposal_and_zero_denominator() -> None:
    """Outside-box draws are zeros, never clipped, filtered or resampled."""
    nodes = np.array([[-4.0], [-0.5], [0.5], [4.0]])
    p = normal("full-space")
    result = evaluate(
        lambda x: np.where(abs(x[:, 0]) < 1, p.logpdf(x), -np.inf), (p,), nodes
    )
    assert result.outcomes == ("zero", "finite", "finite", "zero")
    assert result.summary.draw_count == 4
    assert result.summary.log_estimate is not None
    assert np.exp(result.summary.log_estimate) == pytest.approx(0.5)
    assert result.summary.zero_weight_count == 2
    assert result.evaluated_node_count == 4
    assert result.unresolved_node_count == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_invalid_values_are_raw_and_readonly(tmp_path: Path, bad: float) -> None:
    """Nonfinite raw values survive without a finite-subset estimate."""
    result = evaluate(
        lambda _x: np.array([bad, 0.0]),
        (normal("q"),),
        np.zeros((2, 1)),
        directory=tmp_path / "attempt",
    )
    assert result.summary.status == "unreadable"
    assert result.summary.log_estimate is None
    assert result.summary.invalid_weight_count == 1
    assert result.target_log_values is not None
    assert not result.target_log_values.flags.writeable
    assert result.outcomes == ("invalid", "finite")
    assert (
        np.isnan(np.load(tmp_path / "attempt/target.npy")[0])
        if np.isnan(bad)
        else np.isposinf(np.load(tmp_path / "attempt/target.npy")[0])
    )
    json.loads((tmp_path / "attempt/result.json").read_text())


@pytest.mark.parametrize("stage", ["target", "component-0", "component-1"])
@pytest.mark.parametrize(
    "fault", [NumericalIntegrationError, ValueError, TypeError, RuntimeError]
)
def test_partial_stage_artifacts_and_fault_boundary(
    tmp_path: Path, stage: str, fault: type[Exception]
) -> None:
    """Every prior stage is durable before a later callback is attempted."""
    directory = tmp_path / "attempt"
    nodes = np.array([[-1.0], [1.0]])

    def callback(name: str) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
        def run(x: NDArray[np.float64]) -> NDArray[np.float64]:
            assert (directory / "nodes.npy").exists()
            if name != "target":
                assert (directory / "target.npy").exists()
            if name == "component-1":
                assert (directory / "component-0.npy").exists()
            if name == stage:
                msg = "injected failure"
                raise fault(msg)
            return np.zeros(len(x))

        return run

    proposals = tuple(
        ImportanceProposal(str(i), normal(str(i)).sample, callback(f"component-{i}"))
        for i in range(2)
    )
    if fault is NumericalIntegrationError:
        result = evaluate(callback("target"), proposals, nodes, directory=directory)
        assert result.summary.status == "failed"
        assert result.summary.log_estimate is None
        assert result.unresolved_node_count == 2
        assert result.evaluated_node_count == 0
        assert result.outcomes == ("unresolved", "unresolved")
        assert result.summary.invalid_weight_count == 0
        assert len(result.component_log_densities) == (
            1 if stage == "component-1" else 0
        )
        for values in result.component_log_densities:
            assert values is not None
            assert not values.flags.writeable
        assert (directory / "result.json").exists()
    else:
        with pytest.raises(fault, match="injected"):
            evaluate(callback("target"), proposals, nodes, directory=directory)
        assert json.loads((directory / "fault.json").read_text())["stage"] == stage
        assert not (directory / "result.json").exists()
    np.testing.assert_array_equal(np.load(directory / "nodes.npy"), nodes)


def test_existing_directory_refused_before_callback(tmp_path: Path) -> None:
    """Attempts cannot silently overwrite retained evidence."""

    def forbidden(_x: NDArray[np.float64]) -> NDArray[np.float64]:
        pytest.fail("callback ran before directory validation")

    with pytest.raises(FileExistsError):
        evaluate(forbidden, (normal("q"),), np.zeros((2, 1)), directory=tmp_path)


def test_malformed_output_kept_then_propagated(tmp_path: Path) -> None:
    """Callback contract violations retain actual output rather than a false failure."""
    directory = tmp_path / "attempt"
    with pytest.raises(ValueError, match="one value per draw"):
        evaluate(
            lambda _x: np.array(0.0),
            (normal("q"),),
            np.zeros((2, 1)),
            directory=directory,
        )
    assert np.load(directory / "target.npy").shape == ()
    assert (directory / "fault.json").exists()


@pytest.mark.parametrize(
    "scheme", ["iid", "randomized_qmc", "deterministic", "dependent"]
)
def test_sampling_declarations_do_not_invent_uncertainty(
    scheme: SamplingScheme,
) -> None:
    """The same node arithmetic is independent of declared dependence metadata."""
    p = normal("q")
    result = evaluate(p.logpdf, (p,), np.zeros((3, 1)), scheme=scheme)
    assert result.sampling_scheme == scheme
    assert result.summary.log_estimate == pytest.approx(0.0)
    assert result.summary.ess == pytest.approx(3)
    assert not hasattr(result, "standard_error")


def test_persistence_failure_propagates_before_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A storage failure cannot become an expected numerical refusal."""

    def disk_error(
        _directory: Path | None, _name: str, _values: NDArray[np.float64]
    ) -> None:
        msg = "synthetic disk full"
        raise OSError(msg)

    def forbidden(_x: NDArray[np.float64]) -> NDArray[np.float64]:
        pytest.fail("target ran without retained nodes")

    monkeypatch.setattr("op_infer.integration._save_array", disk_error)
    with pytest.raises(OSError, match="disk full"):
        evaluate(
            forbidden, (normal("q"),), np.zeros((3, 1)), directory=tmp_path / "attempt"
        )
    assert not (tmp_path / "attempt/result.json").exists()


def test_example_retains_complete_arrays(tmp_path: Path) -> None:
    """Execute the public manufactured example in its installed interpreter."""
    subprocess.run(  # noqa: S603 - fixed example and task-owned output
        [
            sys.executable,
            "examples/supplied_importance_nodes.py",
            "--directory",
            str(tmp_path / "bank"),
        ],
        check=True,
    )
    for index in range(2):
        directory = tmp_path / "bank" / f"attempt-{index}"
        assert (directory / "result.json").exists()
        assert np.load(directory / "log-weights.npy").shape == (4,)
    guide = (Path(__file__).parents[1] / "docs/unit-integration.md").read_text()
    excerpts = re.findall(r"```json\n(.*?)```", guide, re.DOTALL)
    assert len(excerpts) == 1
    expected = json.loads(excerpts[0])
    summary = json.loads((tmp_path / "bank/attempt-0/result.json").read_text())[
        "summary"
    ]
    assert {name: summary[name] for name in expected} == expected


@pytest.mark.parametrize(
    ("target_value", "density_value"), [(1e308, -1e308), (-1e308, 1e308)]
)
def test_nonrepresentable_log_weight_is_invalid(
    target_value: float, density_value: float
) -> None:
    """Arithmetic overflow must not be confused with a legitimate target zero."""
    p = ImportanceProposal(
        "q", normal("q").sample, lambda x: np.full(len(x), density_value)
    )
    result = evaluate(lambda x: np.full(len(x), target_value), (p,), np.zeros((2, 1)))
    assert result.summary.status == "unreadable"
    assert result.summary.invalid_weight_count == 2
    assert result.summary.zero_weight_count == 0
    assert result.summary.log_estimate is None


@pytest.mark.parametrize(
    "value",
    [
        np.array([1 + 2j, 1 + 2j]),
        np.array(["1", "2"]),
        np.array([1, 2]),
        masked([0.0, 9.0], [False, True]),
    ],
)
@pytest.mark.parametrize("stage", ["target", "component"])
def test_non_real_or_masked_callback_is_retained_fault(
    tmp_path: Path, value: NDArray[np.float64], stage: str
) -> None:
    """Casting must not alter the numerical meaning of a callback output."""
    p = normal("q")

    def supplied(_x: NDArray[np.float64]) -> NDArray[np.float64]:
        return value

    target = supplied if stage == "target" else p.logpdf
    if stage != "target":
        p = ImportanceProposal("q", p.sample, supplied)
    directory = tmp_path / "attempt"
    with pytest.raises(TypeError, match=r"Masked|real floating"):
        evaluate(target, (p,), np.zeros((2, 1)), directory=directory)
    assert (directory / "fault.json").exists()
    assert not (directory / "result.json").exists()
    name = "target" if stage == "target" else "component-0"
    np.testing.assert_array_equal(np.load(directory / f"{name}.npy"), np.asarray(value))
    if isinstance(value, np.ma.MaskedArray):
        np.testing.assert_array_equal(
            np.load(directory / f"{name}-mask.npy"), [0.0, 1.0]
        )


def test_masked_nodes_refused_before_callbacks(tmp_path: Path) -> None:
    """No mask can disappear before target evaluation."""
    nodes = masked([[0.0], [9.0]], [[False], [True]])
    with pytest.raises(TypeError, match="Masked"):
        evaluate(
            normal("q").logpdf, (normal("q"),), nodes, directory=tmp_path / "attempt"
        )
    assert not (tmp_path / "attempt").exists()


def test_wider_float_nodes_require_float64_representability() -> None:
    """A finite wider value cannot become an infinite callback node."""
    if np.finfo(np.longdouble).max <= np.finfo(np.float64).max:
        pytest.skip("No wider floating dtype on this host")
    nodes = np.array([[np.finfo(np.longdouble).max]], dtype=np.longdouble)
    with pytest.raises(ValueError, match="representable"):
        evaluate(
            normal("q").logpdf,
            (normal("q"),),
            cast("NDArray[np.float64]", cast("object", nodes)),
        )


def test_iid_sampler_cannot_silently_discard_masks() -> None:
    """The preserved iid entry point obeys the same host array contract."""
    p = ImportanceProposal(
        "masked-sampler",
        lambda _rng, n: masked(np.zeros((n, 1)), np.ones((n, 1), dtype=bool)),
        normal("q").logpdf,
    )
    with pytest.raises(TypeError, match="Masked"):
        integrate_unit_importance(
            p.logpdf,
            (p,),
            (1.0,),
            defensive_component=p.identity,
            dimension=1,
            draw_count=3,
            rng=np.random.default_rng(0),
            unit_id="unit",
            parameter_id="theta",
            attempt_id="attempt",
            draw_identity="bank",
            target_identity="target",
            proposal_identity="proposal",
        )
