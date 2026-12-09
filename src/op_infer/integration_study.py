"""Paired complete-evaluation precision and cost records using native trade-study."""

from __future__ import annotations

import hashlib
import sys
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Literal, cast

import numpy as np

from op_infer.integration import SamplingScheme, _save_array, _save_json, _text

type PairingKind = Literal["physical_nodes", "base_addresses", "independent"]
type ValueKind = Literal["integral", "log_integral", "reference_error"]

__all__ = [
    "CostLedger",
    "CostSummary",
    "IntegrationTrial",
    "PairedIntegrationAssessment",
    "PrecisionPanel",
    "assess_integration_pair",
]


@dataclass(frozen=True)
class CostLedger:
    """Disjoint measured task-phase seconds; None means unmeasured, never zero."""

    fitting_seconds: float | None
    setup_seconds: float | None
    compilation_seconds: float | None
    evaluation_seconds: float | None

    def __post_init__(self) -> None:
        """Refuse invalid cost values while retaining unknown phases."""
        for name, value in asdict(self).items():
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                msg = "Cost seconds require real numbers or explicit unknowns"
                raise TypeError(msg)
            measured = float(value)
            if not np.isfinite(measured) or measured < 0:
                msg = "Measured cost seconds must be finite and nonnegative"
                raise ValueError(msg)
            object.__setattr__(self, name, measured)


@dataclass(frozen=True)
class IntegrationTrial:
    """One planned complete evaluation or scramble, including unsuccessful attempts."""

    replicate_identity: str
    status: Literal["estimated", "failed", "unreadable", "not_run"]
    value: float | None
    sampling_scheme: SamplingScheme
    proposal_identity: str
    development_identity: str
    random_identity: str | None
    node_digest: str | None
    transform_identity: str | None
    cost: CostLedger
    receipt_identity: str
    reason: str | None = None

    def __post_init__(self) -> None:
        """Keep failed diagnostic values separate from usable scores."""
        for name in (
            "replicate_identity",
            "proposal_identity",
            "development_identity",
            "receipt_identity",
        ):
            _text(getattr(self, name), name)
        if self.status not in {"estimated", "failed", "unreadable", "not_run"}:
            msg = "Unknown integration trial status"
            raise ValueError(msg)
        if self.status == "estimated":
            if (
                self.value is None
                or isinstance(self.value, bool)
                or not isinstance(self.value, (int, float, np.integer, np.floating))
                or not np.isfinite(float(self.value))
            ):
                msg = "Estimated trial requires a finite usable value"
                raise ValueError(msg)
            object.__setattr__(self, "value", float(self.value))
            if self.random_identity is None:
                msg = "Completed trial requires its random/deterministic bank identity"
                raise ValueError(msg)
        elif self.value is not None or not self.reason:
            msg = (
                "Unsuccessful trial needs an absent usable value and an explicit reason"
            )
            raise ValueError(msg)
        if self.status != "estimated" and self.reason is not None:
            _text(self.reason, "unsuccessful trial reason")
        for name in ("random_identity", "node_digest", "transform_identity"):
            value = getattr(self, name)
            if value is not None:
                _text(value, name)


@dataclass(frozen=True)
class PrecisionPanel:
    """Descriptive ddof=1 spread under independent finite-variance replication."""

    replicate_identities: tuple[str, ...]
    mean: float | None
    sample_sd: float | None
    estimated_mcse: float | None
    reason: str | None


@dataclass(frozen=True)
class CostSummary:
    """All charged task seconds, distinct from whole-study wall time."""

    complete_seconds: float | None
    observed_seconds: float | None
    unmeasured_phases: tuple[str, ...]
    reason: str | None


@dataclass(frozen=True)
class PairedIntegrationAssessment:
    """Complete attempts and conditional summaries, with no precision pass/fail rule."""

    planned_replicates: tuple[str, ...]
    trials_a: tuple[IntegrationTrial, ...]
    trials_b: tuple[IntegrationTrial, ...]
    estimand: str
    value_kind: ValueKind
    sampling_scheme: SamplingScheme
    pairing_kind: PairingKind
    independent_replication_identity: str | None
    precision_requirement: str
    cost_allocation_identity: str
    receipt_identity: str
    one_time_cost_a: CostLedger
    one_time_cost_b: CostLedger
    study_wall_seconds: float | None
    panel_a: PrecisionPanel
    panel_b: PrecisionPanel
    paired_panel: PrecisionPanel
    status_counts_a: tuple[tuple[str, int], ...]
    status_counts_b: tuple[tuple[str, int], ...]
    cost_a: CostSummary
    cost_b: CostSummary
    conditional_on_retained_pairs: bool
    arithmetic_failed_pairs: tuple[str, ...]
    interval: tuple[float, float] | None
    interval_reason: str | None
    method: Literal["bootstrap", "t"]
    confidence: float
    bootstrap_count: int
    seed: int
    runtime: tuple[tuple[str, str], ...]


def _panel(
    ids: tuple[str, ...], values: list[float], scheme: SamplingScheme
) -> PrecisionPanel:
    if not values:
        return PrecisionPanel(ids, None, None, None, "No successful replicate values")
    with np.errstate(over="ignore", invalid="ignore"):
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
    mean_value = mean if np.isfinite(mean) else None
    if sd is None or not np.isfinite(sd):
        return PrecisionPanel(
            ids,
            mean_value,
            None,
            None,
            "Fewer than two values or nonrepresentable sample spread",
        )
    if scheme == "deterministic":
        return PrecisionPanel(
            ids,
            mean_value,
            sd,
            None,
            "Deterministic panel has no Monte Carlo uncertainty",
        )
    return PrecisionPanel(
        ids,
        mean_value,
        sd,
        sd / np.sqrt(len(values)),
        "Conditional successes/fixed proposal; independent finite variance assumed",
    )


def _cost(one_time: CostLedger, rows: tuple[IntegrationTrial, ...]) -> CostSummary:
    missing = []
    values = []
    for identity, ledger in (
        ("one_time", one_time),
        *((r.replicate_identity, r.cost) for r in rows),
    ):
        for name, value in asdict(ledger).items():
            if value is None:
                missing.append(f"{identity}/{name}")
            else:
                values.append(value)
    with np.errstate(over="ignore", invalid="ignore"):
        total = float(np.sum(values))
    if not np.isfinite(total):
        return CostSummary(None, None, tuple(missing), "Cost sum is not representable")
    return CostSummary(
        None if missing else total,
        total,
        tuple(missing),
        "Unmeasured phases remain" if missing else None,
    )


def _rows(
    planned: tuple[str, ...], rows: tuple[IntegrationTrial, ...], scheme: SamplingScheme
) -> tuple[IntegrationTrial, ...]:
    indexed = {r.replicate_identity: r for r in rows}
    if len(indexed) != len(rows) or set(indexed) != set(planned):
        msg = "Each planned ID needs one row per side, including failures/not-run"
        raise ValueError(msg)
    ordered = tuple(indexed[i] for i in planned)
    if any(r.sampling_scheme != scheme for r in ordered):
        msg = "IID, randomized-QMC and deterministic panels cannot be mixed"
        raise ValueError(msg)
    if len({(r.proposal_identity, r.development_identity) for r in ordered}) != 1:
        msg = "Each side must use one frozen proposal/development bank"
        raise ValueError(msg)
    addresses = [r.random_identity for r in ordered if r.status == "estimated"]
    if len(set(addresses)) != len(addresses):
        msg = "Replicate evaluations require distinct random/bank addresses"
        raise ValueError(msg)
    return ordered


def _pairing(a: IntegrationTrial, b: IntegrationTrial, kind: PairingKind) -> None:
    if a.status != "estimated" or b.status != "estimated":
        return
    if kind == "physical_nodes":
        valid = a.node_digest is not None and a.node_digest == b.node_digest
    elif kind == "base_addresses":
        valid = (
            a.random_identity == b.random_identity
            and a.transform_identity is not None
            and b.transform_identity is not None
        )
    else:
        valid = a.random_identity != b.random_identity
    if not valid:
        msg = "Completed pair does not satisfy the declared node/address coupling"
        raise ValueError(msg)


def _require_native_count(actual: int, expected: int) -> None:
    if actual != expected:
        msg = f"Native pair count {actual} differs from retained denominator {expected}"
        raise RuntimeError(msg)


def _runtime() -> tuple[tuple[str, str], ...]:
    versions = []
    for name in ("op-infer", "numpy", "scipy", "trade-study"):
        try:
            found = version(name)
        except PackageNotFoundError:
            found = "not installed"
        versions.append((name, found))
    return (
        ("module_sha256", hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        ("python", sys.version),
        *versions,
    )


def assess_integration_pair(  # noqa: C901, PLR0912, PLR0913, PLR0915 - explicit study ledger and readings
    planned_replicates: tuple[str, ...],
    trials_a: tuple[IntegrationTrial, ...],
    trials_b: tuple[IntegrationTrial, ...],
    *,
    estimand: str,
    value_kind: ValueKind,
    sampling_scheme: SamplingScheme,
    pairing_kind: PairingKind,
    independent_replication_identity: str | None,
    precision_requirement: str,
    cost_allocation_identity: str,
    receipt_identity: str,
    one_time_cost_a: CostLedger,
    one_time_cost_b: CostLedger,
    study_wall_seconds: float | None = None,
    method: Literal["bootstrap", "t"] = "bootstrap",
    confidence: float = 0.95,
    bootstrap_count: int = 2000,
    seed: int = 0,
    directory: Path | None = None,
) -> PairedIntegrationAssessment:
    """Assess complete independent evaluations, preserving all planned attempts.

    Native trade-study supplies the conditional paired mean-difference interval.
    Side spread uses each side's own successes (ddof=1); MCSE assumes independent
    finite-variance complete evaluations and is conditional on a fixed fitted
    proposal. RQMC replicates are whole independent scrambles, not their nodes.
    Deterministic panels have no Monte Carlo interval. Zero empirical spread
    establishes no precision guarantee. Log-estimate means are not log evidence.

    Cost ledgers charge disjoint task-phase seconds, including unsuccessful work.
    Charge one-time fitting/setup once per side and repeated work in each trial;
    declare shared allocation explicitly. Summed task seconds are neither hardware
    utilization nor study wall time. Unmeasured cost remains unavailable.

    A fresh directory retains the complete input plan before summary/native calls.
    Otherwise the caller owns the required receipt. Identities declare rather than
    authenticate independence, coupling or cost completeness. No ESS gate or
    automatic attainment of the caller's precision requirement is supplied.

    Returns:
        All attempts, side/paired summaries, conditional interval and complete costs.

    Raises:
        ValueError: Controls, planned counts or coupling declarations are invalid.
        ImportError: Native intervals require the optional study dependency.
        TypeError: A numeric declaration is not a real scalar.
        FileExistsError: The supplied directory already exists.
    """
    planned = tuple(planned_replicates)
    if not planned or len(set(planned)) != len(planned):
        msg = "Nonempty unique planned replicate identities required"
        raise ValueError(msg)
    for identity in planned:
        _text(identity, "replicate identity")
    for name, value in (
        ("estimand", estimand),
        ("precision requirement", precision_requirement),
        ("cost allocation", cost_allocation_identity),
        ("caller receipt", receipt_identity),
    ):
        _text(value, name)
    if isinstance(confidence, bool) or not isinstance(
        confidence, (int, float, np.integer, np.floating)
    ):
        msg = "Confidence must be a real probability"
        raise TypeError(msg)
    confidence = float(confidence)
    if (
        sampling_scheme not in {"iid", "randomized_qmc", "deterministic"}
        or value_kind not in {"integral", "log_integral", "reference_error"}
        or pairing_kind not in {"physical_nodes", "base_addresses", "independent"}
        or method not in {"bootstrap", "t"}
        or not np.isfinite(confidence)
        or not 0 < confidence < 1
        or type(bootstrap_count) is not int
        or bootstrap_count < 2
        or type(seed) is not int
        or seed < 0
    ):
        msg = "Invalid sampling, estimand, pairing or interval controls"
        raise ValueError(msg)
    if sampling_scheme != "deterministic":
        if independent_replication_identity is None:
            msg = "Independent complete-replication assumption identity required"
            raise ValueError(msg)
        _text(independent_replication_identity, "independent replication identity")
    if study_wall_seconds is not None:
        if isinstance(study_wall_seconds, bool) or not isinstance(
            study_wall_seconds, (int, float, np.integer, np.floating)
        ):
            msg = "Study wall seconds require a real value or an explicit unknown"
            raise TypeError(msg)
        study_wall_seconds = float(study_wall_seconds)
        if not np.isfinite(study_wall_seconds) or study_wall_seconds < 0:
            msg = "Study wall seconds must be finite and nonnegative"
            raise ValueError(msg)
    a, b = (
        _rows(planned, trials_a, sampling_scheme),
        _rows(planned, trials_b, sampling_scheme),
    )
    if pairing_kind == "independent":
        addresses_a = {row.random_identity for row in a if row.status == "estimated"}
        addresses_b = {row.random_identity for row in b if row.status == "estimated"}
        if addresses_a & addresses_b:
            msg = "Independent sides require disjoint completed random addresses"
            raise ValueError(msg)
    for left, right in zip(a, b, strict=True):
        _pairing(left, right, pairing_kind)
    runtime = _runtime()
    if directory is not None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        _save_json(
            directory / "plan.json",
            {
                "planned": planned,
                "a": [asdict(r) for r in a],
                "b": [asdict(r) for r in b],
                "estimand": estimand,
                "value_kind": value_kind,
                "sampling_scheme": sampling_scheme,
                "pairing_kind": pairing_kind,
                "independent_replication_identity": independent_replication_identity,
                "precision_requirement": precision_requirement,
                "cost_allocation_identity": cost_allocation_identity,
                "receipt_identity": receipt_identity,
                "one_time_cost_a": asdict(one_time_cost_a),
                "one_time_cost_b": asdict(one_time_cost_b),
                "study_wall_seconds": study_wall_seconds,
                "method": method,
                "confidence": confidence,
                "bootstrap_count": bootstrap_count,
                "seed": seed,
            },
        )
        _save_json(directory / "source.json", dict(runtime))

    def side(rows: tuple[IntegrationTrial, ...]) -> PrecisionPanel:
        selected = [r for r in rows if r.value is not None]
        return _panel(
            tuple(r.replicate_identity for r in selected),
            [r.value for r in selected if r.value is not None],
            sampling_scheme,
        )

    paired = [
        (left, right)
        for left, right in zip(a, b, strict=True)
        if left.value is not None and right.value is not None
    ]
    ids = tuple(left.replicate_identity for left, _ in paired)
    with np.errstate(over="ignore", invalid="ignore"):
        differences = [
            float(np.subtract(cast("float", left.value), cast("float", right.value)))
            for left, right in paired
        ]
    failed = tuple(
        i for i, value in zip(ids, differences, strict=True) if not np.isfinite(value)
    )
    pair_panel = (
        PrecisionPanel(
            ids,
            None,
            None,
            None,
            "Nonrepresentable paired difference; no pairs dropped",
        )
        if failed
        else _panel(ids, differences, sampling_scheme)
    )
    interval = None
    interval_reason = (
        "Deterministic panel has no Monte Carlo interval"
        if sampling_scheme == "deterministic"
        else "Fewer than two successful pairs"
    )
    if failed:
        interval_reason = (
            "Nonrepresentable paired differences; no interval or dropped pairs"
        )
    elif len(paired) >= 2 and sampling_scheme != "deterministic":
        from trade_study import ResultsTable, paired_difference  # noqa: PLC0415 - optional native boundary

        table = ResultsTable(
            configs=[{"side": s} for s in ("a", "b") for _ in planned],
            scores=np.asarray(
                [
                    r.value if r.value is not None else np.nan
                    for rows in (a, b)
                    for r in rows
                ]
            ).reshape(-1, 1),
            observable_names=["declared_value"],
            metadata=[{"rep": i} for _ in range(2) for i in planned],
        )
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                native = paired_difference(
                    table,
                    {"side": "a"},
                    {"side": "b"},
                    "declared_value",
                    method=method,
                    confidence=confidence,
                    n_boot=bootstrap_count,
                    seed=seed,
                )
            _save_array(
                directory,
                "native-interval",
                np.asarray([native.mean, native.lower, native.upper], dtype=np.float64),
            )
            if directory is not None:
                _save_json(
                    directory / "native-summary.json", {"n_pairs": native.n_pairs}
                )
            _require_native_count(native.n_pairs, len(paired))
            if (
                all(np.isfinite(v) for v in (native.mean, native.lower, native.upper))
                and native.lower <= native.upper
            ):
                interval = (float(native.lower), float(native.upper))
                interval_reason = (
                    "Conditional paired interval; no precision certificate"
                )
            else:
                interval_reason = (
                    "Nonrepresentable native interval; all attempts retained"
                )
        except Exception as error:
            if directory is not None:
                _save_json(
                    directory / "fault.json",
                    {
                        "stage": "native_interval",
                        "type": type(error).__name__,
                        "message": str(error),
                    },
                )
            raise

    def counts(rows: tuple[IntegrationTrial, ...]) -> tuple[tuple[str, int], ...]:
        return tuple(
            (status, sum(r.status == status for r in rows))
            for status in ("estimated", "failed", "unreadable", "not_run")
        )

    result = PairedIntegrationAssessment(
        planned,
        a,
        b,
        estimand,
        value_kind,
        sampling_scheme,
        pairing_kind,
        independent_replication_identity,
        precision_requirement,
        cost_allocation_identity,
        receipt_identity,
        one_time_cost_a,
        one_time_cost_b,
        study_wall_seconds,
        side(a),
        side(b),
        pair_panel,
        counts(a),
        counts(b),
        _cost(one_time_cost_a, a),
        _cost(one_time_cost_b, b),
        len(paired) != len(planned),
        failed,
        interval,
        interval_reason,
        method,
        confidence,
        bootstrap_count,
        seed,
        runtime,
    )
    if directory is not None:
        _save_json(directory / "result.json", asdict(result))
    return result
