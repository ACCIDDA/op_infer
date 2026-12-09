"""Retain paired iid/RQMC evaluations, one failed attempt and measured costs."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import norm, qmc

from op_infer.integration import (
    ImportanceProposal,
    NumericalIntegrationError,
    evaluate_importance_nodes,
)
from op_infer.integration_study import (
    CostLedger,
    IntegrationTrial,
    assess_integration_pair,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray


def main(directory: Path) -> None:
    """Compare manufactured numerical settings on shared physical nodes per bank."""
    directory.mkdir(parents=True, exist_ok=False)
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (directory / "source.json").write_text(
        json.dumps(
            {
                "script_sha256": source_hash,
                "scope": "Analytic controls; no fitted or compiled solver",
            },
            indent=2,
        )
    )
    start = perf_counter()
    proposal = ImportanceProposal(
        "normalized-standard-normal",
        lambda rng, n: rng.normal(size=(n, 1)),
        lambda x: np.asarray(norm.logpdf(x[:, 0])),
    )
    shared_setup = perf_counter() - start
    for scheme in ("iid", "randomized_qmc"):
        left: list[IntegrationTrial] = []
        right: list[IntegrationTrial] = []
        ids = tuple(f"replicate-{i}" for i in range(8))
        for index, identity in enumerate(ids):
            start = perf_counter()
            if scheme == "iid":
                nodes = proposal.sample(np.random.default_rng(100 + index), 256)
            else:
                uniforms = qmc.Sobol(1, scramble=True, seed=200 + index).random_base2(8)
                nodes = norm.ppf(uniforms)
            bank_seconds = perf_counter() - start
            for side, offset in (("a", 0.0), ("b", 1e-4)):

                def target(
                    x: NDArray[np.float64],
                    *,
                    offset: float = offset,
                    side: str = side,
                    refuse: bool = index == 7,
                ) -> NDArray[np.float64]:
                    if side == "a" and refuse:
                        msg = "deliberate manufactured numerical refusal"
                        raise NumericalIntegrationError(msg)
                    return proposal.logpdf(x) + offset

                start = perf_counter()
                evaluated = evaluate_importance_nodes(
                    target,
                    (proposal,),
                    (1.0,),
                    nodes,
                    defensive_component=proposal.identity,
                    unit_id="manufactured-unit",
                    parameter_id="theta",
                    attempt_id=f"{scheme}-{identity}-{side}",
                    draw_identity=f"{scheme}-bank-{index}",
                    target_identity=f"analytic-target:{source_hash}:offset-{offset}",
                    proposal_identity=proposal.identity,
                    sampling_scheme=scheme,
                    replicate_identity=identity,
                    directory=directory / scheme / f"{identity}-{side}",
                )
                elapsed = perf_counter() - start
                value = (
                    float(np.exp(evaluated.summary.log_estimate))
                    if evaluated.summary.log_estimate is not None
                    else None
                )
                row = IntegrationTrial(
                    identity,
                    evaluated.summary.status,
                    value,
                    scheme,
                    proposal.identity,
                    "not-used:analytic-fixed-proposal",
                    f"{scheme}-bank-{index}",
                    evaluated.summary.draw_digest,
                    "identity-coordinate-map",
                    CostLedger(0.0, bank_seconds / 2, 0.0, elapsed),
                    f"{scheme}/{identity}-{side}/result.json",
                    evaluated.summary.reason,
                )
                (left if side == "a" else right).append(row)
        report = assess_integration_pair(
            ids,
            tuple(left),
            tuple(right),
            estimand="Mean raw integral estimate difference a-b",
            value_kind="integral",
            sampling_scheme=scheme,
            pairing_kind="physical_nodes",
            independent_replication_identity=f"independent whole {scheme} banks",
            precision_requirement="Consumer reader required; no automatic decision",
            cost_allocation_identity=(
                "Proposal setup: equal across sides/panels; "
                "bank setup: equal per pair; "
                "evaluation: artifacts and failures included"
            ),
            receipt_identity=f"{scheme}/assessment/result.json",
            one_time_cost_a=CostLedger(0.0, shared_setup / 4, 0.0, 0.0),
            one_time_cost_b=CostLedger(0.0, shared_setup / 4, 0.0, 0.0),
            directory=directory / scheme / "assessment",
        )
        if (
            report.status_counts_a
            != (("estimated", 7), ("failed", 1), ("unreadable", 0), ("not_run", 0))
            or not report.conditional_on_retained_pairs
        ):
            msg = "Manufactured failure denominator changed"
            raise RuntimeError(msg)
        if (
            report.paired_panel.mean is None
            or abs(report.paired_panel.mean - (1 - np.exp(1e-4))) > 1e-12
        ):
            msg = "Independent constant paired-difference reference failed"
            raise RuntimeError(msg)
        (directory / f"{scheme}-summary.json").write_text(
            json.dumps(asdict(report), indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    main(parser.parse_args().directory)
