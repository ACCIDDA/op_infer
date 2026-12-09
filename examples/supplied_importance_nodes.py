"""Retained common-node evaluations with independent analytic mixture checks."""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

from op_infer.integration import ImportanceProposal, evaluate_importance_nodes


def main(directory: Path) -> None:
    """Compare numerical targets on exactly the same manufactured physical nodes."""
    nodes = np.array([[-3.0], [-0.5], [0.5], [3.0]])
    proposal = ImportanceProposal(
        "normalized-full-space-normal",
        lambda rng, n: rng.normal(size=(n, 1)),
        lambda x: np.asarray(norm.logpdf(x[:, 0])),
    )
    outputs = []
    for index, offset in enumerate((0.0, 1e-4)):
        result = evaluate_importance_nodes(
            lambda x, offset=offset: np.where(  # type: ignore[misc]
                abs(x[:, 0]) <= 1, proposal.logpdf(x) + offset, -np.inf
            ),
            (proposal,),
            (1.0,),
            nodes,
            defensive_component=proposal.identity,
            unit_id="manufactured-unit",
            parameter_id="theta-reference",
            attempt_id=f"numerical-setting-{index}",
            draw_identity="common-physical-nodes",
            target_identity=f"boxed-normal-offset-{offset}",
            proposal_identity="normal-v1",
            sampling_scheme="deterministic",
            replicate_identity="deterministic-bank-0",
            directory=directory / f"attempt-{index}",
        )
        if result.summary.draw_count != 4 or result.summary.zero_weight_count != 2:
            msg = "Planned/zero counts changed"
            raise RuntimeError(msg)
        if result.summary.log_estimate is None:
            msg = "Manufactured evaluation did not yield an estimate"
            raise RuntimeError(msg)
        np.testing.assert_allclose(
            result.summary.log_estimate,
            logsumexp([-np.inf, offset, offset, -np.inf]) - np.log(4),
        )
        np.testing.assert_array_equal(
            np.load(directory / f"attempt-{index}/nodes.npy"), nodes
        )
        outputs.append(result)
    if outputs[0].summary.draw_digest != outputs[1].summary.draw_digest:
        msg = "Common physical nodes changed"
        raise RuntimeError(msg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    main(parser.parse_args().directory)
