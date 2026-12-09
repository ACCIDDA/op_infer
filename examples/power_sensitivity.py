"""Retain native power weights and exact Gaussian tilted-posterior references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from op_infer.adapters.sensitivity import power_scaling_sensitivity
from op_infer.posterior import ArtifactReference


def main() -> None:
    """Read a fixed quantile bank; keep inputs before invoking native diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    draws = norm.ppf((np.arange(100000) + 0.5) / 100000, loc=1.6, scale=np.sqrt(0.2))
    np.random.default_rng(734).shuffle(draws)
    values = draws.reshape(2, -1)
    checks = []
    for component in ("prior", "likelihood"):
        factor = (
            norm.logpdf(values)
            if component == "prior"
            else norm.logpdf(2.0, loc=values, scale=0.5)
        )
        np.savez(
            directory / f"{component}-inputs.npz", quantity=values, log_component=factor
        )
        definition = ArtifactReference.from_bytes(
            (
                "theta Lebesgue; N(0,1) prior; N(theta,.5) likelihood at y=2; "
                + component
            ).encode(),
            kind="power-example-v1",
        )
        result = power_scaling_sensitivity(
            values, factor, definition=definition, alphas=(0.8, 1.2)
        )
        (directory / f"{component}-record.json").write_text(
            result.record.model_dump_json(indent=2)
        )
        np.savez(
            directory / f"{component}-weights.npz",
            lower=result.lower_weights,
            upper=result.upper_weights,
        )
        for alpha, weights in zip((0.8, 1.2), result[:2], strict=True):
            precision = alpha + 4 if component == "prior" else 1 + 4 * alpha
            mean = 8 / precision if component == "prior" else 8 * alpha / precision
            variance = 1 / precision
            actual_mean = float(np.sum(values * weights))
            actual_variance = float(np.sum(weights * (values - actual_mean) ** 2))
            checks.append(
                {
                    "component": component,
                    "alpha": alpha,
                    "reference_mean": mean,
                    "reference_variance": variance,
                    "weighted_mean": actual_mean,
                    "weighted_variance": actual_variance,
                    "passed": abs(actual_mean - mean) < 1e-3
                    and abs(actual_variance - variance) < 1e-3,
                }
            )
    (directory / "checks.json").write_text(json.dumps(checks, indent=2))
    if not all(check["passed"] for check in checks):
        msg = "A fixed Gaussian power-posterior reference failed"
        raise RuntimeError(msg)


if __name__ == "__main__":
    main()
