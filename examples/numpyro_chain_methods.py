"""Exploratory CPU wall time and peak RSS for the three NUTS chain methods.

Each fit runs in a fresh process with the same caller-set host device count, so
parallel chains are available and every method sees the same XLA configuration.
Results are descriptive for one host; they are not a performance guarantee.
Every worker first checks the analytic Normal-location posterior moments.
Peak RSS reads ``ru_maxrss`` as KiB, which holds on Linux only. The record
keeps the source commit, a dirty-tree flag and this script's SHA-256.

Run ``uv run --no-sync python examples/numpyro_chain_methods.py`` after
installing the ``numpyro`` extra. Pass ``--output PATH`` to keep the JSON record.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

METHODS = ("sequential", "vectorized", "parallel")
CHAINS = 4


def worker(method: str, observations: int) -> dict[str, Any]:
    """Fit once in this process and return timings, peak RSS and moments."""
    started = time.perf_counter()
    jax = importlib.import_module("jax")
    xp = importlib.import_module("jax.numpy")
    numpyro = importlib.import_module("numpyro")
    dist = importlib.import_module("numpyro.distributions")
    adapter = importlib.import_module("op_infer.adapters.numpyro")
    posterior = importlib.import_module("op_infer.posterior")
    rng = importlib.import_module("op_infer.rng")

    def model(data: Any) -> None:  # noqa: ANN401 -- native JAX array input
        theta = numpyro.sample("theta", dist.Normal(0.0, 1.0))
        with numpyro.plate("observation", data.shape[0]):
            numpyro.sample("measurement", dist.Normal(theta, 1.0), obs=data)

    if observations == 4:
        values = np.asarray([0.5, 1.5, 1.0, 2.0])
    else:
        values = np.random.default_rng(2026).normal(1.0, 1.0, observations)
    config = adapter.NutsSettings(
        key=rng.RandomKey(seed=2026, stream="chain_method_benchmark"),
        sites=(adapter.SiteLayout(name="theta"),),
        num_warmup=500,
        num_samples=2000,
        num_chains=CHAINS,
        chain_method=method,
        collect_warmup=True,
    )
    identity = posterior.ArtifactReference.from_bytes(
        b"exploratory chain-method benchmark", kind="benchmark-v1"
    )
    target = posterior.LikelihoodTargetReference(
        kind="analytic",
        intended=identity,
        evaluated=identity,
        qualification=posterior.Qualification(
            status="unqualified",
            scope=identity,
            reason="Exploratory timing fixture",
            evidence=(),
        ),
    )
    provenance = posterior.Provenance(
        schema_version=1,
        prior=identity,
        design=identity,
        simulator=identity,
        target=target,
        numerical=None,
        estimator_stage="benchmark",
        estimator_settings=config.reference,
        backend_versions=adapter.numpyro_backend_versions(),
        commit=identity,
    )
    imported = time.perf_counter()
    result = adapter.fit_nuts(
        model,
        settings=config,
        provenance=provenance,
        model_args=(xp.asarray(values),),
    )
    fitted = time.perf_counter()
    draws = np.asarray(result.posterior.draws[0].values)
    mean = float(values.sum() / (values.size + 1))
    variance = 1.0 / (values.size + 1)
    if abs(float(draws.mean()) - mean) > 0.1 * np.sqrt(variance):
        msg = "Posterior mean differs from the analytic reference"
        raise RuntimeError(msg)
    if abs(float(draws.var()) / variance - 1.0) > 0.2:
        msg = "Posterior variance differs from the analytic reference"
        raise RuntimeError(msg)
    warmup = result.warmup
    return {
        "method": method,
        "observations": observations,
        "devices": jax.local_device_count(),
        "import_seconds": imported - started,
        "fit_seconds": fitted - imported,
        "initialization_warmup_seconds": warmup.initialization_warmup_seconds
        if warmup
        else None,
        "sampling_seconds": warmup.sampling_seconds if warmup else None,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "reference_settings_digest": config.reference.digest,
    }


def _cpu_model() -> str:
    """Read the Linux CPU model when available; otherwise the platform label."""
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor()


def _source() -> dict[str, Any]:
    """Identify the checkout and this script; git fields are None outside git."""
    script = Path(__file__).resolve()

    def git(*args: str) -> str | None:
        try:
            completed = subprocess.run(  # noqa: S603 -- fixed git arguments
                ["git", *args],  # noqa: S607 -- git resolved from PATH
                cwd=script.parent,
                capture_output=True,
                text=True,
                check=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return completed.stdout.strip()

    status = git("status", "--porcelain")
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": None if status is None else bool(status),
        "script": "examples/numpyro_chain_methods.py",
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
    }


def run(repeats: int, sizes: tuple[int, ...]) -> dict[str, Any]:
    """Run each method/size in fresh processes with alternating method order."""
    flags = os.environ.get("XLA_FLAGS", "")
    env = {
        **{k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"},
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": f"{flags} --xla_force_host_platform_device_count={CHAINS}".strip(),
    }
    source = _source()
    load_before = os.getloadavg()
    rows = []
    for repeat in range(repeats):
        order = METHODS if repeat % 2 == 0 else tuple(reversed(METHODS))
        for size in sizes:
            for method in order:
                completed = subprocess.run(  # noqa: S603 -- this script, fixed args
                    [sys.executable, __file__, "--worker", method, str(size)],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                rows.append(json.loads(completed.stdout.splitlines()[-1]))
    summary = [
        {
            "method": method,
            "observations": size,
            "median_fit_seconds": statistics.median(
                row["fit_seconds"] for row in selected
            ),
            "median_sampling_seconds": statistics.median(
                row["sampling_seconds"] for row in selected
            ),
            "median_peak_rss_mib": statistics.median(
                row["peak_rss_mib"] for row in selected
            ),
        }
        for size in sizes
        for method in METHODS
        if (
            selected := [
                row
                for row in rows
                if row["method"] == method and row["observations"] == size
            ]
        )
    ]
    return {
        "source": source,
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
            "nice": os.nice(0),
            "cpu_model": _cpu_model(),
            "logical_cpus": os.cpu_count(),
            "load_average_before": load_before,
            "load_average_after": os.getloadavg(),
            "xla_flags": env["XLA_FLAGS"],
            "versions": {name: version(name) for name in ("jax", "jaxlib", "numpyro")},
        },
        "chains": CHAINS,
        "repeats": repeats,
        "summary": summary,
        "runs": rows,
    }


def main() -> None:
    """Parse arguments and dispatch to the orchestrator or one worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=2, metavar=("METHOD", "OBSERVATIONS"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 10_000])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        method, size = args.worker
        sys.stdout.write(json.dumps(worker(method, int(size))) + "\n")
        return
    record = run(args.repeats, tuple(args.sizes))
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text)
    sys.stdout.write(json.dumps(record["summary"], indent=2) + "\n")


if __name__ == "__main__":
    main()
