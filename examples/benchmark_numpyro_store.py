"""One fixed fresh-process memory case; fourteen cases form the full denominator.

Full-batch controls use the same collector/publication path with chunk=total.
This is a descriptive finite experiment, without a speedup or global RSS bound.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import itertools
import json
import os
import platform
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any
from unittest.mock import patch

from op_infer.adapters.posterior_store import PosteriorStore

# Pinned native instrumentation has backend-defined state types.
# ruff: noqa: ANN401, SLF001

controls = importlib.import_module("examples.qualify_numpyro_store")


def _cases() -> list[dict[str, Any]]:
    values = [
        {"kind": "fixed-chunk", "total": total, "chunk": chunk, "seed": seed}
        for total, chunk, seed in itertools.product(
            (512, 4096), (32, 128), (14, 71, 113)
        )
    ] + [
        {
            "kind": "one-full-batch-same-collector",
            "total": total,
            "chunk": total,
            "seed": 14,
        }
        for total in (512, 4096)
    ]
    return [{"worker_id": index, **value} for index, value in enumerate(values)]


def _status() -> dict[str, int]:
    values = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in {"VmRSS", "VmHWM", "Threads"}:
            values[key] = int(value.split()[0])
    group = Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1]
    root = Path("/sys/fs/cgroup") / group.lstrip("/")
    for name in ("memory.current", "memory.peak"):
        values[name] = int((root / name).read_text())
    return values


def run(output: Path, worker_id: int, dispatch: str = "compiled") -> dict[str, Any]:
    """Run exactly one predetermined correlated-Normal native execution route."""
    if dispatch == "native_host" and worker_id not in (0, 3, 6, 9):
        msg = "Native host memory controls permit only fixed seed14 IDs0/3/6/9"
        raise ValueError(msg)
    case = _cases()[worker_id]
    settings, args, kwargs, provenance = controls._case(
        "correlated", 2, total=case["total"], warmup=256, seed=case["seed"]
    )
    plan = controls._plan(
        settings, args, kwargs, provenance, case["chunk"], dispatch=dispatch
    )
    controls._json(output / "plan.json", json.loads(plan.model_dump_json()))
    # Refuse resources/filesystems through the reviewed external worker as well.
    with PosteriorStore(output / "filesystem-preflight", plan):
        pass
    jax = importlib.import_module("jax")
    summary = {
        "inspections": 0,
        "maximum_native_sample_elements": 0,
        "maximum_native_sample_bytes": 0,
        "minimum_threads": 2**31,
        "maximum_threads": 0,
        "maximum_observed_rss_kib": 0,
    }
    original = controls._cache_identity

    def inspected(native: Any) -> Any:
        state = _status()
        summary["inspections"] += 1
        summary["minimum_threads"] = min(summary["minimum_threads"], state["Threads"])
        summary["maximum_threads"] = max(summary["maximum_threads"], state["Threads"])
        summary["maximum_observed_rss_kib"] = max(
            summary["maximum_observed_rss_kib"], state["VmRSS"]
        )
        arrays = jax.tree_util.tree_leaves(
            (native._states_flat, native._states_grouped)
        )
        summary["maximum_native_sample_elements"] = max(
            summary["maximum_native_sample_elements"], sum(item.size for item in arrays)
        )
        summary["maximum_native_sample_bytes"] = max(
            summary["maximum_native_sample_bytes"], sum(item.nbytes for item in arrays)
        )
        return original(native)

    started = time.perf_counter()
    with jax.enable_x64(), patch.object(controls, "_cache_identity", inspected):
        result, common, final, observations = controls._bounded(
            output, settings, args, kwargs, plan, dispatch=dispatch
        )
    del common, final
    # Six native sample arrays: two-component theta plus five scalar statistics.
    expected_elements = 2 * case["chunk"] * (2 + 5)
    checks = {
        "complete": result.draws_per_chain == case["total"],
        "shards": result.shards == case["total"] // case["chunk"],
        "fixed_collection_shape": all(
            item["chunk"] == case["chunk"] for item in observations
        ),
        "native_visible_buffer_elements": summary["maximum_native_sample_elements"]
        == expected_elements,
        "native_visible_buffer_bytes": summary["maximum_native_sample_bytes"]
        == 2 * case["chunk"] * 49,
        "inspection_denominator": summary["inspections"] == 1 + result.shards,
    }
    return {
        "case": case,
        "planned_workers": 4 if dispatch == "native_host" else 14,
        "dispatch": dispatch,
        "native_routes": 1,
        "warmup_per_chain": 256,
        "chains": 2,
        "checks": checks,
        "passed": all(checks.values()),
        "measurements": summary,
        "wall_seconds": time.perf_counter() - started,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "final_process_status": _status(),
        "timing_scope": (
            "collector phase timings in result.json; observer inspections/state "
            "serialization within native call timing; outer time includes "
            "instrumentation and verified completion"
        ),
        "interpretation": (
            "descriptive; full-batch controls intentionally scale with total; "
            "fixed-chunk sample-buffer acceptance only; no global JAX/RSS "
            "bound, speedup or adequacy"
        ),
    }


def main() -> None:
    """Require one valid registry ID and a fresh evidence directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--dispatch", choices=("compiled", "native_host"), default="compiled"
    )
    parser.add_argument("worker_id", type=int, choices=range(14))
    options = parser.parse_args()
    options.output.mkdir(mode=0o700, parents=False, exist_ok=False)
    try:
        controls_file = controls.__file__
        if controls_file is None:
            msg = "Qualification controls source file is unavailable"
            raise RuntimeError(msg)  # noqa: TRY301 -- retain pre-fit identity failure
        controls._json(
            options.output / "execution.json",
            {
                "command": sys.argv,
                "python": platform.python_version(),
                "case": _cases()[options.worker_id],
                "planned_workers": [
                    case
                    for case in _cases()
                    if options.dispatch == "compiled"
                    or case["worker_id"] in (0, 3, 6, 9)
                ],
                "dispatch": options.dispatch,
                "source_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "controls_source_sha256": hashlib.sha256(
                    Path(controls_file).read_bytes()
                ).hexdigest(),
                "versions": {
                    name: importlib.metadata.version(name)
                    for name in (
                        "jax",
                        "jaxlib",
                        "numpyro",
                        "numpy",
                        "arviz-base",
                        "netCDF4",
                        "tqdm",
                    )
                },
                "progress_environment": {
                    key: {"present": key in os.environ, "value": os.environ.get(key)}
                    for key in ("TQDM_DISABLE", "CI", "PYTEST_XDIST_WORKER")
                },
                "affinity": sorted(os.sched_getaffinity(0)),
                "initial_status": _status(),
            },
        )
        result = run(options.output, options.worker_id, options.dispatch)
        controls._json(options.output / "benchmark.json", result)
    except Exception as error:
        controls._json(
            options.output / "failed.json",
            {
                "passed": False,
                "worker_id": options.worker_id,
                "planned_workers": 4 if options.dispatch == "native_host" else 14,
                "dispatch": options.dispatch,
                "error": repr(error),
                "traceback": traceback.format_exc(),
            },
        )
        raise
    if not result["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
