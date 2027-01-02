"""Fresh-process native fits whose JAX configuration must precede JAX startup.

``tests/test_numpyro_nuts.py`` runs this module with ``python -m`` after setting
``XLA_FLAGS`` itself; the adapter never sets device counts. Backend imports stay
inside the functions so doctest collection does not need optional extras.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from op_infer.adapters.numpyro import NutsResult, NutsSettings

_DATA = ((0.5, 1.5, 1.0, 2.0), (0.1, 0.2, 0.3, 0.4))


def _fit(config: NutsSettings, data: tuple[float, ...] = _DATA[0]) -> NutsResult:
    xp = importlib.import_module("jax.numpy")
    adapter = importlib.import_module("op_infer.adapters.numpyro")
    fixtures = importlib.import_module("tests.test_numpyro_settings")
    model = importlib.import_module("tests.test_numpyro_nuts").normal_model
    return adapter.fit_nuts(  # type: ignore[no-any-return]
        model,
        settings=config,
        provenance=fixtures.fit_provenance(
            config, versions=adapter.numpyro_backend_versions()
        ),
        model_args=(xp.asarray(data),),
    )


def _identical(first: NutsResult, second: NutsResult) -> bool:
    np = importlib.import_module("numpy")
    pairs = zip(
        (*first.posterior.draws, *first.posterior.sample_stats),
        (*second.posterior.draws, *second.posterior.sample_stats),
        strict=True,
    )
    return all(np.array_equal(a.values, b.values) for a, b in pairs)


def parallel() -> dict[str, object]:
    """Fit the analytic fixture with parallel chains and compare sequential draws."""
    jax = importlib.import_module("jax")
    np = importlib.import_module("numpy")
    fixtures = importlib.import_module("tests.test_numpyro_settings")
    sequential = _fit(fixtures.settings())
    config = fixtures.settings(chain_method="parallel")
    native = _fit(config)
    collected = _fit(config.model_copy(update={"collect_warmup": True}))
    warmup = collected.warmup
    draws = np.asarray(native.posterior.draws[0].values)
    return {
        "devices": jax.local_device_count(),
        "shape": list(draws.shape),
        "mean": float(np.mean(draws)),
        "variance": float(np.var(draws)),
        "identical_to_sequential": _identical(native, sequential),
        "collection_preserves_draws": _identical(native, collected),
        "warmup_shapes": sorted(
            {tuple(item.values.shape) for item in warmup.sample_stats}
        )
        if warmup
        else None,
        "phase_seconds_positive": bool(
            warmup
            and warmup.initialization_warmup_seconds > 0
            and (warmup.sampling_seconds or 0) > 0
        ),
    }


def compile_cache(directory: Path) -> dict[str, object]:
    """Count persistent-cache programs added by a second same-shape dataset."""
    directory.mkdir(parents=True)
    jax = importlib.import_module("jax")
    jax.config.update("jax_compilation_cache_dir", str(directory))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    fixtures = importlib.import_module("tests.test_numpyro_settings")
    first, added = {}, {}
    for jit in (True, False):
        config = fixtures.settings(num_warmup=20, num_samples=16, jit_model_args=jit)
        before = len(list(directory.iterdir()))
        _fit(config, _DATA[0])
        first[str(jit).lower()] = len(list(directory.iterdir())) - before
        before = len(list(directory.iterdir()))
        _fit(config, _DATA[1])
        added[str(jit).lower()] = len(list(directory.iterdir())) - before
    return {"programs_added_by_first_data": first, "programs_added_by_new_data": added}


def guide(directory: Path) -> dict[str, object]:
    """Run the guide block that fits several datasets of one shape."""
    text = (Path(__file__).resolve().parents[1] / "docs/numpyro.md").read_text()
    blocks = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    (block,) = (item for item in blocks if "record_compilation" in item)
    np = importlib.import_module("numpy")
    adapter = importlib.import_module("op_infer.adapters.numpyro")
    fixtures = importlib.import_module("tests.test_numpyro_settings")
    os.chdir(directory)
    namespace: dict[str, Any] = {
        "datasets": [np.asarray(data) for data in (*_DATA, _DATA[0])],
        "model": importlib.import_module("tests.test_numpyro_nuts").normal_model,
        "provenance_for": lambda settings: fixtures.fit_provenance(
            settings, versions=adapter.numpyro_backend_versions()
        ),
    }
    exec(compile(block, "docs/numpyro.md", "exec"), namespace)  # noqa: S102
    return {
        "new_programs": namespace["new_programs"],
        "programs": [item.programs for item in namespace["compilations"]],
        "seconds": [item.seconds for item in namespace["compilations"]],
        "means": [
            float(fit.posterior.draws[0].values.mean()) for fit in namespace["fits"]
        ],
    }


def main(argv: list[str]) -> None:
    """Print one JSON result for the requested fresh-process check."""
    if argv[0] == "parallel":
        result = parallel()
    else:
        result = {"compile-cache": compile_cache, "guide": guide}[argv[0]](
            Path(argv[1])
        )
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
