"""Opt-in exact-version native checkpoint continuation for #8 and #140.

NumPyro owns every initialization, adaptation and transition. This separate
adapter couples bounded posterior chunks with full numeric native checkpoints.
No callable or native object is serialized, and no sampler update is implemented.
"""

from __future__ import annotations

import hashlib
import importlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from op_infer.adapters import _numpyro_state as codec
from op_infer.adapters import numpyro as fitting
from op_infer.adapters import numpyro_store as bounded
from op_infer.adapters import resumable_store as storage
from op_infer.adapters.rng import jax_key

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from op_infer.adapters.numpyro import NutsSettings
    from op_infer.adapters.posterior_store import StoreReference
    from op_infer.adapters.resumable_store import ResumableStorePlan
    from op_infer.posterior import ArtifactReference

# Reuse only already qualified native lifecycle/ownership helpers.
# ruff: noqa: SLF001

__all__ = [
    "ResumableNutsResult",
    "fit_nuts_resumable",
    "numpyro_resumable_reference",
    "numpyro_state_codec_reference",
]

_SOURCES = {
    "numpyro.infer.hmc_util": (
        "090e7c005db825abaf8eee72eb1a479da989903644603f1deb77af03d4c2622b"
    ),
    "jax._src.lax.lax": (
        "1147852ed0e12400edc7d073d80cee2e8a6bec3069624cdbf07b6392679ee605"
    ),
}


def _source_digest(module: str) -> str:
    source = importlib.import_module(module).__file__
    if source is None:
        msg = "Qualified native continuation requires readable source files"
        raise ValueError(msg)
    return hashlib.sha256(Path(source).read_bytes()).hexdigest()


def _runtime() -> None:
    bounded._runtime()
    for module, expected in _SOURCES.items():
        source = importlib.import_module(module).__file__
        if (
            source is None
            or hashlib.sha256(Path(source).read_bytes()).hexdigest() != expected
        ):
            msg = f"Native continuation refuses changed qualified source: {module}"
            raise NotImplementedError(msg)


def numpyro_state_codec_reference() -> ArtifactReference:
    """Identify exact allowlisted native classes, key and weak-type reconstruction."""
    _runtime()
    return bounded._reference(
        {
            "schema_version": 1,
            "codec_source": hashlib.sha256(
                Path(codec.__file__).read_bytes()
            ).hexdigest(),
            "native_sources": {**bounded._NATIVE_SOURCES, **_SOURCES},
            "versions": bounded._VERSIONS,
            "hmc_fields": codec._HMC_FIELDS,
            "adapt_fields": codec._ADAPT_FIELDS,
            "weak_type": (
                "source-pinned same-dtype conversion; synchronized exact readback"
            ),
            "numeric": (
                "lossless bounded compressed NPZ; no Python numeric state conversion"
            ),
            "keys": codec._KEYS,
        },
        "numpyro-state-codec-v1",
    )


def numpyro_resumable_reference() -> ArtifactReference:
    """Identify separate native-host restart policy and all reused source helpers."""
    _runtime()
    return bounded._reference(
        {
            "schema_version": 1,
            "mode": "numpyro-resumable-native-host-cpu-v1",
            "sources": {
                name: _source_digest(module)
                for name, module in (
                    ("collector", __name__),
                    ("store", storage.__name__),
                    ("bounded_helpers", bounded.__name__),
                    ("ordinary", fitting.__name__),
                )
            },
            "codec": numpyro_state_codec_reference().model_dump(mode="json"),
            "versions": bounded._VERSIONS,
            "native_sources": {**bounded._NATIVE_SOURCES, **_SOURCES},
            "dispatch": "effective native progress_bar=True, sequential chains",
            "original_warmup": "preserved in fresh MCMC; never re-adapt after baseline",
            "state": (
                "full original i, adaptation, z and typed rng; "
                "native callable initialization may execute model"
            ),
            "publication": "baseline then atomic coupled state/posterior generations",
            "diagnostics": "not_assessed",
            "default_prng": "threefry2x32",
        },
        "numpyro-resumable-host-collection-v1",
    )


@dataclass(frozen=True)
class ResumableNutsResult:
    """Verified complete coverage and attempt-local native collection accounting.

    Attributes:
        store: Externally retainable schema2 plan/completion identities.
        shards: Complete committed generation count across all attempts.
        draws_per_chain: Complete planned retained coverage per chain.
        resumed_from_draw: Verified committed prefix at this attempt's opening.
        warmup_performed: Whether this attempt ran warmup before a new baseline.
        divergences_per_chain: Counts recomputed from all committed retained shards.
        nonfinite_values: Nonfinite posterior elements across committed shards.
        nonfinite_statistics: Nonfinite native-statistic elements across shards.
        initialization_warmup_seconds: Constructor/initialization/warmup this attempt.
        sampling_seconds: Native runs; first resumed run includes callable setup.
        host_copy_seconds: Bounded posterior host copies in this attempt.
        publication_seconds: Checkpoint/shard verification, commits and completion.
        diagnostics: No automatic whole-chain ESS or R-hat assessment.
        adequacy_status: Completion does not establish posterior adequacy.
    """

    store: StoreReference
    shards: int
    draws_per_chain: int
    resumed_from_draw: int
    warmup_performed: bool
    divergences_per_chain: tuple[int, ...]
    nonfinite_values: int
    nonfinite_statistics: int
    initialization_warmup_seconds: float
    sampling_seconds: float
    host_copy_seconds: float
    publication_seconds: float
    diagnostics: Literal["not_assessed"] = "not_assessed"
    adequacy_status: Literal["not_assessed"] = "not_assessed"


def fit_nuts_resumable(  # noqa: PLR0913, PLR0915 -- explicit opt-in native lifecycle
    model: Callable[..., object],
    *,
    settings: NutsSettings,
    plan: ResumableStorePlan,
    root: str | Path,
    model_args: tuple[object, ...] = (),
    model_kwargs: Mapping[str, object] | None = None,
) -> ResumableNutsResult:
    """Complete or continue a bounded exact-version native NUTS store.

    A committed baseline prevents further warmup/adaptation transitions. Resume
    constructs fresh native callables with original warmup settings and restores
    the full native state and its own key. Native callable setup may evaluate the
    trusted model; this overhead is not an adaptation transition. A verified
    completed store returns before constructing MCMC or executing the model.

    The caller enables CPU float64 and provides independently expected versions,
    inputs, layout, implementation and codec identities. Unsupported versions,
    runtime, missing committed state or disabled native host dispatch fail closed.
    There is no automatic retry, migration, filtering or adequacy assessment.
    """
    settings = fitting.NutsSettings.model_validate(settings)
    plan = storage.ResumableStorePlan.model_validate(plan)
    if not callable(model):
        msg = "Supply a trusted native NumPyro model callable"
        raise TypeError(msg)
    _runtime()
    if (
        plan.codec != numpyro_state_codec_reference()
        or plan.posterior.collection.implementation != numpyro_resumable_reference()
        or plan.warmup != settings.num_warmup
    ):
        msg = "Native continuation codec, implementation or warmup identity differs"
        raise ValueError(msg)
    args, kwargs, arguments = bounded._arguments(model_args, model_kwargs)
    # Reuse the complete existing binding checks after separately verifying the
    # new collector identity. The shadow record is never persisted or returned.
    shadow = plan.posterior.model_copy(
        update={
            "collection": plan.posterior.collection.model_copy(
                update={"implementation": bounded.numpyro_host_collection_reference()}
            )
        }
    )
    bounded._binding(settings, shadow, arguments, "native_host")
    jax, infer = (
        importlib.import_module("jax"),
        importlib.import_module("numpyro.infer"),
    )
    fitting._check_runtime(jax, settings)
    if str(jax.config.jax_default_prng_impl) != "threefry2x32":
        msg = "Native continuation requires the qualified threefry2x32 default"
        raise ValueError(msg)
    setup = sampling = copying = publication = 0.0
    performed_warmup = False
    with storage._ResumableStore(root, plan) as store:
        resumed = store.committed_draws
        if not store.completed and store.committed_draws < settings.num_samples:
            started = time.perf_counter()
            state = store.restore_state() if store.baseline is not None else None
            kernel = infer.NUTS(
                model,
                target_accept_prob=settings.target_accept_prob,
                max_tree_depth=settings.max_tree_depth,
                dense_mass=settings.dense_mass,
                init_strategy=fitting._init_strategy(infer, settings),
            )
            native = infer.MCMC(
                kernel,
                num_warmup=settings.num_warmup,
                num_samples=min(
                    plan.posterior.collection.chunk_size, settings.num_samples - resumed
                )
                if resumed < settings.num_samples
                else 1,
                num_chains=settings.num_chains,
                chain_method="sequential",
                thinning=1,
                progress_bar=True,
                jit_model_args=settings.jit_model_args,
            )
            bounded._preflight(native, kernel)
            if native.progress_bar is not True:
                msg = (
                    "Native host dispatch was disabled; "
                    "check CI/PYTEST_XDIST_WORKER overrides"
                )
                raise RuntimeError(msg)
            extra = fitting._extra_fields(settings)
            if state is None:
                if isinstance(settings.initialization, fitting.ValueInitialization):
                    fitting._check_latent_values(model, settings, args, kwargs)
                native.warmup(
                    jax_key(settings.key),
                    *args,
                    extra_fields=extra,
                    collect_warmup=False,
                    **kwargs,
                )
                jax.block_until_ready(
                    (native.last_state, native._states_flat, native._states_grouped)
                )
                jax.effects_barrier()
                performed_warmup = True
                bounded._release(native)
                setup += time.perf_counter() - started
                started = time.perf_counter()
                store.publish_baseline(native.post_warmup_state)
                publication += time.perf_counter() - started
            else:
                native.post_warmup_state = state
                del state
                setup += time.perf_counter() - started
            start = store.committed_draws
            first_resumed_run = not performed_warmup
            while start < settings.num_samples:
                count = min(
                    plan.posterior.collection.chunk_size, settings.num_samples - start
                )
                native.num_samples = count
                started = time.perf_counter()
                if first_resumed_run:
                    native.run(
                        native.post_warmup_state.rng_key,
                        *args,
                        extra_fields=extra,
                        init_params=native.post_warmup_state.z,
                        **kwargs,
                    )
                    first_resumed_run = False
                else:
                    native.run(
                        native.post_warmup_state.rng_key,
                        *args,
                        extra_fields=extra,
                        **kwargs,
                    )
                jax.block_until_ready(
                    (native.last_state, native._states_flat, native._states_grouped)
                )
                jax.effects_barrier()
                sampling += time.perf_counter() - started
                started = time.perf_counter()
                posterior = bounded._copy_batch(
                    native, settings, plan.posterior, start, count
                )
                copying += time.perf_counter() - started
                started = time.perf_counter()
                store.append(posterior, native.last_state)
                publication += time.perf_counter() - started
                native.post_warmup_state = native.last_state
                del posterior
                bounded._release(native)
                start += count
            del native
        started = time.perf_counter()
        reference = store.complete()
        publication += time.perf_counter() - started
        return ResumableNutsResult(
            reference,
            store.generation,
            settings.num_samples,
            resumed,
            performed_warmup,
            store.counters.divergences,
            sum(sum(c.per_chain) for c in store.counters.values),
            sum(sum(c.per_chain) for c in store.counters.statistics),
            setup,
            sampling,
            copying,
            publication,
        )
