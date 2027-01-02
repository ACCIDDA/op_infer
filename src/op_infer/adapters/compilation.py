"""Measure JAX compilation apart from the work that needs it.

Compilation can take longer than a fit, and it can repeat for each dataset.
The NumPyro guide states which settings avoid that.
"""

from __future__ import annotations

import importlib
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator
    from types import ModuleType

__all__ = ["CompilationRecord", "record_compilation"]

_COMPILED = "/jax/core/compile/backend_compile_duration"
_CACHE_HIT = "/jax/compilation_cache/cache_hits"
_PROBE = "/op_infer/compilation_probe"

_lock = threading.RLock()
_active: list[CompilationRecord] = []
_heard: set[str] = set()


@dataclass(slots=True, eq=False)
class CompilationRecord:
    """Programs that JAX prepared within a ``record_compilation`` block.

    The values increase until the block ends.

    Attributes:
        programs: Compiled programs, including those read from the persistent cache.
        cached_programs: Programs read from the persistent cache.
        seconds: Time to compile programs or read them from the cache. Time in which
            JAX traces Python functions is not included. Programs that are compiled
            at the same time in several threads each add their full time.
    """

    programs: int = 0
    cached_programs: int = 0
    seconds: float = 0.0


def _on_event(event: str, **_: str | int) -> None:
    with _lock:
        if event == _PROBE:
            _heard.add("event")
        elif event == _CACHE_HIT:
            for record in _active:
                record.cached_programs += 1


def _on_duration(event: str, duration: float, **_: str | int) -> None:
    with _lock:
        if event == _PROBE:
            _heard.add("duration")
        elif event == _COMPILED:
            for record in _active:
                record.programs += 1
                record.seconds += duration


def _listen(monitoring: ModuleType) -> None:
    """Register each listener unless JAX still calls it.

    Old JAX versions cannot remove one listener, and any caller can remove all.
    """
    _heard.clear()
    monitoring.record_event(_PROBE)
    monitoring.record_event_duration_secs(_PROBE, 0.0)
    if "event" not in _heard:
        monitoring.register_event_listener(_on_event)
    if "duration" not in _heard:
        monitoring.register_event_duration_secs_listener(_on_duration)


@contextmanager
def record_compilation() -> Generator[CompilationRecord]:
    """Record the compilation that happens during a block.

    JAX reports compilation for the whole process, so the record includes programs
    that other threads compile during the block. Blocks can be nested. The function
    does not change JAX settings or results.

    Yields:
        The record, which is complete when the block ends.

    Raises:
        ImportError: JAX is not installed.

    Examples:
        >>> import jax  # doctest: +SKIP
        >>> with record_compilation() as first:  # doctest: +SKIP
        ...     double = jax.jit(lambda x: 2 * x)
        ...     _ = double(1.0)
        >>> with record_compilation() as second:  # doctest: +SKIP
        ...     _ = double(3.0)
        >>> first.programs > 0, second.programs  # doctest: +SKIP
        (True, 0)
    """
    try:
        monitoring = importlib.import_module("jax.monitoring")
    except ImportError as exc:
        msg = "Install op_infer[jax] to record JAX compilation"
        raise ImportError(msg) from exc
    record = CompilationRecord()
    with _lock:
        _listen(monitoring)
        _active.append(record)
    try:
        yield record
    finally:
        with _lock:
            _active[:] = [item for item in _active if item is not record]
