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

__all__ = ["CompilationRecord", "record_compilation"]

_COMPILED = "/jax/core/compile/backend_compile_duration"
_CACHE_HIT = "/jax/compilation_cache/cache_hits"

_lock = threading.RLock()
_active: list[CompilationRecord] = []
_registered: list[object] = []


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
        if event == _CACHE_HIT:
            for record in _active:
                record.cached_programs += 1


def _on_duration(event: str, duration: float, **_: str | int) -> None:
    with _lock:
        if event == _COMPILED:
            for record in _active:
                record.programs += 1
                record.seconds += duration


def _listen() -> None:
    """Register the listeners once, and again if JAX no longer has them.

    Any caller can remove all listeners of JAX. Only private functions tell.
    """
    monitoring = importlib.import_module("jax.monitoring")
    try:
        private = importlib.import_module("jax._src.monitoring")
        events = private.get_event_listeners()
        durations = private.get_event_duration_listeners()
    except (AttributeError, ImportError):  # The functions are not in this version.
        events, durations = _registered, _registered
    if _on_event not in events:
        monitoring.register_event_listener(_on_event)
    if _on_duration not in durations:
        monitoring.register_event_duration_secs_listener(_on_duration)
    _registered[:] = [_on_event, _on_duration]


@contextmanager
def record_compilation() -> Generator[CompilationRecord]:
    """Record the compilation that happens during a block.

    JAX reports compilation for the whole process, so the record includes programs
    that other threads compile during the block; a block that ends while another
    thread reads the cache can count the read without the program. Blocks can be
    nested. The function does not change JAX settings or results.

    The counts use the names of JAX events. They are tested with the oldest supported
    and the current JAX; a version that renames an event would give zero. They also
    stop if other code removes all listeners of JAX during the block.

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
        importlib.import_module("jax.monitoring")
    except ImportError as exc:
        msg = "Install op_infer[jax] to record JAX compilation"
        raise ImportError(msg) from exc
    record = CompilationRecord()
    with _lock:
        _listen()
        _active.append(record)
    try:
        yield record
    finally:
        with _lock:
            _active[:] = [item for item in _active if item is not record]
