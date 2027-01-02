"""Compilation is counted once, in the block where it happens."""

from __future__ import annotations

import doctest
import importlib
import threading

import pytest

jax = pytest.importorskip("jax")

from op_infer.adapters import compilation  # noqa: E402 -- optional
from op_infer.adapters.compilation import record_compilation  # noqa: E402 -- optional


def _compile(factor: float) -> None:
    jax.jit(lambda x: factor * x)(1.0)


def test_only_new_programs_are_counted() -> None:
    """A repeated call compiles nothing and a closed record does not change."""
    double = jax.jit(lambda x: 2 * x)
    with record_compilation() as first:
        double(1.0)
    with record_compilation() as second:
        double(3.0)
    _compile(3.0)
    assert (first.programs, first.cached_programs) == (1, 0)
    assert first.seconds > 0
    assert (second.programs, second.seconds) == (0, 0.0)


def test_docstring_example() -> None:
    """Core test runs skip the example, because they have no JAX."""
    text = (record_compilation.__doc__ or "").replace("  # doctest: +SKIP", "")
    example = doctest.DocTestParser().get_doctest(
        text, {"record_compilation": record_compilation}, "example", None, None
    )
    assert len(example.examples) == 4
    assert doctest.DocTestRunner().run(example).failed == 0


def test_nested_and_consecutive_records_count_once() -> None:
    """Listeners are not registered twice, and each open record counts."""
    for _ in range(3):
        with record_compilation() as outer:
            _compile(2.0)
            with record_compilation() as inner:
                _compile(3.0)
        assert (outer.programs, inner.programs) == (2, 1)
        assert outer.seconds > inner.seconds


def test_errors_close_the_record() -> None:
    """A failed fit leaves no open record."""

    def fail() -> None:
        _compile(2.0)
        msg = "stop"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="stop"), record_compilation() as record:
        fail()
    _compile(3.0)
    assert record.programs == 1


def test_other_threads_are_included() -> None:
    """The record describes the process, as its documentation says."""
    with record_compilation() as record:
        thread = threading.Thread(target=_compile, args=(5.0,))
        thread.start()
        thread.join()
    assert record.programs == 1


def test_records_survive_removed_listeners() -> None:
    """Another library can remove all listeners of JAX."""
    jax.monitoring.clear_event_listeners()
    with record_compilation() as record:
        _compile(7.0)
    assert record.programs == 1


def test_other_listeners_see_only_events_of_jax() -> None:
    """Recording sends no events, and a foreign listener can refuse unknown ones."""
    seen: list[str] = []
    jax.monitoring.register_event_listener(lambda event, **_: seen.append(event))
    jax.monitoring.register_event_duration_secs_listener(
        lambda event, _, **__: seen.append(event)
    )
    try:
        with record_compilation():
            pass
    finally:
        jax.monitoring.clear_event_listeners()
    assert seen == []


def test_overlapping_records_end_separately() -> None:
    """A record that ends first can be the one that started first."""
    first, second = record_compilation(), record_compilation()
    early = first.__enter__()
    late = second.__enter__()
    first.__exit__(None, None, None)
    _compile(11.0)
    second.__exit__(None, None, None)
    assert (early.programs, late.programs) == (0, 1)


def test_counts_without_the_private_functions_of_jax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Listeners are remembered where JAX does not tell which ones it has."""
    jax.monitoring.clear_event_listeners()
    monkeypatch.setattr(compilation, "_registered", [])
    private = importlib.import_module("jax._src.monitoring")
    monkeypatch.delattr(private, "get_event_listeners")
    for _ in range(2):
        with record_compilation() as record:
            _compile(13.0)
            jax.monitoring.record_event("/jax/compilation_cache/cache_hits")
        assert (record.programs, record.cached_programs) == (1, 1)


def test_jax_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    """The message names the extra to install."""
    monkeypatch.setitem(__import__("sys").modules, "jax.monitoring", None)
    with pytest.raises(ImportError, match=r"op_infer\[jax\]"), record_compilation():
        pass
