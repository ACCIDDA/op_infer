"""Structural identifiability against published and hand-derived answers."""

from __future__ import annotations

import doctest
import math
import os
import re
import shlex
import shutil
import time
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from op_infer._power_series import (
    PRIME,
    RationalSystem,
    Series,
    SingularPointError,
    _expand,
)
from op_infer.identify import StructuralAssessment
from op_infer.posterior import ArtifactReference

op_system = pytest.importorskip("op_system")

from op_infer.adapters import structural_identifiability as structural  # noqa: E402
from op_infer.adapters.structural_identifiability import (  # noqa: E402
    global_identifiability,
    local_identifiability,
)

VIRUS = {
    "T": "-beta*T*V",
    "I": "beta*T*V - delta*I",
    "V": "production*I - c*V",
}
RATIO = "beta*T*production/(c*delta)"


def _model(equations: dict[str, str], observables: dict[str, str]) -> Any:  # noqa: ANN401
    return op_system.compile_spec(
        {
            "kind": "expr",
            "state": list(equations),
            "equations": equations,
            "observables": {
                name: {"expr": expression} for name, expression in observables.items()
            },
        }
    )


def _determined(report: StructuralAssessment) -> set[str]:
    pairs = (*report.parameters, *report.states, *report.quantities)
    return {name for name, status in pairs if status != "none"}


def test_viral_load_leaves_the_scale_of_the_cells_open() -> None:
    """Only the product of production and target cells enters the viral load."""
    model = _model(VIRUS, {"load": "V", "ratio": RATIO, "product": "production*T"})
    names = ["ratio", "product"]
    report = local_identifiability(model, quantities=names)
    assert _determined(report) == {"beta", "delta", "c", "V", *names}
    assert (report.rank, report.unknowns) == (6, 7)
    assert report.observables == ("load",)
    assert report.global_status == "not_requested"
    assert not report.uniqueness_decided
    known = local_identifiability(model, quantities=names, known_initial_states=["T"])
    assert _determined(known) == {"production", "T", "I", *_determined(report)}
    assert known.rank == known.unknowns == 6


@pytest.mark.parametrize(
    ("equations", "observables", "determined", "rank"),
    [
        # A two-compartment model: one sum and one product of the rates.
        (
            {"a": "-(k1 + k2)*a + k3*b", "b": "k2*a - k3*b"},
            {"y": "a", "total": "k1 + k2 + k3", "product": "k1*k3", "k12": "k1 + k2"},
            {"a", "total", "product"},
            4,  # also the initial slope
        ),
        # Only products of a scale with a rate, and time as an explicit input.
        (
            {"x": "-0.5*a*b*x + k*t"},
            {"y": "g*x", "ab": "a*b", "gk": "g*k", "three": "3"},
            {"ab", "gk", "three"},
            3,
        ),
        # Time alone makes the amplitude and the offset visible.
        ({"x": "a*t"}, {"y": "x/(1 + b*t)"}, {"a", "b", "x"}, 3),
        # Negative powers and decimals.
        ({"x": "1.5e-1*a*x**(-2)"}, {"y": "x"}, {"a", "x"}, 2),
        # An unobserved state and a parameter that occurs nowhere else.
        ({"x": "-a*x", "z": "x - b*z"}, {"y": "x"}, {"a", "x"}, 2),
        # No dynamics at all.
        ({"x": "0"}, {"y": "x + b"}, set(), 1),
    ],
)
def test_hand_derived_answers(
    equations: dict[str, str],
    observables: dict[str, str],
    determined: set[str],
    rank: int,
) -> None:
    """Sums, products, explicit time, powers and hidden states."""
    asked = [name for name in observables if name != "y"]
    report = local_identifiability(_model(equations, observables), quantities=asked)
    assert _determined(report) == determined
    assert report.rank == rank


@pytest.mark.parametrize(
    "known", [["T"], ["V"], ["T", "V"], ["I", "V"], ["T", "I", "V"]]
)
def test_more_knowledge_never_determines_less(known: list[str]) -> None:
    """The number of derivatives does not shrink with the unknown initial values."""
    model = _model(VIRUS, {"load": "V", "ratio": RATIO})
    options = {"quantities": ["ratio"]}
    without = local_identifiability(model, **options)
    report = local_identifiability(model, known_initial_states=known, **options)
    assert _determined(report) >= _determined(without) | set(known)
    assert report.unknowns == 7 - len(known)
    # One scale is open, unless the cells are known.
    assert report.rank == 7 - len(known) - (known == ["V"])
    decay = _model({"x": "-a*x"}, {"y": "x"})
    assert _determined(local_identifiability(decay, known_initial_states=["x"])) == {
        "a",
        "x",
    }


def test_rank_agrees_with_numerical_sensitivities() -> None:
    """An independent count from finite differences of an accurate solution."""
    from scipy.integrate import solve_ivp  # noqa: PLC0415

    equations = {
        "x": "x*(r + a*w/(1 + w) - d)",
        "w": "f*x*w/(c + w)",
    }
    model = _model(equations, {"y": "s*x"})
    report = local_identifiability(model)
    names = [name for name, _ in report.parameters]
    point = dict(zip("afcrds", (1.5, 0.7, 0.9, 0.4, 1.1, 2.0), strict=True))
    center = np.array([*(point[name] for name in names), 0.5, 0.3])

    def curve(theta: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        values = dict(zip(names, np.exp(theta[:-2]), strict=True))
        solution = solve_ivp(
            lambda t, y: model.eval_fn(
                t, y, **{name: values[name] for name in model.param_names}
            ),
            (0, 6),
            np.exp(theta[-2:]),
            t_eval=np.linspace(0, 6, 60),
            method="DOP853",
            rtol=1e-13,
            atol=1e-14,
        )
        logarithm: np.ndarray[Any, Any] = np.log(values["s"] * solution.y[0])
        return logarithm

    step = 1e-4
    jacobian = np.stack(
        [
            (curve(np.log(center) + shift) - curve(np.log(center) - shift)) / (2 * step)
            for shift in step * np.eye(len(center))
        ],
        axis=1,
    )
    singular = np.linalg.svd(jacobian, compute_uv=False)
    assert int((singular > 1e-8 * singular[0]).sum()) == report.rank
    assert (report.rank, report.unknowns) == (6, 8)


def test_truncated_series_arithmetic_is_exact() -> None:
    """Products, inverses and their derivatives satisfy the defining identities."""
    rng = np.random.default_rng(1)
    first, second = (Series(rng.integers(0, PRIME, (4, 12))) for _ in range(2))
    one = np.zeros((4, 12), dtype=np.int64)
    one[0, 0] = 1
    np.testing.assert_array_equal((first * first.reciprocal()).rows, one)
    np.testing.assert_array_equal((first / second * second).rows, first.rows)
    np.testing.assert_array_equal((3 / first * first).rows, 3 * one)
    np.testing.assert_array_equal((first**3).rows, (first * first * first).rows)
    np.testing.assert_array_equal(
        (first**6).rows, (first * first * first * first * first * first).rows
    )
    np.testing.assert_array_equal((first**-2 * first**2).rows, one)
    np.testing.assert_array_equal((2 - first + first).rows, 2 * one)
    half = Fraction(1, 2) * first
    np.testing.assert_array_equal((half + half).rows, first.rows)
    exact = sum(
        int(a) * int(b)
        for a, b in zip(first.rows[0], second.rows[0][::-1], strict=True)
    )
    assert (first * second).rows[0, -1] == exact % PRIME
    with pytest.raises(SingularPointError):
        (first - first).reciprocal()


def test_outputs_are_the_taylor_series_of_the_solution() -> None:
    """For ``x' = a*x`` the coefficient of order ``k`` is ``x0 * a**k / k!``."""
    system = RationalSystem.parse("    return [(p[1] * u[1])]\n    return [u[1]]")
    # Two unused parameters give more orders.
    (output,), _ = _expand(system, [], 3, seed=3)
    first, *later = (int(value) for value in output.rows[0])
    rate = later[0] * pow(first, -1, PRIME) % PRIME
    assert len(later) == 3
    for order, value in enumerate(later, 1):
        expected = first * pow(rate, order, PRIME)
        assert value * math.factorial(order) % PRIME == expected % PRIME


def test_published_guide(capsys: pytest.CaptureFixture[str]) -> None:
    """Execute the guide and compare the output that it states."""
    path = Path(__file__).parents[1] / "docs" / "identifiability.md"
    code, output = re.findall(
        r"```python\n(.*?)```.*?```text\n(.*?)```", path.read_text(), re.DOTALL
    )[0]
    exec(compile(code, str(path), "exec"), {})  # noqa: S102
    assert capsys.readouterr().out == output


def test_docstring_example() -> None:
    """The example is skipped in the core tests, which have no op_system."""
    (example,) = doctest.DocTestFinder(recurse=False).find(
        local_identifiability, "example", globs={}
    )
    assert len(example.examples) == 6
    for step in example.examples:
        step.options.clear()
    assert doctest.DocTestRunner().run(example).failed == 0


def test_unsupported_models_have_a_reason_and_no_conclusion() -> None:
    """Other functions than rational ones are refused, and never read as zero rank."""
    for expression in ("-a*np.exp(x)", "-a*x**0.5", "-x**n"):
        model = _model({"x": expression}, {"y": "x"})
        for report in (
            local_identifiability(model),
            global_identifiability(model, julia="no-such-command"),
        ):
            assert report.status == "unsupported"
            assert report.reason
            assert report.rank is None
            assert not report.parameters


def test_models_beyond_the_equations_are_unsupported() -> None:
    """Impulses, single cells of a template and sizes beyond the limits."""
    decay = {
        "kind": "expr",
        "state": ["A"],
        "equations": {"A": "-k*A"},
        "observables": {"y": {"expr": "A/volume"}},
    }
    dose = {"time": 1.0, "updates": [{"target": "A", "operation": "add", "expr": "1"}]}
    cells = {
        "kind": "expr",
        "axes": [{"name": "age", "coords": ["y", "o"]}],
        "state": ["A[age]"],
        "equations": {"A[age]": "-k*A[age]"},
        "observables": {"y": {"expr": "A__age_y"}},
    }
    for spec, reason in (
        (decay | {"impulses": [dose]}, "impulses"),
        (cells, "single cells"),
        (decay | {"equations": {"A": "-k*A/(k - k)"}}, "denominator is zero"),
        (decay | {"equations": {"A": "-k*A**200000"}}, "too large"),
    ):
        report = local_identifiability(op_system.compile_spec(spec))
        assert report.status == "unsupported"
        assert reason in report.reason


def test_denominators_with_differences() -> None:
    """The comparison with the compiled model avoids equal values."""
    names = [f"k{index:02d}" for index in range(24)]
    rate = "+".join(f"x/({first} - {second})" for first, second in pairwise(names))
    report = local_identifiability(_model({"x": f"-({rate})"}, {"y": "x"}))
    assert (report.rank, report.unknowns) == (2, 25)


def test_a_different_export_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing is concluded about another model."""
    export = op_system.export_julia
    other = export(_model({"x": "-a*x*1.0000001"}, {"y": "x"}))
    monkeypatch.setattr(op_system, "export_julia", lambda _model: other)
    with pytest.raises(RuntimeError, match="differs from the compiled"):
        local_identifiability(_model({"x": "-a*x"}, {"y": "x"}))


def test_questions_are_checked() -> None:
    """Names, limits and the command."""
    model = _model(VIRUS, {"load": "V", "ratio": RATIO})
    for options, message in (
        ({"observables": ["cells"]}, "Unknown observables"),
        ({"observables": "load"}, "distinct names"),
        ({"quantities": ["ratio", "ratio"]}, "distinct names"),
        ({"quantities": ["load", "ratio"]}, "at least one measured"),
        ({"observables": ["load"], "quantities": ["load"]}, "not also a quantity"),
        ({"known_initial_states": ["Z"]}, "Unknown initial states"),
    ):
        with pytest.raises(ValueError, match=message):
            local_identifiability(model, **options)
    limits: tuple[dict[str, Any], ...] = (
        {"probability": 1.0},
        {"timeout": 0.0},
        {"memory": float("inf")},
    )
    for limit in limits:
        with pytest.raises(ValueError, match="limits positive"):
            global_identifiability(model, **limit)
    with pytest.raises(FileNotFoundError, match="no-such-command"):
        global_identifiability(model, julia="no-such-command")


def _command(folder: Path, body: str) -> str:
    path = folder / "julia"
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)
    return str(path)


STAGES = (
    r"printf 'tool\tStub 1\n'",
    # The order is beta, c, delta, production; T, I, V; ratio.
    r"""
for i in 1 7 8; do printf "status\t$i\tglobally\n"; done
for i in 2 3; do printf "status\t$i\tlocally\n"; done
printf 'assessed\n'
""",
    r"printf 'function\tp2 + p3\nfunction\tp2*p3\nfunction\tp1\ndimension\t3\n'",
)
GROW = """
python3 -c "
import time
data = bytearray(300 * 10**6)
time.sleep(20)
" &
wait
"""


@pytest.mark.parametrize(
    ("end", "status"),
    [
        (GROW, "memory"),
        ("sleep 20; echo late", "timeout"),
        ("echo 'ERROR: stub' >&2; exit 1", "failed"),
        ("kill -9 $$", "failed"),
        ("exit 0", "failed"),
    ],
)
@pytest.mark.parametrize("finished", [1, 2])
def test_an_early_end_keeps_what_was_answered(
    tmp_path: Path, finished: int, end: str, status: str
) -> None:
    """A stub in place of Julia stops after each stage, for each reason."""
    model = _model(VIRUS, {"load": "V", "ratio": RATIO})
    script = "\n".join((*STAGES[:finished], end))
    started = time.monotonic()
    report = global_identifiability(
        model,
        quantities=["ratio"],
        julia=_command(tmp_path, script),
        timeout=10 if status == "memory" else 2,
        memory=0.2,
    )
    # No process of the stub goes on, such as the one that holds the memory.
    assert time.monotonic() - started < 9
    local = local_identifiability(model, quantities=["ratio"])
    assert _determined(report) == _determined(local)
    assert report.rank == 6
    assert report.tool == "Stub 1"
    assert report.global_status == status
    assert report.identifiable_dimension is None
    assert report.uniqueness_decided == (finished > 1)
    if finished == 1:
        assert report.parameters == local.parameters
        assert "uniqueness is undecided" in report.reason
    else:
        assert report.quantities == (("ratio", "global"),)


def test_memory_is_measured_where_the_system_allows_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without `/proc`, `ps` gives the memory; without both, there is no limit."""
    group = os.getpgid(0)
    direct = structural._resident_bytes(group)  # noqa: SLF001
    monkeypatch.setattr(structural, "Path", lambda _: Path("no-such-folder"))
    if shutil.which("ps"):
        listed = structural._resident_bytes(group)  # noqa: SLF001
        assert direct / 2 < listed < direct * 2
    refusing = tmp_path / "ps"
    refusing.write_text("#!/bin/sh\nexit 1\n")
    refusing.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    assert structural._resident_bytes(group) == 0  # noqa: SLF001
    monkeypatch.setattr(shutil, "which", lambda _: None)
    assert structural._resident_bytes(group) == 0  # noqa: SLF001


@pytest.mark.parametrize("end", ["exit 0", "sleep 20"])
def test_a_complete_answer(tmp_path: Path, end: str) -> None:
    """It counts as complete also if the process does not end afterwards."""
    model = _model(VIRUS, {"load": "V", "ratio": RATIO})
    report = global_identifiability(
        model,
        quantities=["ratio"],
        julia=_command(tmp_path, "\n".join((*STAGES, end))),
        timeout=2,
    )
    assert report.global_status == "reported"
    assert dict(report.parameters) == {
        "beta": "global",
        "c": "local_only",
        "delta": "local_only",
        "production": "none",
    }
    assert report.identifiable_functions == ("c + delta", "c*delta", "beta")
    assert report.identifiable_dimension == 3


def test_the_program_states_the_question(tmp_path: Path) -> None:
    """Julia receives exact constants, and only what is determined locally."""
    equations = {"x": "-(1/3)*a*x + 0.1*b*t - 2**70*x**(-2)", "z": "g*h*x - z"}
    model = _model(equations, {"first": "x", "second": "x + 0*z", "third": "a*b"})
    copied = tmp_path / "program.jl"
    body = f'for last; do :; done; cp "$last" "{copied}"; printf "tool\\tStub\\n"'
    global_identifiability(
        model,
        observables=["second"],
        quantities=["third"],
        known_initial_states=["z"],
        probability=0.9,
        julia=[_command(tmp_path, body), "--project=somewhere"],
    )
    program = copied.read_text()
    assert "(-(QQ(1, 3) / QQ(3, 1)))".replace("QQ(1, 3)", "QQ(1, 1)") in program
    assert "QQ(1, 10)" in program
    assert "inv(u[1])^2" in program
    for line in (
        "measured = Int[2]",
        "quantities = Int[3]",
        "known = Int[2]",
        # a and b, then x and z, then the quantity; g and h are not determined.
        "open = Int[1, 2, 5, 6, 7]",
        "uses_time = true",
        "probability = 0.9",
        "n_states = 2",
        "n_parameters = 4",
    ):
        assert f"const {line}\n" in program


def test_failures_and_contradictions_are_errors(tmp_path: Path) -> None:
    """A broken installation is no result, and neither is a contradiction."""
    model = _model(VIRUS, {"load": "V"})
    with pytest.raises(RuntimeError, match="no such package"):
        global_identifiability(
            model, julia=_command(tmp_path, "echo no such package >&2; exit 1")
        )
    for line, known in (
        (r"status\t1\tnonidentifiable", ()),
        (r"status\t4\tglobally", ()),
        (r"dimension\t7", ()),
        (r"dimension\t6", ("T",)),
    ):
        script = rf"printf 'tool\tStub\n{line}\n'"
        with pytest.raises(RuntimeError, match="contradicts"):
            global_identifiability(
                model, known_initial_states=known, julia=_command(tmp_path, script)
            )


def test_records_refuse_inconsistent_conclusions() -> None:
    """Statuses, ranks and the global step must agree."""
    base: dict[str, Any] = {
        "source_model": ArtifactReference.from_bytes(b"model", kind="toy-v1"),
        "status": "reported",
        "reason": "test",
        "observables": ("y",),
        "parameters": (("a", "local"),),
        "states": (("x", "none"),),
        "rank": 1,
        "unknowns": 2,
    }
    final: dict[str, Any] = {
        "global_status": "reported",
        "uniqueness_decided": True,
        "parameters": (("a", "global"),),
        "identifiable_functions": ("a",),
        "identifiable_dimension": 1,
        "tool": "tool 1",
        "probability": 0.99,
        "timeout": 1.0,
        "memory": 1.0,
    }
    StructuralAssessment(**base)
    complete = StructuralAssessment(**base | final)
    assert StructuralAssessment.model_validate_json(complete.model_dump_json()) == (
        complete
    )
    changes: tuple[dict[str, Any], ...] = (
        {"rank": None},
        {"rank": 3},
        {"rank": 2},
        {"rank": 0},
        {"unknowns": 3},
        {"timeout": 1.0},
        {"parameters": (("x", "local"),)},
        {"observables": ("y", "y")},
        {"quantities": (("y", "local"),)},
        {"known_initial_states": ("x",), "unknowns": 1},
        {"known_initial_states": ("z",)},
        final | {"timeout": None},
        final | {"identifiable_dimension": 0},
        {"status": "unsupported"},
        {"parameters": (("a", "global"),)},
        {"tool": "tool 1"},
        {"global_status": "reported"},
        final | {"identifiable_dimension": 2},
        final | {"identifiable_dimension": None},
        final | {"parameters": (("a", "local"),)},
        {"global_status": "timeout", "identifiable_functions": ("a",)},
        {"observables": ()},
    )
    for change in changes:
        with pytest.raises(ValidationError):
            StructuralAssessment(**base | change)


JULIA = shlex.split(os.environ.get("OP_INFER_JULIA", ""))


@pytest.mark.skipif(not JULIA, reason="OP_INFER_JULIA names no Julia command")
def test_julia_answers_the_global_question() -> None:
    """The package finds the symmetric pair of rates, and time stays hidden."""
    equations = {**VIRUS, "V": "production*I - c*V + 0.25*t"}
    model = _model(equations, {"load": "V", "ratio": RATIO})
    report = global_identifiability(
        model, quantities=["ratio"], known_initial_states=["T"], julia=JULIA
    )
    assert report.global_status == "reported", report.reason
    assert report.uniqueness_decided
    assert _determined(report) == _determined(
        local_identifiability(model, quantities=["ratio"], known_initial_states=["T"])
    )
    assert report.identifiable_dimension == 7  # with the known T(0)
    assert not any("time" in text for text in report.identifiable_functions)


@pytest.mark.skipif(not JULIA, reason="OP_INFER_JULIA names no Julia command")
def test_julia_stops_at_the_memory_limit() -> None:
    """The limit ends the process, and the local answer stays."""
    model = _model(VIRUS, {"load": "V"})
    report = global_identifiability(model, julia=JULIA, memory=0.5)
    assert report.global_status == "memory"
    assert report.rank == 6
