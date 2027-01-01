"""Structural identifiability of op_system models under an observation scheme.

The local question is answered here, in exact arithmetic and usually in less than a
second. The global one needs elimination by StructuralIdentifiability.jl, whose time
and memory can grow without bound, so it runs in a separate process with hard limits.
Both read the compiler's export, and nothing is transcribed by hand.
"""

from __future__ import annotations

import contextlib
import importlib
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np

from op_infer._power_series import LocalRank, RationalSystem, evaluate, local_rank
from op_infer.adapters.op import structural_model_reference
from op_infer.geometry import IdentifiabilityStatus, StructuralAssessment

if TYPE_CHECKING:
    from collections.abc import Sequence

    from op_infer.posterior import ArtifactReference

__all__ = ["global_identifiability", "local_identifiability"]

_DECIMAL = re.compile(r"(?<![\w.\[])(\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)")
_STATUS: Final[dict[str, IdentifiabilityStatus]] = {
    "globally": "global",
    "locally": "local_only",
    "nonidentifiable": "none",
}
_MEMORY_EXIT = 86
_PROGRAM: Final = r"""
# A second thread ends the process, because the computation never yields.
Threads.@spawn :interactive while true
    Sys.maxrss() > memory_bytes && ccall(:_exit, Cvoid, (Cint,), 86)
    sleep(0.1)
end

import StructuralIdentifiability as SI
using StructuralIdentifiability.Nemo
import Logging

const quiet = Logging.Error
report(words...) = (println(join(words, "\t")); flush(stdout))
report("tool", "StructuralIdentifiability.jl $(pkgversion(SI)), Julia $VERSION")

state_names = ["x$i" for i in 1:n_states]
uses_time && push!(state_names, "time")
output_names = ["y$i" for i in eachindex(measured)]
uses_time && push!(output_names, "clock")
ring, symbols = polynomial_ring(
    QQ, vcat(state_names, output_names, ["p$i" for i in 1:n_parameters]))
const P = eltype(symbols)
field = fraction_field(ring)
states = symbols[1:length(state_names)]
outputs = symbols[length(state_names) .+ (1:length(output_names))]
u = field.(states)
p = field.(symbols[(length(state_names) + length(output_names) + 1):end])
t = uses_time ? u[end] : field(0)
rates = field.(op_system_rhs(u, p, t))
observations = field.(op_system_observations(u, p, t))
results = observations[measured]
# Time is a state that is observed.
uses_time && (push!(rates, field(1)); push!(results, t))
ode = SI.ODE{P}(states, outputs, Dict(zip(states, rates)),
    Dict(zip(outputs, results)), P[])
known_values = u[known]
uses_time && !isempty(known) && push!(known_values, t)

asked = vcat(p, u[1:n_states], observations[quantities])[open]
if !isempty(asked)
    status = SI.assess_identifiability(ode; funcs_to_check = unique(asked),
        known_ic = known_values, prob_threshold = probability, loglevel = quiet)
    labels = Dict(string(key) => value for (key, value) in status)
    renamed = isempty(known) ? asked : SI.replace_with_ic(ode, asked)
    for (position, name) in zip(open, renamed)
        report("status", position, labels[string(name)])
    end
end
report("assessed")

found = SI.find_identifiable_functions(ode; known_ic = known_values,
    prob_threshold = probability, seed = 42, loglevel = quiet)
found = [f for f in found if !(string(f) in ("time", "time(0)"))]
dimension = 0
if !isempty(found)
    # The rank of the derivatives at a random point counts independent functions.
    variables = gens(parent(numerator(first(found))))
    point = [QQ(rand(1:10^6)) for _ in variables]
    rows = map(found) do f
        top, bottom = numerator(f), denominator(f)
        [evaluate(derivative(top, v) * bottom - top * derivative(bottom, v), point)
         for v in variables]
    end
    dimension = rank(matrix(QQ, permutedims(hcat(rows...))))
end
for f in found
    report("function", f)
end
report("dimension", dimension)
"""


@dataclass(frozen=True)
class _Question:
    """Checked names, the parsed export, and its source."""

    source: ArtifactReference
    measured: tuple[str, ...]
    quantities: tuple[str, ...]
    known: tuple[str, ...]
    reason: str | None
    export: Any = None
    system: RationalSystem | None = None

    def positions(self, kind: Literal["measured", "quantities", "known"]) -> list[int]:
        """Return zero-based positions of the named entries in the export."""
        names = (
            self.export.state_names if kind == "known" else self.export.observable_names
        )
        return [names.index(name) for name in getattr(self, kind)]


def _checked(names: Sequence[str], available: Sequence[str], kind: str) -> None:
    if isinstance(names, str) or len(set(names)) != len(names):
        msg = f"{kind} must be distinct names, got {names!r}"
        raise ValueError(msg)
    unknown = [name for name in names if name not in available]
    if unknown:
        msg = f"Unknown {kind} {unknown}; the model declares {list(available)}"
        raise ValueError(msg)


def _question(
    compiled: object,
    observables: Sequence[str] | None,
    quantities: Sequence[str],
    known: Sequence[str],
) -> _Question:
    """Check the names and read the compiler's export.

    Returns:
        Question with a reason where the model is not supported.

    Raises:
        ImportError: op_system has no Julia export.
        ValueError: Names are unknown, repeated or contradictory.
    """
    source = structural_model_reference(compiled)
    model: Any = compiled
    declared = tuple(model.observables)
    _checked(quantities, declared, "quantities")
    if observables is None:
        observables = [name for name in declared if name not in quantities]
    _checked(observables, declared, "observables")
    if not observables or set(observables) & set(quantities):
        msg = "Name at least one measured observable that is not also a quantity"
        raise ValueError(msg)
    _checked(known, model.state_names, "initial states")
    names = (tuple(observables), tuple(quantities), tuple(known))
    try:
        export = importlib.import_module("op_system").export_julia(compiled)
    except AttributeError as error:
        msg = "Install an op_system release that provides export_julia"
        raise ImportError(msg) from error
    except NotImplementedError as error:
        return _Question(source, *names, reason=str(error))
    if not export.rational:
        reason = "The equations or observables are not rational functions"
        return _Question(source, *names, reason=reason)
    system = RationalSystem.parse(export.code)
    _compare(model, export, system)
    return _Question(source, *names, reason=None, export=export, system=system)


def _compare(model: Any, export: Any, system: RationalSystem) -> None:  # noqa: ANN401
    """Evaluate the export and the compiled model at three positive points.

    Raises:
        RuntimeError: They differ.
    """
    rng = np.random.default_rng(0)
    for _ in range(3):
        states, numbers = (
            rng.integers(1, 97, len(names)) / 64
            for names in (export.state_names, export.parameter_names)
        )
        time = float(rng.integers(1, 97)) / 64
        parameters = dict(zip(export.parameter_names, numbers.tolist(), strict=True))
        expected = [
            *model.eval_fn(
                time, states, **{name: parameters[name] for name in model.param_names}
            ),
            *(
                model.observables[name].eval_fn(time, states, **parameters)
                for name in export.observable_names
            ),
        ]
        exact_states, exact_numbers = (
            [Fraction(value) for value in array] for array in (states, numbers)
        )
        actual = [
            float(evaluate(expression, exact_states, exact_numbers, Fraction(time)))
            for expression in (*system.rates, *system.outputs)
        ]
        if not np.allclose(
            actual, np.array(expected, float).ravel(), rtol=1e-9, atol=1e-9
        ):
            msg = "The compiler's export differs from the compiled model"
            raise RuntimeError(msg)


def _local(question: _Question) -> tuple[LocalRank | None, dict[str, Any]]:
    """Answer the local question.

    Returns:
        Rank result, or None if unsupported, and the fields of the report.
    """
    fields: dict[str, Any] = {
        "source_model": question.source,
        "observables": question.measured,
        "known_initial_states": question.known,
    }
    if question.system is None:
        return None, fields | {"status": "unsupported", "reason": question.reason}
    export = question.export
    result = local_rank(
        question.system,
        n_parameters=len(export.parameter_names),
        measured=question.positions("measured"),
        quantities=question.positions("quantities"),
        known=question.positions("known"),
    )

    def statuses(
        names: Sequence[str], answers: tuple[bool, ...]
    ) -> tuple[tuple[str, IdentifiabilityStatus], ...]:
        return tuple(
            (name, "local" if answer else "none")
            for name, answer in zip(names, answers, strict=True)
        )

    return result, fields | {
        "status": "reported",
        "reason": (
            "Noise-free observations at all times, generic parameters and initial "
            "states; randomized exact arithmetic"
        ),
        "parameters": statuses(export.parameter_names, result.parameters),
        "states": statuses(export.state_names, result.states),
        "quantities": statuses(question.quantities, result.quantities),
        "rank": result.rank,
        "unknowns": result.unknowns,
    }


def local_identifiability(
    compiled: object,
    *,
    observables: Sequence[str] | None = None,
    quantities: Sequence[str] = (),
    known_initial_states: Sequence[str] = (),
) -> StructuralAssessment:
    """Ask what perfect observations determine, up to finitely many values.

    The question is about the equations and the choice of observables: noise-free
    values at all times, generic parameters and generic initial states. It says
    nothing about a finite or noisy data set.

    A derived quantity, such as a reproduction number, is declared as an observable of
    the model and then named in ``quantities`` instead of ``observables``.

    Args:
        compiled: Model from ``op_system.compile_spec``, with rational equations.
        observables: Names of the observables that are measured. By default all except
            ``quantities``.
        quantities: Names of observables that are not measured, but whose
            identifiability is asked, at the initial time.
        known_initial_states: States whose initial values are known. They are taken as
            generic, so a known zero may give less information than reported.

    Returns:
        Report with ``"local"`` or ``"none"`` for each parameter, initial state and
        quantity, or with the reason why the model is not supported.

    Raises:
        ImportError: op_system is missing or has no Julia export.
        ValueError: A name is unknown or repeated, or nothing is observed.
        RuntimeError: The compiler's export differs from the compiled model.

    Examples:
        >>> from op_infer.adapters.structural_identifiability import (
        ...     local_identifiability,
        ... )
        >>> from op_system import compile_spec  # doctest: +SKIP
        >>> model = compile_spec(
        ...     {
        ...         "kind": "expr",
        ...         "state": ["V"],
        ...         "equations": {"V": "(growth - death) * V"},
        ...         "observables": {
        ...             "load": {"expr": "V"},
        ...             "net": {"expr": "growth-death"},
        ...         },
        ...     }
        ... )  # doctest: +SKIP
        >>> report = local_identifiability(
        ...     model, quantities=["net"]
        ... )  # doctest: +SKIP
        >>> report.parameters  # doctest: +SKIP
        (('death', 'none'), ('growth', 'none'))
        >>> report.quantities, report.rank, report.unknowns  # doctest: +SKIP
        ((('net', 'local'),), 2, 3)
    """
    question = _question(compiled, observables, quantities, known_initial_states)
    return StructuralAssessment(**_local(question)[1])


def global_identifiability(  # noqa: PLR0913
    compiled: object,
    *,
    observables: Sequence[str] | None = None,
    quantities: Sequence[str] = (),
    known_initial_states: Sequence[str] = (),
    timeout: float = 900.0,
    memory: float = 4.0,
    probability: float = 0.99,
    julia: str | Sequence[str] = "julia",
) -> StructuralAssessment:
    """Ask in addition whether the values are unique, within hard limits.

    The local answer comes first and is always returned. Then
    StructuralIdentifiability.jl runs in a separate Julia process. Its elimination can
    use all memory and run for days, also for three states, so start with
    `local_identifiability` and read the guide before raising the limits.

    Args:
        compiled: Model from ``op_system.compile_spec``, with rational equations.
        observables: As in `local_identifiability`.
        quantities: As in `local_identifiability`.
        known_initial_states: As in `local_identifiability`. The Julia package calls
            this option experimental.
        timeout: Time limit in seconds. Julia compiles for some minutes first.
        memory: Limit for the resident memory of the Julia process, in gigabytes. It
            needs about one before any computation.
        probability: Lower bound for the probability that the global answer is
            correct. The algorithm is randomized.
        julia: Julia command, or the command with its options, such as
            ``["julia", "--project=identifiability"]`` for the project that contains
            StructuralIdentifiability.jl.

    Returns:
        Report in which ``global_status`` tells whether the global step finished.
        Without it, statuses are those of the local question.

    Raises:
        ImportError: op_system is missing or has no Julia export.
        FileNotFoundError: There is no such Julia command.
        ValueError: A name is unknown or repeated, nothing is observed, or a number
            is out of range.
        RuntimeError: Julia failed, or contradicts the local answer.
    """
    if not 0 < probability < 1 or not all(
        value > 0 and math.isfinite(value) for value in (timeout, memory)
    ):
        msg = "probability must be between 0 and 1, and the limits positive and finite"
        raise ValueError(msg)
    question = _question(compiled, observables, quantities, known_initial_states)
    result, fields = _local(question)
    if result is None:
        return StructuralAssessment(**fields)
    answers = (*result.parameters, *result.states, *result.quantities)
    # What is not determined locally needs no elimination.
    undecided = [index + 1 for index, answer in enumerate(answers) if answer]

    def positions(kind: Literal["measured", "quantities", "known"]) -> str:
        return f"Int{[index + 1 for index in question.positions(kind)]}"

    uses_time = question.system is not None and question.system.uses_time()
    header = (
        f"const memory_bytes = {int(memory * 1e9)}\n"
        f"const n_states = {len(question.export.state_names)}\n"
        f"const n_parameters = {len(question.export.parameter_names)}\n"
        f"const measured = {positions('measured')}\n"
        f"const quantities = {positions('quantities')}\n"
        f"const known = {positions('known')}\n"
        f"const open = Int{undecided}\n"
        f"const uses_time = {str(uses_time).lower()}\n"
        f"const probability = {float(probability)!r}\n"
    )
    status, output = _run(
        [julia] if isinstance(julia, str) else list(julia),
        _rational(question.export.code) + header + _PROGRAM,
        timeout,
        memory,
    )
    fields |= {"probability": float(probability), "timeout": float(timeout)}
    fields |= {"memory": float(memory)}
    return _report(question, fields, answers, status, output)


def _rational(code: str) -> str:
    """Write the decimal numbers of the export as exact fractions.

    Returns:
        Julia code for exact arithmetic.
    """

    def exact(match: re.Match[str]) -> str:
        value = Fraction(match[0])
        if value.denominator == 1:
            return str(value.numerator)
        return f"(big({value.numerator})//{value.denominator})"

    return _DECIMAL.sub(exact, code)


def _run(
    command: list[str], program: str, timeout: float, memory: float
) -> tuple[Literal["reported", "timeout", "memory"], str]:
    """Run the program with limits.

    Returns:
        How it ended, and the lines that it wrote before.

    Raises:
        FileNotFoundError: There is no such Julia command.
        RuntimeError: Julia or the package failed.
    """
    executable = shutil.which(command[0]) if command else None
    if executable is None:
        msg = f"Julia command {command!r} not found"
        raise FileNotFoundError(msg)
    options = [
        "--startup-file=no",
        # One worker, because each Groebner task holds its own basis, and one thread
        # for the memory limit.
        "--threads=1,1",
        # Most of the time of small models is compilation.
        "-O1",
        f"--heap-size-hint={max(1, int(memory * 750))}M",
    ]
    environment = os.environ | {"OPENBLAS_NUM_THREADS": "1", "MALLOC_ARENA_MAX": "1"}
    with tempfile.TemporaryDirectory(prefix="op-infer-julia-") as directory:
        path = Path(directory) / "assessment.jl"
        path.write_text(program, encoding="utf-8")
        output, errors = (Path(directory) / name for name in ("output", "errors"))
        with output.open("wb") as out, errors.open("wb") as err:
            process = subprocess.Popen(  # noqa: S603 - fixed program, no shell
                [executable, *options, *command[1:], str(path)],
                stdout=out,
                stderr=err,
                env=environment,
                # A launcher can start Julia as its child, so a group is ended.
                start_new_session=True,
            )
            try:
                code = process.wait(timeout)
            except subprocess.TimeoutExpired:
                code = None
            finally:
                _end(process)
        text, failure = (
            file.read_text(encoding="utf-8", errors="replace")
            for file in (output, errors)
        )
    if code is None:
        return "timeout", text
    if code == _MEMORY_EXIT:
        return "memory", text
    if code:
        msg = (
            "The Julia step failed. It needs StructuralIdentifiability.jl in the "
            f"project of the command:\n{failure[-2000:]}"
        )
        raise RuntimeError(msg)
    return "reported", text


def _end(process: subprocess.Popen[bytes]) -> None:
    """End the process and its children, if any is left."""
    if hasattr(os, "killpg"):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    else:
        process.kill()
    process.wait()


def _report(
    question: _Question,
    fields: dict[str, Any],
    answers: tuple[bool, ...],
    status: Literal["reported", "timeout", "memory"],
    output: str,
) -> StructuralAssessment:
    """Combine the local answer with what Julia wrote.

    Returns:
        Complete report.

    Raises:
        RuntimeError: The global answer contradicts the local one.
    """
    rows = [line.split("\t") for line in output.splitlines()]
    assessed = ["assessed"] in rows
    final: list[IdentifiabilityStatus] = [
        "local" if answer else "none" for answer in answers
    ]
    if assessed:
        for row in rows:
            if row[0] == "status":
                final[int(row[1]) - 1] = _STATUS[row[2]]
        if any(
            (value == "none") == answer
            for value, answer in zip(final, answers, strict=True)
        ):
            msg = "The global answer contradicts the exact local rank; repeat the run"
            raise RuntimeError(msg)
    iterator = iter(final)
    for kind in ("parameters", "states", "quantities"):
        fields[kind] = tuple((name, next(iterator)) for name, _ in fields[kind])
    dimension = [int(row[1]) for row in rows if row[0] == "dimension"]
    if status != "reported":
        finished = (
            "uniqueness was decided, the functions were not"
            if assessed
            else ("uniqueness is undecided")
        )
        fields["reason"] += f"; the global step reached its {status} limit: {finished}"
    return StructuralAssessment(
        **fields,
        global_status=status,
        uniqueness_decided=assessed,
        identifiable_functions=tuple(
            _named(row[1], question) for row in rows if row[0] == "function"
        )
        if dimension
        else (),
        identifiable_dimension=dimension[0] if dimension else None,
        tool=next((row[1] for row in rows if row[0] == "tool"), None),
    )


def _named(expression: str, question: _Question) -> str:
    """Replace the symbols of the program by the names of the model.

    Returns:
        Expression in the declared names.
    """
    vectors = {
        "x": question.export.state_names,
        "p": question.export.parameter_names,
    }
    return re.sub(
        r"\b([xp])(\d+)\b",
        lambda match: str(vectors[match[1]][int(match[2]) - 1]),
        expression,
    )
