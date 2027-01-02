"""Exact local rank test for rational differential equations.

The outputs are expanded as power series in time at a random point, modulo a prime,
with their derivatives in the unknown initial states and parameters (Sedoglavic 2002,
Journal of Symbolic Computation 33, 735-755). There is no rounding and no tolerance.
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    type _Integers = NDArray[np.int64]

PRIME = 2**31 - 1
_OPERATORS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_SYMBOLS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


class SingularPointError(ArithmeticError):
    """A denominator vanished at the random point."""


def _convolve(single: _Integers, rows: _Integers) -> _Integers:
    """Multiply each truncated series in the rows by one series.

    Returns:
        Residues with the shape of the rows.
    """
    out = np.zeros_like(rows)
    length = rows.shape[1]
    for order in range(length):
        if single[order]:
            out[:, order:] += single[order] * rows[:, : length - order] % PRIME
    return out % PRIME


@dataclass(frozen=True)
class Series:
    """Truncated series in the first row, and its derivatives in the others."""

    rows: _Integers

    def _other(self, value: object) -> Series:
        if isinstance(value, Series):
            return value
        number = Fraction(str(value))
        rows = np.zeros_like(self.rows)
        rows[0, 0] = (number.numerator * pow(number.denominator, -1, PRIME)) % PRIME
        return Series(rows)

    def __add__(self, value: object) -> Series:
        return Series((self.rows + self._other(value).rows) % PRIME)

    def __neg__(self) -> Series:
        return Series(-self.rows % PRIME)

    def __pos__(self) -> Series:
        return self

    def __sub__(self, value: object) -> Series:
        return self + -self._other(value)

    def __rsub__(self, value: object) -> Series:
        return self._other(value) - self

    def __mul__(self, value: object) -> Series:
        other = self._other(value)
        rows = _convolve(self.rows[0], other.rows)
        rows[1:] = (rows[1:] + _convolve(other.rows[0], self.rows[1:])) % PRIME
        return Series(rows)

    def reciprocal(self) -> Series:
        """Return the series of the inverse.

        Raises:
            SingularPointError: If the first coefficient is zero.
        """
        value = self.rows[0]
        if not value[0]:
            raise SingularPointError
        first = pow(int(value[0]), -1, PRIME)
        inverse = np.zeros_like(value)
        inverse[0] = first
        for order in range(1, len(value)):
            total = int((value[1 : order + 1] * inverse[:order][::-1] % PRIME).sum())
            inverse[order] = -total * first % PRIME
        rows = np.zeros_like(self.rows)
        rows[0] = inverse
        # The derivative of 1/f is -f'/f**2.
        square = _convolve(inverse, inverse[None])[0]
        rows[1:] = -_convolve(square, self.rows[1:]) % PRIME
        return Series(rows)

    def __truediv__(self, value: object) -> Series:
        return self * self._other(value).reciprocal()

    def __rtruediv__(self, value: object) -> Series:
        return self._other(value) * self.reciprocal()

    def __pow__(self, exponent: int) -> Series:
        base = self if exponent >= 0 else self.reciprocal()
        result = self._other(1)
        remaining = abs(exponent)
        while remaining:
            if remaining % 2:
                result *= base
            remaining //= 2
            base *= base if remaining else 1
        return result

    __radd__ = __add__
    __rmul__ = __mul__


@dataclass(frozen=True)
class RationalSystem:
    """Parsed right-hand side and outputs of the compiler's Julia export."""

    rates: tuple[ast.expr, ...]
    outputs: tuple[ast.expr, ...]

    @classmethod
    def parse(cls, code: str) -> RationalSystem:
        """Read the two returned vectors of the export.

        Returns:
            Expression trees in the order of the states and observables.
        """
        vectors = [
            ast.parse(line.removeprefix("    return ").replace("^", "**"), mode="eval")
            for line in code.splitlines()
            if line.startswith("    return ")
        ]
        rates, outputs = (vector.body for vector in vectors)
        if not isinstance(rates, ast.List) or not isinstance(outputs, ast.List):
            msg = "Unexpected layout of the compiler's Julia export"
            raise TypeError(msg)
        return cls(tuple(rates.elts), tuple(outputs.elts))

    def uses_time(self) -> bool:
        """Return whether time appears explicitly."""
        return any(
            isinstance(node, ast.Name) and node.id == "t"
            for expression in (*self.rates, *self.outputs)
            for node in ast.walk(expression)
        )


def evaluate(
    node: ast.expr,
    states: Sequence[Any],
    parameters: Sequence[Any],
    time: object,
) -> Any:  # noqa: ANN401
    """Evaluate an exported expression for numbers or series.

    Returns:
        Value in the arithmetic of the inputs; constants are exact decimals.

    Raises:
        NotImplementedError: If the expression is not rational.
    """

    def value(part: ast.expr) -> Any:  # noqa: ANN401
        return evaluate(part, states, parameters, time)

    result: Any = None
    match node:
        case ast.Constant(value=int() | float() as number):
            result = Fraction(str(number))
        case ast.Name(id="t"):
            result = time
        case ast.Subscript(
            value=ast.Name(id="u" | "p" as vector), slice=ast.Constant(value=int(index))
        ):
            result = (states if vector == "u" else parameters)[index - 1]
        case ast.UnaryOp(op=ast.USub() | ast.UAdd() as sign, operand=operand):
            result = value(operand) * (-1 if isinstance(sign, ast.USub) else 1)
        case ast.BinOp(left=left, op=ast.Pow(), right=right):
            exponent = Fraction(value(right))
            if exponent.denominator == 1:
                result = value(left) ** int(exponent)
        case ast.BinOp(left=left, op=operation, right=right) if (
            type(operation) in _OPERATORS
        ):
            result = _OPERATORS[type(operation)](value(left), value(right))
    if result is None:
        msg = f"Not a rational expression of the compiler's export: {ast.dump(node)}"
        raise NotImplementedError(msg)
    return result


def julia(node: ast.expr) -> str:
    """Write an expression for exact arithmetic in Nemo.

    Returns:
        Julia expression whose constants are rational numbers.

    Raises:
        NotImplementedError: If the expression is not rational.
    """
    match node:
        case ast.Constant(value=int() | float() as number):
            value = Fraction(str(number))
            return f"QQ({value.numerator}, {value.denominator})"
        case ast.Name(id="t"):
            return "t"
        case ast.Subscript(
            value=ast.Name(id="u" | "p" as vector), slice=ast.Constant(value=int(index))
        ):
            return f"{vector}[{index}]"
        case ast.UnaryOp(op=ast.USub() | ast.UAdd() as sign, operand=operand):
            return f"({'-' if isinstance(sign, ast.USub) else '+'}{julia(operand)})"
        case ast.BinOp(left=left, op=ast.Pow(), right=right):
            exponent = Fraction(evaluate(right, (), (), None))
            if exponent.denominator == 1:
                base = julia(left) if exponent >= 0 else f"inv({julia(left)})"
                return f"({base}^{abs(int(exponent))})"
        case ast.BinOp(left=left, op=operation, right=right) if (
            type(operation) in _SYMBOLS
        ):
            return f"({julia(left)} {_SYMBOLS[type(operation)]} {julia(right)})"
    msg = f"Not a rational expression of the compiler's export: {ast.dump(node)}"
    raise NotImplementedError(msg)


def _reduced(matrix: _Integers) -> tuple[_Integers, list[int]]:
    """Return the nonzero rows of the reduced echelon form and their pivots."""
    matrix = matrix % PRIME
    pivots: list[int] = []
    for column in range(matrix.shape[1]):
        row = len(pivots)
        candidates = np.flatnonzero(matrix[row:, column])
        if not len(candidates):
            continue
        pivot = row + int(candidates[0])
        matrix[[row, pivot]] = matrix[[pivot, row]]
        matrix[row] = matrix[row] * pow(int(matrix[row, column]), -1, PRIME) % PRIME
        factors = matrix[:, column].copy()
        factors[row] = 0
        matrix = (matrix - factors[:, None] * matrix[row] % PRIME) % PRIME
        pivots.append(column)
        if len(pivots) == len(matrix):
            break
    return matrix[: len(pivots)], pivots


@dataclass(frozen=True)
class LocalRank:
    """Which directions the outputs determine at a random point."""

    rank: int
    unknowns: int
    states: tuple[bool, ...]
    parameters: tuple[bool, ...]
    quantities: tuple[bool, ...]


def _expand(
    system: RationalSystem, known: Sequence[int], n_parameters: int, seed: int
) -> tuple[list[Series], int]:
    """Expand the outputs at one random point.

    Returns:
        Series of all outputs, and the number of unknowns.
    """
    n_states = len(system.rates)
    free = [index for index in range(n_states) if index not in known]
    unknowns = len(free) + n_parameters
    # The rank stops growing after one derivative per state and parameter. Known
    # initial values do not shorten this, because they are no outputs.
    length = n_states + system.uses_time() + n_parameters
    rng = np.random.default_rng(seed)
    points = rng.integers(1, PRIME, n_states + n_parameters + 1)

    def start(value: int, direction: int | None) -> _Integers:
        rows = np.zeros((1 + unknowns, length), dtype=np.int64)
        rows[0, 0] = value
        if direction is not None:
            rows[1 + direction, 0] = 1
        return rows

    states = [
        start(int(points[i]), free.index(i) if i in free else None)
        for i in range(n_states)
    ]
    parameters = [
        Series(start(int(points[n_states + i]), len(free) + i))
        for i in range(n_parameters)
    ]
    time = start(int(points[-1]), None)
    time[0, 1:2] = 1

    def evaluated(expression: ast.expr, size: int) -> Series:
        value = evaluate(
            expression,
            [Series(rows[:, :size]) for rows in states],
            [Series(parameter.rows[:, :size]) for parameter in parameters],
            Series(time[:, :size]),
        )
        # The sum also covers a constant expression.
        total: Series = Series(np.zeros((1 + unknowns, size), dtype=np.int64)) + value
        return total

    # Each pass gives the next coefficient of every state.
    for order in range(length - 1):
        rates = [evaluated(rate, order + 1).rows[:, order] for rate in system.rates]
        inverse = pow(order + 1, -1, PRIME)
        for rows, rate in zip(states, rates, strict=True):
            rows[:, order + 1] = rate * inverse % PRIME
    return [evaluated(output, length) for output in system.outputs], unknowns


def local_rank(
    system: RationalSystem,
    *,
    n_parameters: int,
    measured: Sequence[int],
    quantities: Sequence[int],
    known: Sequence[int],
) -> LocalRank:
    """Find what the measured outputs determine up to finitely many values.

    An unlucky random point can only lower the rank, so the largest of three counts.

    Args:
        system: Parsed equations.
        n_parameters: Number of parameters.
        measured: Positions of the measured outputs.
        quantities: Positions of other outputs to ask about, at the initial time.
        known: Positions of states with known initial values.

    Returns:
        Rank and the answer for each state, parameter and quantity.
    """
    expansions: list[tuple[list[Series], int]] = []
    seed = 0
    while len(expansions) < 3:
        try:
            expansions.append(_expand(system, known, n_parameters, seed))
        except SingularPointError:
            if seed > 100:
                raise
        seed += 1
    results = []
    for outputs, unknowns in expansions:
        rows = np.concatenate([outputs[index].rows[1:] for index in measured], axis=1).T
        basis, pivots = _reduced(rows)

        def determined(
            direction: _Integers,
            basis: _Integers = basis,
            pivots: list[int] = pivots,
        ) -> bool:
            for row, pivot in zip(basis, pivots, strict=True):
                direction = (direction - direction[pivot] * row % PRIME) % PRIME
            return not direction.any()

        units = iter(np.eye(unknowns, dtype=np.int64))
        results.append(
            LocalRank(
                rank=len(pivots),
                unknowns=unknowns,
                states=tuple(
                    index in known or determined(next(units))
                    for index in range(len(system.rates))
                ),
                parameters=tuple(determined(unit) for unit in units),
                quantities=tuple(
                    determined(outputs[index].rows[1:, 0]) for index in quantities
                ),
            )
        )
    return max(results, key=lambda result: result.rank)
