"""Counts of several categories with one total, against independent references."""

from __future__ import annotations

import functools
import importlib
import itertools
import math
from contextlib import ExitStack
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from pydantic import ValidationError
from scipy import stats

from op_infer.observe import IIDObservation, MultinomialObservation
from op_infer.rng import RandomKey, SimulationStreams
from op_infer.simulation import ObservationChannel
from tests.test_simulation import make_model

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from numpy.typing import NDArray

    type Native = tuple[str, Callable[[NDArray[Any]], Any]]

LOGITS = np.array([[0.3, -1.0, 2.0], [5.0, 5.0, 4.0], [-30.0, 0.0, 1.0]])
COUNTS = np.array([[3, 0, 9], [1, 1, 0], [2, 40, 55]])
DTYPES: tuple[Any, ...] = (np.float32, np.float64)
SHARES = np.exp(LOGITS) / np.exp(LOGITS).sum(axis=-1, keepdims=True)


@pytest.fixture(params=["numpy", "jax", "torch"])
def native(request: pytest.FixtureRequest) -> Iterator[Native]:
    """Supply each array library with float64 enabled."""
    name = request.param
    with ExitStack() as stack:
        if name == "jax":
            jax = pytest.importorskip("jax")
            enable = getattr(jax, "enable_x64", None)
            if enable is None:
                enable = importlib.import_module("jax.experimental").enable_x64
            stack.enter_context(enable())
            convert = jax.numpy.asarray
        elif name == "torch":
            convert = pytest.importorskip("torch").as_tensor
        else:
            convert = np.asarray
        yield name, convert


def _host(value: Any) -> NDArray[Any]:  # noqa: ANN401
    return np.asarray(value.detach() if hasattr(value, "detach") else value)


def _gradient(
    name: str, function: Callable[[Any], Any], point: NDArray[np.float64]
) -> NDArray[np.float64]:
    if name == "jax":
        jax = importlib.import_module("jax")
        return np.asarray(jax.grad(lambda x: function(x).sum())(point))
    torch = importlib.import_module("torch")
    x = torch.tensor(point, requires_grad=True)
    return np.asarray(torch.autograd.grad(function(x).sum(), x)[0])


def _rising(a: float, count: int) -> float:
    """Sum the logarithms of a, a + 1, ..., a + count - 1 without log-gamma."""
    return math.fsum(math.log(a + i) for i in range(count))


def _reference(concentration: float) -> NDArray[np.float64]:
    """Evaluate the Dirichlet-multinomial law as an urn."""
    return np.array(
        [
            math.log(math.factorial(sum(row)))
            - math.fsum(math.log(math.factorial(c)) for c in row)
            + math.fsum(
                _rising(concentration * p, c) for p, c in zip(shares, row, strict=True)
            )
            - _rising(concentration, sum(row))
            for shares, row in zip(SHARES, COUNTS.tolist(), strict=True)
        ]
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_scores_match_scipy(native: Native, dtype: str) -> None:
    """Integer and floating counts give one factor per vector."""
    _name, convert = native
    latent = convert(LOGITS.astype(dtype))
    expected = [
        stats.multinomial.logpmf(c, c.sum(), p)
        for c, p in zip(COUNTS, SHARES, strict=True)
    ]
    tolerance = 1e-12 if dtype == "float64" else 1e-5
    for counts in (COUNTS, COUNTS.astype(dtype)):
        actual = _host(MultinomialObservation().log_prob(latent, convert(counts)))
        assert actual.dtype == dtype
        np.testing.assert_allclose(actual, expected, rtol=tolerance)
    shifted = MultinomialObservation().log_prob(latent + 7.0, convert(COUNTS))
    np.testing.assert_allclose(_host(shifted), expected, rtol=tolerance)


@pytest.mark.parametrize("concentration", [1e-6, 0.3, 4.0, 300.0, 1e7, 1e12])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_overdispersed_scores_match_an_urn(
    native: Native, concentration: float, dtype: str
) -> None:
    """There is no loss of accuracy for small or large concentrations."""
    _name, convert = native
    actual = MultinomialObservation(concentration=concentration).log_prob(
        convert(LOGITS.astype(dtype)), convert(COUNTS)
    )
    tolerance = 1e-12 if dtype == "float64" else 2e-5
    np.testing.assert_allclose(
        _host(actual), _reference(concentration), rtol=tolerance, atol=tolerance
    )


@pytest.mark.parametrize("concentration", [None, 1e-3, 2.5])
def test_probabilities_of_all_vectors_sum_to_one(concentration: float | None) -> None:
    """The law is normalized over the vectors with its total."""
    vectors = np.array(
        [c for c in itertools.product(range(8), repeat=3) if sum(c) == 7]
    )
    law = MultinomialObservation(trials=7, concentration=concentration)
    terms = law.log_prob(np.array([0.2, -1.5, 1.0]), vectors)
    np.testing.assert_allclose(np.exp(terms).sum(), 1.0, rtol=1e-13)


@pytest.mark.parametrize(("total", "error"), [(3_000, 1e-3), (1_000_000, 0.3)])
def test_float32_gradients_of_large_totals(
    native: Native, total: int, error: float
) -> None:
    """Terms of the size of the total cancel in gradients with a concentration."""
    name, convert = native
    if name == "numpy":
        return
    law = MultinomialObservation(concentration=1.0)
    counts = convert(np.array([34, 13, 53]) * (total // 100))

    def score(log_spread: Any, latent: Any) -> Any:  # noqa: ANN401
        exp = importlib.import_module("jax.numpy" if name == "jax" else "torch").exp
        return law.log_prob(latent, counts, concentration=exp(log_spread))

    logits = np.array([0.3, -1.0, 0.5])
    for spread in (0.5, 66.0, 3_000.0):
        point = np.log(np.array(spread))
        by_spread, by_latent = (
            [
                _gradient(name, functools.partial(score, latent=convert(z)), x)
                for z, x in ((logits.astype(d), point.astype(d)) for d in DTYPES)
            ],
            [
                _gradient(name, functools.partial(score, convert(x)), z)
                for z, x in ((logits.astype(d), point.astype(d)) for d in DTYPES)
            ],
        )
        assert np.isfinite(_host(score(convert(point), convert(logits))))
        for narrow, wide in (by_spread, by_latent):
            assert np.abs(wide).max() > 0
            assert narrow.dtype == np.float32
            np.testing.assert_allclose(narrow, wide, atol=error, rtol=0)


def test_two_categories_are_the_binomial_laws() -> None:
    """Existing laws are the special case of two categories."""
    share = np.array([0.1, 0.5, 0.93])
    counts = np.array([2, 7, 11])
    latent = np.log(np.stack([share, 1 - share], axis=-1))
    vectors = np.stack([counts, 11 - counts], axis=-1)
    for law, scalar in (
        (
            MultinomialObservation(trials=11),
            IIDObservation(family="binomial", trials=11),
        ),
        (
            MultinomialObservation(trials=11, concentration=3.0),
            IIDObservation(family="beta_binomial", trials=11, concentration=3.0),
        ),
    ):
        np.testing.assert_allclose(
            law.log_prob(latent, vectors), scalar.log_prob(share, counts), rtol=1e-12
        )


def test_gradients_match_finite_differences(native: Native) -> None:
    """Scores of logits and of a sampled concentration are differentiable."""
    name, convert = native
    if name == "numpy":
        return
    step = 1e-5
    spread = np.array([0.4, 7.0, 90.0])
    plain = MultinomialObservation()
    over = MultinomialObservation(concentration=1.0)

    def score(latent: Any, *, sampled: bool, xp: Callable[[Any], Any]) -> Any:  # noqa: ANN401
        if sampled:
            return over.log_prob(latent, xp(COUNTS), concentration=xp(spread))
        return plain.log_prob(latent, xp(COUNTS))

    for sampled in (False, True):
        actual = _gradient(
            name, functools.partial(score, sampled=sampled, xp=convert), LOGITS
        )
        for column in range(3):
            shift = step * np.eye(3)[column]
            above, below = (
                score(LOGITS + sign * shift, sampled=sampled, xp=np.asarray)
                for sign in (1, -1)
            )
            np.testing.assert_allclose(
                actual[:, column], (above - below) / (2 * step), rtol=1e-6, atol=1e-7
            )
    actual = _gradient(
        name,
        lambda k: over.log_prob(convert(LOGITS), convert(COUNTS), concentration=k),
        spread,
    )
    expected = over.log_prob(LOGITS, COUNTS, concentration=spread + step)
    expected = expected - over.log_prob(LOGITS, COUNTS, concentration=spread - step)
    np.testing.assert_allclose(actual, expected / (2 * step), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(("dtype", "unit"), [("float32", 1e-5), ("float64", 1e-14)])
def test_error_grows_with_the_total_as_documented(
    native: Native, dtype: str, unit: float
) -> None:
    """Scores lose absolute accuracy for large totals, and gradients much less."""
    name, convert = native
    latent = np.array([0.3, -1.0, 0.5])
    for total in (3_000, 1_000_000):
        counts = np.array([5, 2, 3]) * (total // 10)
        for concentration in (None, 0.5, 200.0):
            law = MultinomialObservation(concentration=concentration)
            actual = _host(law.log_prob(convert(latent.astype(dtype)), convert(counts)))
            share = np.exp(latent) / np.exp(latent).sum()
            if concentration is None:
                terms = counts * np.log(share)
            else:
                terms = np.array(
                    [
                        math.fsum(np.log(concentration * p + np.arange(c)))
                        for p, c in zip(share, counts, strict=True)
                    ]
                )
            parts = [math.fsum(np.log(np.arange(1, c + 1))) for c in (total, *counts)]
            expected = math.fsum([parts[0], *(-p for p in parts[1:]), *terms])
            if concentration is not None:
                expected -= math.fsum(np.log(concentration + np.arange(total)))
            assert abs(float(actual) - expected) < unit * total
            if name != "numpy" and concentration is None:
                gradient = _gradient(
                    name,
                    functools.partial(law.log_prob, observed=convert(counts)),
                    latent.astype(dtype),
                )
                np.testing.assert_allclose(
                    gradient / total, counts / total - share, atol=1e-6
                )


@pytest.mark.parametrize("concentration", [None, 2.0])
def test_special_vectors(native: Native, concentration: float | None) -> None:
    """Zeros, impossible data and missing vectors have defined factors."""
    name, convert = native
    nan, inf = np.nan, np.inf
    latent = np.array(
        [
            [0.0, 0.0, -inf],  # no count where the probability is zero
            [0.0, 0.0, -inf],  # one count there
            [0.0, 1.0, 2.0],  # no counts at all
            [0.0, 1.0, 2.0],  # negative
            [0.0, 1.0, 2.0],  # fractional
            [0.0, 1.0, 2.0],  # infinite
            [0.0, 1.0, 2.0],  # one category missing
            [0.0, nan, 0.0],
            [0.0, inf, 0.0],
            [-inf, -inf, -inf],
            [nan, nan, nan],  # masked
        ]
    )
    counts = np.array(
        [
            [1.0, 1, 0],
            [1, 0, 1],
            [0, 0, 0],
            [3, -1, 0],
            [0.5, 0.5, 1],
            [inf, 0, 0],
            [1, nan, 1],
            [1, 1, 0],
            [0, 2, 0],
            [0, 0, 0],
            [nan, nan, nan],
        ]
    )
    mask = np.arange(11) < 10
    law = MultinomialObservation(concentration=concentration)

    def score(x: Any) -> Any:  # noqa: ANN401
        return law.log_prob(x, convert(counts), mask=convert(mask))

    # Two draws that differ: probability 1/2, and 1/3 for the urn with a = (1, 1).
    first = math.log(1 / 2 if concentration is None else 1 / 3)
    expected = [first, -inf, 0.0, -inf, -inf, -inf, nan, -inf, -inf, -inf, 0.0]
    np.testing.assert_allclose(_host(score(convert(latent))), expected, atol=1e-14)
    if name != "numpy":
        gradient = _gradient(name, score, latent)
        assert np.isfinite(gradient).all()
        np.testing.assert_array_equal(gradient[[2, 10]], 0.0)
        np.testing.assert_allclose(gradient[0], 0.0, atol=1e-14)


def test_total_and_concentration_of_the_law() -> None:
    """A fixed total makes other totals impossible; overrides must be positive."""
    fixed = MultinomialObservation(trials=12)
    actual = fixed.log_prob(LOGITS, COUNTS)
    assert np.isfinite(actual).tolist() == [True, False, False]
    assert actual[0] == MultinomialObservation().log_prob(LOGITS, COUNTS)[0]
    over = MultinomialObservation(concentration=5.0)
    given = np.array([5.0, 0.0, np.nan])
    actual = over.log_prob(LOGITS, COUNTS, concentration=given)
    assert actual[0] == over.log_prob(LOGITS, COUNTS)[0]
    assert np.isneginf(actual[1:]).all()
    many = over.log_prob(LOGITS[0], COUNTS[0], concentration=np.array([[5.0], [6.0]]))
    assert many.shape == (2, 1)
    wide = np.array([[5.0], [6.0]]) * np.ones(3)
    mask = np.array([[True, False, True], [False, True, True]])
    part = over.log_prob(LOGITS, COUNTS, concentration=wide, mask=mask)
    full = over.log_prob(LOGITS, COUNTS, concentration=wide)
    np.testing.assert_array_equal(part, np.where(mask, full, 0.0))
    with pytest.raises(ValueError, match="needs a law"):
        fixed.log_prob(LOGITS, COUNTS, concentration=given)
    with pytest.raises(TypeError, match="concentration"):
        over.log_prob(LOGITS, COUNTS, concentration=5.0)


def test_inputs_and_identity() -> None:
    """The category axis never broadcasts, and a mask has no category axis."""
    law = MultinomialObservation()
    for latent, counts in (
        (LOGITS, COUNTS[:, :1]),
        (LOGITS[:, :1], COUNTS[:, :1]),
        (np.array(0.0), COUNTS),
        (LOGITS, np.array(3)),
    ):
        with pytest.raises(ValueError, match="categories"):
            law.log_prob(latent, counts)
    for mask in (np.ones((3, 3), dtype=bool), np.ones(3), np.ones((1, 3), dtype=bool)):
        with pytest.raises(ValueError, match="one value per vector"):
            law.log_prob(LOGITS, COUNTS, mask=mask)
    with pytest.raises(TypeError, match="latent"):
        law.log_prob(COUNTS, COUNTS)
    with pytest.raises(TypeError, match="counts"):
        law.log_prob(LOGITS, COUNTS > 0)
    assert law.log_prob(np.zeros((2, 1, 3)), COUNTS).shape == (2, 3)
    laws = [
        law,
        MultinomialObservation(trials=3),
        MultinomialObservation(concentration=2.0),
        MultinomialObservation(concentration=3.0),
    ]
    assert len({item.reference.model_dump_json() for item in laws}) == 4
    for item in laws:
        again = MultinomialObservation.model_validate_json(item.model_dump_json())
        assert again.reference == item.reference
    for bad in (
        {"trials": -1},
        {"trials": 2**53 + 1},
        {"concentration": 0.0},
        {"concentration": 1e13},
    ):
        with pytest.raises(ValidationError):
            MultinomialObservation(**bad)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("concentration", [None, 1e-4, 2.0, 1e12])
def test_samples_follow_the_law_and_can_be_replayed(
    native: Native, concentration: float | None, dtype: str
) -> None:
    """Frequencies of all vectors agree with their probabilities."""
    _name, convert = native
    law = MultinomialObservation(trials=3, concentration=concentration)
    latent = np.array([[0.2, -0.5, -np.inf, 1.0], [np.nan, 0, 0, 0]])
    key = RandomKey(seed=188, stream="cells")
    draws, again = (
        _host(law.sample(convert(latent.astype(dtype)), key, sample_shape=(20000,)))
        for _ in range(2)
    )
    np.testing.assert_array_equal(draws, again)
    assert draws.dtype == dtype
    assert draws.shape == (20000, 2, 4)
    assert np.isnan(draws[:, 1]).all()
    vectors = np.array(
        [c for c in itertools.product(range(4), repeat=4) if sum(c) == 3]
    )
    expected = np.exp(law.log_prob(latent[0], vectors))
    seen = (draws[:, 0, None] == vectors).all(axis=-1).mean(axis=0)
    assert seen.sum() == pytest.approx(1.0)
    error = np.sqrt(expected * (1 - expected) / 20000)
    assert (np.abs(seen - expected) <= 4.5 * error + 1e-4).all()


def test_samples_with_given_totals(native: Native) -> None:
    """Totals may differ between vectors, for laws without their own total."""
    _name, convert = native
    law = MultinomialObservation(concentration=5.0)
    key = RandomKey(seed=1, stream="cells")
    totals = np.array([0, 200, 100_000])
    draws = _host(
        law.sample(convert(LOGITS), key, sample_shape=(50,), totals=convert(totals))
    )
    np.testing.assert_array_equal(draws.sum(axis=-1), np.broadcast_to(totals, (50, 3)))
    assert (draws >= 0).all()
    bad = np.array([-1.0, 1.5, 1e30])
    assert np.isnan(_host(law.sample(convert(LOGITS), key, totals=convert(bad)))).all()
    with pytest.raises(ValueError, match="needs totals"):
        law.sample(convert(LOGITS), key)
    with pytest.raises(ValueError, match="not both"):
        MultinomialObservation(trials=3).sample(
            convert(LOGITS), key, totals=convert(totals)
        )
    with pytest.raises(TypeError, match="totals"):
        law.sample(convert(LOGITS), key, totals=[1, 2, 3])


def test_jax_transformations() -> None:
    """Scores and draws can be compiled and mapped with native keys."""
    jax = pytest.importorskip("jax")
    law = MultinomialObservation(concentration=3.0)
    latent = jax.numpy.asarray(LOGITS, dtype=jax.numpy.float32)
    totals = jax.numpy.asarray([12, 2, 97])
    keys = jax.random.split(jax.random.key(0), 3)
    draw = jax.jit(jax.vmap(lambda x, key, n: law.sample(x, key, totals=n)))
    counts = draw(latent, keys, totals)
    np.testing.assert_array_equal(counts.sum(axis=-1), totals)
    fixed = MultinomialObservation(trials=2**53)
    assert jax.numpy.isneginf(fixed.log_prob(latent, counts)).all()
    mapped = jax.jit(jax.vmap(law.log_prob))(latent, counts)
    np.testing.assert_allclose(mapped, law.log_prob(latent, counts), rtol=1e-5)


def test_channel_simulation_and_scores() -> None:
    """One output with a category axis serves as latent value of a channel."""
    base, design = make_model()
    law = MultinomialObservation(trials=50, concentration=20.0)
    model = replace(base, channels=(ObservationChannel("cells", "signal", law),))
    run = model.sample_numpy(design, SimulationStreams(seed=3, index=0))
    counts = np.asarray(run.measurements["cells"])
    assert counts.shape == (3,)
    assert counts.sum() == 50
    key = RandomKey(seed=1, stream="forward")
    arguments = (run.parameters, design, key, {"cells": counts})
    terms = model.log_prob(*arguments)
    expected = law.log_prob(np.asarray(run.latent["signal"]), counts)
    np.testing.assert_array_equal(_host(terms["cells"]), expected)
    hidden = model.log_prob(*arguments, masks={"cells": np.zeros((), dtype=bool)})
    assert hidden["cells"] == 0.0
