"""Forward/prior/observation integration with separate randomness and identities."""

import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import stats

from op_infer.forward import CallableForward, ForwardDesign
from op_infer.observe import CensoredNormalObservation, IIDObservation
from op_infer.posterior import ArtifactReference
from op_infer.priors import JointPrior, LogNormal, PriorParameter
from op_infer.rng import RandomKey, SimulationStreams
from op_infer.simulation import ObservationChannel, StatisticalModel
from tests.test_forward import identified_provenance
from tests.test_observe import censored_reference


def _array(value: object) -> NDArray[np.float64]:
    """Assert the NumPy boundary before independent mathematical checks."""
    assert isinstance(value, np.ndarray)
    return value


def make_model() -> tuple[StatisticalModel, ForwardDesign]:
    """Use a positive physical decay rate and an independent Gaussian measurement."""
    prior = JointPrior(
        parameters=(
            PriorParameter(name="rate", distribution=LogNormal(loc=-0.5, scale=0.3)),
        )
    )
    expected = identified_provenance().model_copy(update={"prior": prior.reference})
    times = np.array([0.0, 0.5, 1.0])

    def predict(
        theta: Mapping[str, object], inputs: object, key: RandomKey
    ) -> Mapping[str, object]:
        del key
        return {"signal": np.exp(-_array(theta["rate"]) * _array(inputs))}

    forward = CallableForward(predict, ("rate",), ("signal",), expected)
    model = StatisticalModel(
        forward,
        prior,
        (
            ObservationChannel(
                "sensor", "signal", IIDObservation(family="normal", scale=0.2)
            ),
        ),
    )
    return model, ForwardDesign(expected.design, times)


def test_complete_simulation_and_likelihood_share_one_target() -> None:
    """Analytic decay and Gaussian scoring independently check the composition."""
    model, design = make_model()
    streams = SimulationStreams(seed=73, index=4)
    run = model.sample_numpy(design, streams)
    np.testing.assert_allclose(
        _array(run.latent["signal"]),
        np.exp(-_array(run.parameters["rate"]) * _array(design.inputs)),
    )
    np.testing.assert_array_equal(
        _array(run.measurements["sensor"]),
        _array(model.sample_numpy(design, streams).measurements["sensor"]),
    )
    assert not np.array_equal(
        _array(run.latent["signal"]), _array(run.measurements["sensor"])
    )
    terms = model.log_prob(run.parameters, design, streams.simulation, run.measurements)
    np.testing.assert_allclose(
        _array(terms["sensor"]),
        stats.norm.logpdf(
            _array(run.measurements["sensor"]),
            loc=_array(run.latent["signal"]),
            scale=0.2,
        ),
    )
    assert run.pipeline == model.reference
    changed = replace(
        model,
        channels=(
            ObservationChannel(
                "sensor", "signal", IIDObservation(family="normal", scale=0.3)
            ),
        ),
    )
    assert changed.reference != model.reference


def test_channel_streams_do_not_depend_on_other_channels_or_order() -> None:
    """A new sensor does not change the existing sensor or parameter draws."""
    model, design = make_model()
    other = ObservationChannel(
        "other", "signal", IIDObservation(family="normal", scale=0.5)
    )
    more = replace(model, channels=(other, *model.channels))
    streams = SimulationStreams(seed=73, index=4)
    a = model.sample_numpy(design, streams)
    b = more.sample_numpy(design, streams)
    np.testing.assert_array_equal(
        _array(a.parameters["rate"]), _array(b.parameters["rate"])
    )
    np.testing.assert_array_equal(
        _array(a.measurements["sensor"]), _array(b.measurements["sensor"])
    )
    assert not np.array_equal(
        _array(b.measurements["other"]), _array(b.measurements["sensor"])
    )


def test_mismatched_prior_channel_and_data_fail_before_reuse() -> None:
    """Statistical changes cannot silently inherit an incompatible forward target."""
    model, design = make_model()
    with pytest.raises(ValueError, match="prior identity"):
        replace(
            model,
            prior=JointPrior(
                parameters=(PriorParameter(name="rate", distribution=LogNormal()),)
            ),
        )
    with pytest.raises(ValueError, match="declared latent"):
        replace(
            model,
            channels=(
                ObservationChannel("sensor", "typo", IIDObservation(family="normal")),
            ),
        )
    with pytest.raises(ValueError, match="channel names"):
        model.log_prob(
            {"rate": np.array(0.5)},
            design,
            RandomKey(seed=73, stream="s"),
            {"typo": np.array(1.0)},
        )


# Exact, left, right and interval reports, including infinite limits.
ROUTED: dict[str, NDArray[Any]] = {
    "status": np.array([0, 0, -1, -1, -1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int32),
    "observed": np.array(
        [0.5, -0.2, np.nan, 7.0, np.nan, np.nan, 0.0, np.nan, np.nan, 3.0, 0, 0]
    ),
    "lower": np.array(
        [-0.2, np.nan, 0.6, np.inf, -np.inf, np.nan, 9.0, 1.0, -0.5, -np.inf, 0.4, 0.9]
    ),
    "upper": np.array(
        [np.nan, 1.0, np.nan, 2.0, np.inf, -np.inf, np.inf, 1.3, 0.5, 0.5, np.inf, 1.0]
    ),
}
ASSAY = CensoredNormalObservation(scale=0.5, offset=0.2, slope=2.0)


def make_censored_model() -> tuple[StatisticalModel, ForwardDesign]:
    """Add a censored assay on the same latent signal as the Gaussian sensor."""
    model, design = make_model()
    assay = ObservationChannel("assay", "signal", ASSAY)
    times = np.linspace(0.0, 2.0, ROUTED["status"].size)
    return (
        replace(model, channels=(*model.channels, assay)),
        ForwardDesign(design.reference, times),
    )


def routed_data() -> dict[str, dict[str, object]]:
    """Supply the assay's declared per-cell arrays under its channel name."""
    return {
        "assay": {
            "status": ROUTED["status"],
            "lower_limit": ROUTED["lower"],
            "upper_limit": ROUTED["upper"],
        }
    }


def test_routed_censoring_equals_direct_scoring_per_cell() -> None:
    """A channel passes status and limits to the law, cell for cell."""
    model, design = make_censored_model()
    theta = {"rate": np.array(0.8)}
    key = RandomKey(seed=73, stream="s")
    signal = _array(model.forward(theta, design, key)["signal"])
    observed = {"sensor": signal + 0.1, "assay": ROUTED["observed"]}
    mask = np.ones(signal.shape, dtype=bool)
    mask[3] = False
    terms = model.log_prob(
        theta,
        design,
        key,
        observed,
        masks={"sensor": None, "assay": mask},
        cell_data=routed_data(),
    )
    direct = ASSAY.log_prob(
        signal,
        ROUTED["observed"],
        mask=mask,
        status=ROUTED["status"],
        lower_limit=ROUTED["lower"],
        upper_limit=ROUTED["upper"],
    )
    np.testing.assert_array_equal(_array(terms["assay"]), direct)
    expected = np.where(mask, censored_reference(ROUTED, 0.2 + 2.0 * signal, 0.5), 0)
    np.testing.assert_allclose(_array(terms["assay"]), expected, rtol=1e-10)
    # Infinite limits: certain reports score zero, impossible ones -inf.
    assert _array(terms["assay"])[[4, 5, 6]].tolist() == [-np.inf, 0.0, -np.inf]
    np.testing.assert_array_equal(
        _array(terms["sensor"]),
        IIDObservation(family="normal", scale=0.2).log_prob(signal, signal + 0.1),
    )
    sd = np.full(signal.shape, 0.9)
    data = routed_data()
    data["assay"] = {**data["assay"], "scale": sd}
    scaled = model.log_prob(theta, design, key, observed, cell_data=data)
    np.testing.assert_array_equal(
        _array(scaled["assay"]),
        ASSAY.log_prob(
            signal,
            ROUTED["observed"],
            status=ROUTED["status"],
            lower_limit=ROUTED["lower"],
            upper_limit=ROUTED["upper"],
            scale=sd,
        ),
    )


def test_censored_channel_cannot_be_scored_as_exact_by_omission() -> None:
    """Missing, partial, malformed or misaligned cell data is refused."""
    model, design = make_censored_model()
    theta = {"rate": np.array(0.8)}
    key = RandomKey(seed=73, stream="s")
    signal = _array(model.forward(theta, design, key)["signal"])
    observed = {"sensor": signal, "assay": ROUTED["observed"]}
    with pytest.raises(ValueError, match=r"missing channels \['assay'\]"):
        model.log_prob(theta, design, key, observed)
    with pytest.raises(ValueError, match=r"unexpected channels \['sensor'\]"):
        model.log_prob(
            theta, design, key, observed, cell_data={**routed_data(), "sensor": {}}
        )
    pairs: Any = list(routed_data().items())
    with pytest.raises(TypeError, match="must be a mapping"):
        model.log_prob(theta, design, key, observed, cell_data=pairs)
    plain, plain_design = make_model()
    with pytest.raises(ValueError, match="none declare cell data"):
        plain.log_prob(
            theta,
            plain_design,
            key,
            {"sensor": np.zeros(3)},
            cell_data={"sensor": {}},
        )
    complete = routed_data()["assay"]
    for name in complete:
        partial = {k: v for k, v in complete.items() if k != name}
        with pytest.raises(ValueError, match=rf"missing \['{name}'\]"):
            model.log_prob(theta, design, key, observed, cell_data={"assay": partial})
    with pytest.raises(ValueError, match="unexpected"):
        model.log_prob(
            theta,
            design,
            key,
            observed,
            cell_data={"assay": {**complete, "limit": ROUTED["lower"]}},
        )
    wrong_dtype: list[tuple[str, object]] = [
        ("status", ROUTED["status"].astype(np.float64)),
        ("status", ROUTED["status"] != 0),
        ("lower_limit", np.zeros(signal.shape, dtype=np.int32)),
        ("upper_limit", ROUTED["upper"].tolist()),
    ]
    for name, value in wrong_dtype:
        with pytest.raises(TypeError, match=f"'{name}' must be a native"):
            model.log_prob(
                theta,
                design,
                key,
                observed,
                cell_data={"assay": {**complete, name: value}},
            )
    # Arrays that would broadcast are still refused: shapes must match exactly.
    for value in (ROUTED["lower"][:1], ROUTED["lower"][:-1], ROUTED["lower"][None]):
        with pytest.raises(ValueError, match="selected cells have shape"):
            model.log_prob(
                theta,
                design,
                key,
                observed,
                cell_data={"assay": {**complete, "lower_limit": value}},
            )
    # Cell data recorded for a different selection does not align with this one.
    short, short_design = make_model()
    misaligned = replace(short, channels=(*short.channels, model.channels[1]))
    with pytest.raises(ValueError, match=r"selected cells have shape \(3,\)"):
        misaligned.log_prob(
            theta,
            short_design,
            key,
            {"sensor": np.zeros(3), "assay": np.zeros(3)},
            cell_data=routed_data(),
        )


def test_censored_channel_identity_covers_declaration_not_data() -> None:
    """Pipeline identity records the routed names; data bytes stay outside it."""
    model, _ = make_censored_model()
    channel = json.loads(
        json.dumps(
            {
                "name": "assay",
                "latent_output": "signal",
                "model": ASSAY.reference.model_dump(mode="json"),
                "cell_data": {
                    "required": ASSAY.required_cell_data,
                    "optional": ASSAY.optional_cell_data,
                },
            }
        )
    )
    sensor, _ = make_model()
    payload = {
        "schema_version": 1,
        "forward_provenance": model.forward.provenance.identity,
        "prior": model.prior.reference.model_dump(mode="json"),
        "channels": [
            {
                "name": "sensor",
                "latent_output": "signal",
                "model": sensor.channels[0].model.reference.model_dump(mode="json"),
            },
            channel,
        ],
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    expected = ArtifactReference.from_bytes(encoded, kind="statistical-pipeline-v1")
    assert model.reference == expected
    # Channels without cell data keep their pre-routing identity bytes.
    assert (
        sensor.reference.digest
        == "sha256:862780271330ebca7fd1746a9f19cbb62509f7a4666e28538b8e61a4c87a8fe4"
    )


def test_simulation_refuses_channels_needing_reported_cell_data() -> None:
    """Simulation never returns uncensored draws as if they were reports."""
    model, design = make_censored_model()
    with pytest.raises(ValueError, match=r"\['assay'\] declare per-cell"):
        model.sample_numpy(design, SimulationStreams(seed=73, index=4))


def test_cell_data_declarations_are_checked_at_binding() -> None:
    """Malformed or failing law declarations fail when the channel is declared."""

    class Bad(IIDObservation):
        @property
        def required_cell_data(self) -> dict[str, str]:
            return {"mask": "integral"}

    class Broken(IIDObservation):
        @property
        def required_cell_data(self) -> dict[str, str]:
            raise AttributeError

    with pytest.raises(TypeError, match="cell-data declarations"):
        ObservationChannel("x", "signal", Bad(family="normal"))
    with pytest.raises(AttributeError):
        ObservationChannel("x", "signal", Broken(family="normal"))


def test_simulation_refuses_optional_only_cell_data() -> None:
    """A routed scale could differ from the static sampler, so simulate refuses."""

    class Scaled(IIDObservation):
        @property
        def optional_cell_data(self) -> dict[str, str]:
            return {"scale": "real floating"}

    model, design = make_model()
    scaled = replace(
        model,
        channels=(ObservationChannel("sensor", "signal", Scaled(family="normal")),),
    )
    with pytest.raises(ValueError, match="declare per-cell"):
        scaled.sample_numpy(design, SimulationStreams(seed=73, index=4))
    theta = {"rate": np.array(0.8)}
    key = RandomKey(seed=73, stream="s")
    sd = np.full(3, 0.4)
    terms = scaled.log_prob(
        theta, design, key, {"sensor": np.zeros(3)}, cell_data={"sensor": {"scale": sd}}
    )
    signal = _array(model.forward(theta, design, key)["signal"])
    np.testing.assert_allclose(
        _array(terms["sensor"]), stats.norm.logpdf(0.0, signal, 0.4), rtol=1e-12
    )


def test_jax_routed_censoring_traces_latent_and_scale() -> None:
    """Routed JAX scoring matches direct scoring under jit and value_and_grad."""
    jax = pytest.importorskip("jax")
    xp = pytest.importorskip("jax.numpy")
    enable = getattr(jax, "enable_x64", None)
    if enable is None:
        enable = jax.experimental.enable_x64
    with enable():
        model, design = make_censored_model()

        def predict(
            theta: Mapping[str, object], inputs: object, key: RandomKey
        ) -> Mapping[str, object]:
            del key
            rate: Any = theta["rate"]
            return {"signal": xp.exp(-rate * xp.asarray(inputs))}

        forward = CallableForward(
            predict,
            model.forward.parameter_names,
            model.forward.output_names,
            model.forward.provenance,
        )
        model = replace(model, forward=forward)
        key = RandomKey(seed=73, stream="s")
        native = {k: xp.asarray(v) for k, v in ROUTED.items() if k != "observed"}
        y = xp.asarray(ROUTED["observed"])
        times = xp.asarray(_array(design.inputs))

        def routed(rate: Any, sigma: Any, mask: Any = None) -> Any:  # noqa: ANN401
            terms = model.log_prob(
                {"rate": rate},
                design,
                key,
                {"sensor": xp.zeros_like(y), "assay": y},
                masks={"sensor": None, "assay": mask},
                cell_data={
                    "assay": {
                        "status": native["status"],
                        "lower_limit": native["lower"],
                        "upper_limit": native["upper"],
                        "scale": xp.broadcast_to(sigma, y.shape),
                    }
                },
            )
            return terms["assay"]

        def direct(rate: Any, sigma: Any, mask: Any = None) -> Any:  # noqa: ANN401
            return ASSAY.log_prob(
                xp.exp(-rate * times),
                y,
                mask=mask,
                status=native["status"],
                lower_limit=native["lower"],
                upper_limit=native["upper"],
                scale=xp.broadcast_to(sigma, y.shape),
            )

        rate, sigma = xp.asarray(0.8), xp.asarray(0.7)
        values = np.asarray(jax.jit(routed)(rate, sigma))
        np.testing.assert_array_equal(values, np.asarray(jax.jit(direct)(rate, sigma)))
        np.testing.assert_allclose(
            values,
            censored_reference(
                ROUTED, 0.2 + 2.0 * np.exp(-0.8 * _array(design.inputs)), 0.7
            ),
            rtol=1e-10,
        )
        # Impossible reports are masked so the summed density has finite gradients.
        finite = xp.asarray(np.isfinite(values))

        def total(f: Any) -> Any:  # noqa: ANN401
            return lambda r, s: f(r, s, finite).sum()

        got = jax.jit(jax.value_and_grad(total(routed), argnums=(0, 1)))(rate, sigma)
        want = jax.jit(jax.value_and_grad(total(direct), argnums=(0, 1)))(rate, sigma)
        np.testing.assert_allclose(np.asarray(got[0]), np.asarray(want[0]), rtol=1e-12)
        np.testing.assert_allclose(np.asarray(got[1]), np.asarray(want[1]), rtol=1e-12)
        assert all(np.isfinite(np.asarray(g)) and g != 0 for g in got[1])
