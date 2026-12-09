"""Data-dependent ranks detect ignored observations and retain atom/failure rules."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy.stats import norm

from op_infer.calibrate import aggregate, load_replicates
from op_infer.posterior import LikelihoodTargetReference, Qualification
from op_infer.sbc import SBCDataQuantity, SBCEstimand, SBCFit, run_sbc
from tests.test_provenance import provenance, reference

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from numpy.typing import ArrayLike

    from op_infer.rng import RandomKey

pytest.importorskip("trade_study")


def prior(key: RandomKey) -> Mapping[str, ArrayLike]:
    """Generate the standard-Normal prior with the addressed parameter stream."""
    return {"theta": key.numpy_generator().normal()}


def simulator(theta: Mapping[str, ArrayLike], key: RandomKey) -> ArrayLike:
    """Generate one Normal observation with known unit noise variance."""
    return np.asarray(
        [float(np.asarray(theta["theta"])) + key.numpy_generator().normal()]
    )


def correct(data: ArrayLike, key: RandomKey) -> SBCFit:
    """Draw independently from the conjugate Normal posterior, without fitting."""
    return SBCFit(
        {
            "theta": key.numpy_generator().normal(
                float(np.asarray(data)[0]) / 2, np.sqrt(0.5), 1000
            )
        },
        {},
    )


def ignores_data(data: ArrayLike, key: RandomKey) -> SBCFit:
    """Deliberately return the prior; parameter ranks alone cannot identify it."""
    del data
    return SBCFit(
        {"theta": key.numpy_generator().normal(size=1000)}, {"fault": "data ignored"}
    )


def quantities() -> dict[str, SBCEstimand | SBCDataQuantity]:
    """Declare parameter, data likelihood and tied data-quantity ranks separately."""
    return {
        "theta": SBCEstimand(lambda p: p["theta"], prior_sd=1.0),
        "log_likelihood": SBCDataQuantity(
            lambda p, y: norm.logpdf(np.asarray(y)[0], loc=p["theta"])
        ),
        "constant": SBCDataQuantity(
            lambda p, _y: np.zeros_like(p["theta"]), atoms=True
        ),
    }


def run(directory: Path, *, broken: bool = False, count: int = 1000) -> None:
    """Use one prespecified bank and source-matched analytic target declaration."""
    target = reference("theta~Normal(0,1); y|theta~Normal(theta,1)")
    base = provenance().model_copy(
        update={
            "prior": reference("theta~Normal(0,1)"),
            "design": reference("one scalar observation"),
            "simulator": reference("Normal(theta,1)"),
            "target": LikelihoodTargetReference(
                kind="analytic",
                intended=target,
                evaluated=target,
                qualification=Qualification(
                    status="unqualified",
                    scope=target,
                    reason="Analytic test fixture",
                    evidence=(),
                ),
            ),
            "numerical": None,
            "commit": reference("data-SBC Gaussian/constant/fault fixture-v1"),
            "estimator_settings": reference(
                "1000 iid conjugate-posterior draws; seed71; broken=" + str(broken)
            ),
            "estimator_stage": "exact-reference-control",
        }
    )
    run_sbc(
        prior,
        simulator,
        ignores_data if broken else correct,
        estimands=quantities(),
        observed=np.asarray([1000.0]),
        directory=directory,
        replicate_ids=list(range(count)),
        seed=71,
        provenance=base,
    )


def test_conjugate_data_ranks_and_point_mass_pass_without_fake_contraction(
    tmp_path: Path,
) -> None:
    """Known posterior/data and point-mass ranks pass without fake contraction."""
    run(tmp_path)
    pits, contraction, diag = load_replicates(tmp_path)
    report = aggregate(pits, contraction, n_failed=diag["n_failed"])
    assert not report["underpowered"]
    assert report["n_flagged"] == 0
    assert diag["n_failed"] == 0
    assert set(contraction) == {"theta"}
    assert report["estimands"]["log_likelihood"]["mean_contraction"] is None
    assert report["estimands"]["constant"]["mean_contraction"] is None
    manifest = json.loads((tmp_path / "sbc-manifest.meta").read_text())
    assert manifest["estimands"]["log_likelihood"] == {
        "atoms": False,
        "data_dependent": True,
    }


def test_joint_likelihood_detects_ignored_data_when_parameter_ranks_do_not(
    tmp_path: Path,
) -> None:
    """The fixed negative control distinguishes learning from parameter ranks."""
    run(tmp_path, broken=True)
    pits, contraction, diag = load_replicates(tmp_path)
    report = aggregate(pits, contraction, n_failed=diag["n_failed"])
    assert not report["estimands"]["theta"]["flagged"]
    assert report["estimands"]["log_likelihood"]["flagged"]
    assert not report["estimands"]["constant"]["flagged"]
    assert diag["n_failed"] == 0


@pytest.mark.parametrize("shape", [(2, 2), (7,)])
def test_callback_shape_failures_keep_complete_denominator(
    tmp_path: Path, shape: tuple[int, ...]
) -> None:
    """A bad data-dependent transform cannot disappear or become a finite rank."""
    base = provenance()
    result = run_sbc(
        prior,
        simulator,
        correct,
        estimands={"bad": SBCDataQuantity(lambda _p, _y: np.ones(shape))},
        observed=np.asarray([1000.0]),
        directory=tmp_path,
        replicate_ids=list(range(3)),
        seed=71,
        provenance=base,
    )
    assert result.failed == 3
    pits, _, diag = load_replicates(tmp_path)
    assert not pits
    assert diag["n_failed"] == diag["n_total"] == 3
    result = run_sbc(
        prior,
        simulator,
        correct,
        estimands={"bad": SBCDataQuantity(lambda _p, _y: np.ones(shape))},
        observed=np.asarray([1000.0]),
        directory=tmp_path,
        replicate_ids=list(range(3)),
        seed=71,
        provenance=base,
    )
    assert result.resumed == 3
    assert result.failed == 3


def test_quantity_kind_change_cannot_reuse_a_parameter_bank(tmp_path: Path) -> None:
    """A matching name cannot disguise a changed data-dependent rank contract."""
    run_sbc(
        prior,
        simulator,
        correct,
        estimands={"value": SBCEstimand(lambda p: p["theta"], prior_sd=1.0)},
        observed=np.asarray([0.0]),
        directory=tmp_path,
        replicate_ids=[0],
        seed=71,
        provenance=provenance(),
    )
    with pytest.raises(ValueError, match="provenance/settings mismatch"):
        run_sbc(
            prior,
            simulator,
            correct,
            estimands={"value": SBCDataQuantity(lambda p, _y: p["theta"])},
            observed=np.asarray([0.0]),
            directory=tmp_path,
            replicate_ids=[0],
            seed=71,
            provenance=provenance(),
        )
