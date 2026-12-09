"""Physical-target invariants in the optional end-to-end numerical example."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

from op_infer.posterior import Provenance
from op_infer.rng import RandomKey

pytest.importorskip("op_system")
pytest.importorskip("op_engine")
pytest.importorskip("numpyro")


def test_refinement_changes_execution_but_preserves_physical_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing steps cannot silently change physical data, prior or observations."""
    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.syspath_prepend(str(examples))
    example = runpy.run_path(str(examples / "compiled_inference.py"))
    config = example["settings"](RandomKey(seed=11, stream="control"))
    _, coarse = example["problem"](0.25, config, example["DATA"])
    _, fine = example["problem"](0.0625, config, example["DATA"])
    assert coarse.prior == fine.prior
    assert coarse.design == fine.design
    assert coarse.structural_model == fine.structural_model
    assert coarse.target.intended == fine.target.intended
    assert coarse.numerical.observation == fine.numerical.observation
    assert coarse.numerical.time_mesh != fine.numerical.time_mesh
    assert coarse.target.evaluated != fine.target.evaluated
    assert coarse.numerical.derivative.mode == "discrete_autodiff"
    stochastic = {
        e.kind: e
        for e in coarse.numerical.errors
        if e.kind in {"sampler", "monte_carlo"}
    }
    assert len(stochastic) == 2
    assert all(
        e.status == "specified" and e.controls == config.reference
        for e in stochastic.values()
    )
    with pytest.raises(ValueError, match="Provenance mismatch"):
        Provenance.load_json(coarse.model_dump_json(), expected=fine)
    _, changed = example["problem"](0.0625, config, example["DATA"] + 0.1)
    assert changed.target.intended != fine.target.intended
    assert changed.design != fine.design
