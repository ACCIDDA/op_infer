"""Manufactured held-out addressing, carrier, SBC and bounded phase contracts."""

from __future__ import annotations

import importlib
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from op_infer.calibrate import pit
from op_infer.sbc import SBCFit
from tests.test_provenance import provenance

if TYPE_CHECKING:
    from pathlib import Path

    from op_infer.rng import RandomKey

contracts = importlib.import_module("examples.synthetic_heldout_contracts")


def test_all_addressed_keys_and_batch_permutations() -> None:
    """Exact row/draw keys are independent of host grouping and traversal."""
    seen = set()
    for row in range(8):
        for role in ("parameters", "simulation", "conditional"):
            key = contracts.addressed(role, row)
            assert key.index == row
            seen.add(key.model_dump_json())
        for mode in ("primary", "parity"):
            order = [draw for group in contracts.batches(mode) for draw in group]
            assert sorted(order) == list(range(16))
            assert max(map(len, contracts.batches(mode))) == (
                4 if mode == "primary" else 8
            )
            for draw in order:
                for role in ("new_unit_effects", "new_unit_observation"):
                    key = contracts.addressed(role, row, draw)
                    assert key.index == 16 * row + draw
                    seen.add(key.model_dump_json())
    assert len(seen) == 8 * 3 + 8 * 16 * 2
    assert all('"seed":867149' not in value for value in seen)


@pytest.mark.parametrize("identity", [-1, 8, True, 1.0])
def test_bad_row_identity_refused(identity: Any) -> None:  # noqa: ANN401
    """Boolean/floating labels cannot alias one of the eight fixed rows."""
    with pytest.raises(ValueError, match="integer ID"):
        contracts.addressed("parameters", identity)


@pytest.mark.parametrize("draw", [None, -1, 16, True, 1.0])
def test_bad_projection_identity_refused(draw: Any) -> None:  # noqa: ANN401
    """Only the sixteen prospectively selected draw IDs admit projection keys."""
    with pytest.raises(ValueError, match="selected draw"):
        contracts.addressed("new_unit_effects", 0, draw)


def test_exact_carrier_and_explicit_precision_contracts() -> None:
    """Check dtype, shape and signed-zero bytes before conditioning."""
    features = np.asarray([[0.0, 2.0]], dtype=np.float64)
    contracts.require_carrier(features.copy(), features)
    for bad in (
        features.astype(np.float32),
        features.reshape(-1),
        np.asarray([[-0.0, 2.0]]),
    ):
        with pytest.raises(ValueError, match="carrier differs"):
            contracts.require_carrier(bad, features)
    native = np.linspace(-1, 1, 768, dtype=np.float32).reshape(256, 3)
    promoted = contracts.promote_population(native)
    assert promoted.dtype == np.dtype(np.float64)
    assert promoted.astype(np.float32).tobytes() == native.tobytes()
    native[7, 0] = np.nan
    with pytest.raises(ValueError, match="without filtering"):
        contracts.promote_population(native)


def test_phase_failure_preserves_rank_and_fixed_denominators(tmp_path: Path) -> None:
    """Keep completed ranks and every unrun ID after a projection failure."""
    ledger = contracts.PhaseLedger(tmp_path, 0)
    for name in ("generation", "conditioning", "rank"):
        ledger.start(name)
        ledger.finish(name)
    ledger.start("primary/0")
    ledger.close_failure("manufactured projection failure")
    assert len(ledger.entries) == 52
    assert ledger.entries["rank"]["status"] == "completed"
    assert ledger.entries["primary/0"]["status"] == "failed"
    assert ledger.entries["parity/0"]["status"] == "not_run"
    assert ledger.entries["adequacy"]["status"] == "unassessed"
    with pytest.raises(RuntimeError, match="only once"):
        ledger.start("rank")


@pytest.mark.parametrize("outcome", ["completed", "failed_condition", "equal_data"])
def test_captured_sbc_runs_no_generator_and_counts_failed_writes(
    tmp_path: Path, outcome: str
) -> None:
    """Existing serial runner consumes captured data once and preserves midtie ranks."""
    pytest.importorskip("trade_study")
    names = contracts.PLAN["population_names"]
    truth = dict.fromkeys(names, np.float64(0))
    features = np.asarray([[1.0, 2.0]], dtype=np.float64)
    observed = features.copy() if outcome == "equal_data" else features + 100
    count = 0

    def condition(carrier: object, key: RandomKey) -> SBCFit:
        nonlocal count
        count += 1
        contracts.require_carrier(carrier, features)
        contracts.require_key(key, contracts.runner_key("estimator.reporting", 3))
        if outcome == "failed_condition":
            msg = "manufactured conditional refusal"
            raise ValueError(msg)
        draws = np.concatenate(
            (np.zeros(128, dtype=np.float32), np.ones(128, dtype=np.float32))
        )
        return SBCFit(
            dict.fromkeys(names, draws),
            {"adequacy": "unassessed"},
            kind="independent",
            adequate=None,
            effective_sample_size=None,
        )

    result = contracts.prepared_sbc(
        3, truth, features, observed, condition, provenance(), tmp_path / "sbc"
    )
    assert result.requested == result.written == 1
    assert result.resumed == 0
    assert result.failed == (outcome != "completed")
    assert count == (0 if outcome == "equal_data" else 1)
    record = json.loads((tmp_path / "sbc/rep_00000000000000000003.json").read_text())
    if outcome == "completed":
        assert all(record[name]["pit"] == 0.25 for name in names)
        assert record["_fit_diag"]["adequate"] is None
        assert record["_fit_diag"]["draws_used"] == 256
    else:
        assert record["_failed"] is True


@pytest.mark.parametrize("truth", [1.0 - 2**-30, 1.0, 1.0 + 2**-30])
def test_rank_counts_match_pit_adjacent_float32(truth: float) -> None:
    """Float64 truths between float32 values must not become false exact ties."""
    values = np.ones(256, dtype=np.float32)
    counts = contracts.rank_inputs(values, truth)
    assert (counts["strict_less"] + 0.5 * counts["equal"]) / 256 == pit(values, truth)
    assert counts["equal"] == (256 if truth == 1 else 0)


def test_all_new_addresses_disjoint_from_original_bank() -> None:
    """Include held-out observation channels and every selected projection key."""
    for identity in range(8):
        receipt = contracts.disjoint_addresses(identity)
        assert receipt["old_address_count"] == 2053
        assert receipt["address_intersection"] == 0
        keys = receipt["actual_new_keys"]
        assert len(keys) == len({json.dumps(key, sort_keys=True) for key in keys}) == 69
