"""Behavioral regression tests for the EX02 shock simulation."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_exp02_self_modeling_shock import (
    EXPERIMENT_CONDITIONS,
    calibration_confidence,
    protection_response,
    REQUIRED_SEEDS,
    REQUIRED_SEVERITIES,
    run_single_simulation,
    run_sweep,
    verify_repeat,
)
from sim_ext.schemas import AgentState, WorldState
from sim_ext.self_modeling import init_self_modeling, step_self_modeling


def test_estimator_state_units_and_energy_debit():
    agents = [AgentState()]
    init_self_modeling(agents, WorldState(), condition="calibrated")
    assert agents[0].self_model["state_estimate"][1] == pytest.approx(1.0)
    before = agents[0].energy_kJ
    stats = step_self_modeling(agents, WorldState(), 1.0)
    assert agents[0].energy_kJ < before
    assert stats["metabolic_debit_total"] > 0


def test_zero_severity_has_no_shock_response_action():
    rows = [run_single_simulation(11, 0.0, c) for c in EXPERIMENT_CONDITIONS]
    assert all(row["protection_actions"] == 0 for row in rows)
    assert all(row["protection_total"] == 0 for row in rows)


def test_condition_changes_actions_and_energy_outcome():
    rows = [run_single_simulation(11, 0.85, c) for c in EXPERIMENT_CONDITIONS]
    by = {r["condition"]: r for r in rows}
    assert by["reactive"]["protection_actions"] == 0
    assert by["calibrated"]["protection_total"] > 0
    assert (
        by["overconfident"]["protection_total"] > by["calibrated"]["protection_total"]
    )
    assert by["calibrated"]["avg_energy_kJ"] != by["reactive"]["avg_energy_kJ"]
    assert by["calibrated"]["avg_energy_kJ"] != by["overconfident"]["avg_energy_kJ"]
    assert by["calibrated"]["holdout_error_mean"] == pytest.approx(
        by["overconfident"]["holdout_error_mean"]
    )
    assert by["calibrated"]["calibration_gap"] < 1e-12
    assert by["overconfident"]["calibration_gap"] > by["calibrated"]["calibration_gap"]


def test_holdout_calibration_and_common_action_equation():
    error = calibration_confidence([0.1, 0.2, 0.3])
    assert error == pytest.approx(0.8)
    assert calibration_confidence([0.0, 1.0, 0.5]) == pytest.approx(0.5)
    assert protection_response(0.4, 0.2) < protection_response(0.9, 0.2)
    assert protection_response(0.4, 0.2) == pytest.approx(0.6 * 0.4 * (0.2 / 0.3))


def test_complete_required_sweep_is_exact_and_finite():
    rows = run_sweep(REQUIRED_SEEDS, REQUIRED_SEVERITIES, EXPERIMENT_CONDITIONS)
    assert len(rows) == 120
    assert {(r["seed"], r["severity"], r["condition"]) for r in rows} == {
        (s, v, c)
        for s in REQUIRED_SEEDS
        for v in REQUIRED_SEVERITIES
        for c in EXPERIMENT_CONDITIONS
    }
    for row in rows:
        for value in row.values():
            if isinstance(value, float):
                assert math.isfinite(value)


def test_repeat_verifier_rejects_missing_duplicate_or_nonfinite_rows():
    rows = run_sweep(REQUIRED_SEEDS, REQUIRED_SEVERITIES, EXPERIMENT_CONDITIONS)
    assert verify_repeat(rows, list(reversed(rows)))
    with pytest.raises(ValueError, match="120"):
        verify_repeat(rows[:-1], rows[:-1])
    broken = [dict(r) for r in rows]
    broken[0]["avg_cci"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        verify_repeat(broken, rows)


def test_seed_pairing_and_external_shock_semantics():
    a = run_single_simulation(17, 0.0, "reactive")
    b = run_single_simulation(17, 0.85, "reactive")
    assert a["shock_type"] == b["shock_type"] == "external"
    assert a["shock_timing"] == b["shock_timing"] == 500
    assert b["avg_cci"] < a["avg_cci"]
    assert b["avg_energy_kJ"] < a["avg_energy_kJ"]


def test_invalid_self_model_configuration_is_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        init_self_modeling([AgentState()], WorldState(), condition="typo")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        init_self_modeling([AgentState()], WorldState(), model_confidence=1.5)
