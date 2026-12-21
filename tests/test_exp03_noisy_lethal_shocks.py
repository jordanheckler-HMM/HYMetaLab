"""Tests for EX03 noisy lethal shocks.

Fast by design: small slices of the sweep, plus consistency checks on the committed
outputs. The full 240-row sweep (with --verify-repeat) is the reproduction command.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.run_exp03_noisy_lethal_shocks as ex  # noqa: E402

RESULTS = ROOT / "results" / "exp03_noisy_lethal_shocks"


def test_required_design_is_240_unique_rows():
    assert len(ex.REQUIRED_KEYS) == 240
    assert ex.REQUIRED_SEEDS == [11, 17, 23, 29, 35, 41, 47, 53, 59, 67]


def test_conditions_differ_only_in_confidence():
    r = np.array([0.0, 0.1, 0.5])
    prior = 0.02
    assert np.allclose(ex.risk_estimate(0.0, r, prior), prior)
    assert np.allclose(ex.risk_estimate(1.0, r, prior), r)
    assert np.allclose(ex.risk_estimate(0.25, r, prior), 0.25 * r + 0.75 * prior)
    with pytest.raises(ValueError):
        ex.risk_estimate(1.5, r, prior)
    cal = {"calibrated_confidence": 0.37}
    assert ex.confidence_for("reactive", cal) == 0.0
    assert ex.confidence_for("calibrated", cal) == 0.37
    assert ex.confidence_for("overconfident", cal) == 1.0


def test_calibration_fit_recovers_known_shrinkage():
    rng = np.random.default_rng(0)
    prior = 0.05
    r = rng.uniform(0.0, 0.3, 200_000)
    # True event probability is halfway between the forecast and the prior.
    outcomes = (rng.random(r.size) < 0.5 * r + 0.5 * prior).astype(float)
    c = ex.fit_calibrated_confidence(r, outcomes, prior)
    assert c == pytest.approx(0.5, abs=0.02)
    assert ex.fit_calibrated_confidence(np.full(10, prior), np.zeros(10), prior) == 0.0
    with pytest.raises(ValueError):
        ex.fit_calibrated_confidence(
            np.array([0.1, np.nan]), np.array([0.0, 1.0]), prior
        )


def test_environment_is_paired_across_conditions_and_noise_levels():
    low = ex.generate_environment(ex.Cell(11, "lethal", "low"), 200, stream=1)
    high = ex.generate_environment(ex.Cell(11, "lethal", "high"), 200, stream=1)
    for key in ("states", "events", "magnitude", "income_noise"):
        assert np.array_equal(low[key], high[key])
    # Same standard-normal draws, different scale.
    z_low = (low["obs"] - low["states"][:, None]) / ex.OBS_SIGMA["low"]
    z_high = (high["obs"] - high["states"][:, None]) / ex.OBS_SIGMA["high"]
    assert np.allclose(z_low, z_high)
    rehearsal = ex.generate_environment(ex.Cell(11, "lethal", "low"), 200, stream=2)
    assert not np.array_equal(rehearsal["obs"], low["obs"])


def test_noisier_observations_lower_calibrated_confidence():
    low = ex.calibration_for(ex.Cell(11, "repeated", "low"))
    high = ex.calibration_for(ex.Cell(11, "repeated", "high"))
    assert 0.0 <= high["calibrated_confidence"] < low["calibrated_confidence"] <= 1.0
    assert high["holdout_brier_calibrated"] <= high["holdout_brier_self_model"]


@pytest.mark.parametrize("stress", ["repeated", "extreme"])
def test_single_run_ledger_closes_and_deaths_are_accounted(stress):
    for cond in ex.EXPERIMENT_CONDITIONS:
        row = ex.run_single_simulation(11, stress, "high", cond)
        assert row["ledger_residual_kJ"] < 1e-6
        dead = row["deaths_shock"] + row["deaths_starvation"]
        assert dead == round((1 - row["survival_rate"]) * ex.N_AGENTS)
        assert 0.0 <= row["alive_fraction"] <= 1.0
        if cond == "reactive":
            assert row["ledger_self_model_kJ"] == 0.0
        else:
            assert row["ledger_self_model_kJ"] > 0.0


def test_mean_energy_counts_dead_agents_as_zero():
    # Shock-killed agents keep their last energy balance internally (for ledger
    # closure), but the all-agent energy endpoint must count every dead agent as 0 kJ.
    row = ex.run_single_simulation(11, "extreme", "low", "reactive")
    assert row["deaths_shock"] > 0
    n_alive = round(row["survival_rate"] * ex.N_AGENTS)
    expected = row["survivor_mean_energy_kJ"] * n_alive / ex.N_AGENTS
    assert row["mean_energy_kJ"] == pytest.approx(expected, abs=1e-9)
    assert row["ledger_residual_kJ"] < 1e-6


def test_reactive_condition_ignores_noise_level():
    a = ex.run_single_simulation(17, "lethal", "low", "reactive")
    b = ex.run_single_simulation(17, "lethal", "high", "reactive")
    for k in (
        "survival_rate",
        "deaths_shock",
        "deaths_starvation",
        "total_damage_taken",
    ):
        assert a[k] == b[k]


def test_self_model_cost_parameter_changes_only_self_model_conditions():
    r0 = ex.run_single_simulation(
        23, "repeated", "low", "reactive", self_model_cost=0.0
    )
    r1 = ex.run_single_simulation(23, "repeated", "low", "reactive")
    assert r0 == r1
    c0 = ex.run_single_simulation(
        23, "repeated", "low", "calibrated", self_model_cost=0.0
    )
    c1 = ex.run_single_simulation(23, "repeated", "low", "calibrated")
    assert c0["ledger_self_model_kJ"] == 0.0 < c1["ledger_self_model_kJ"]
    with pytest.raises(ValueError):
        ex.run_single_simulation(
            23, "repeated", "low", "calibrated", self_model_cost=-1
        )


def test_runs_are_deterministic():
    a = ex.run_sweep([11], ["lethal"], ["high"], ex.EXPERIMENT_CONDITIONS)
    ex._CALIBRATION_CACHE.clear()
    b = ex.run_sweep([11], ["lethal"], ["high"], ex.EXPERIMENT_CONDITIONS)
    assert a == b


def test_verify_repeat_rejects_incomplete_or_duplicated_rows():
    rows = [
        {
            "seed": s,
            "stress": v,
            "noise": n,
            "condition": c,
            "ledger_residual_kJ": 0.0,
            "x": 1.0,
        }
        for (s, v, n, c) in sorted(ex.REQUIRED_KEYS)
    ]
    assert ex.verify_repeat(rows, [dict(r) for r in rows])
    with pytest.raises(ValueError):
        ex.verify_repeat(rows[:-1], rows[:-1])
    with pytest.raises(ValueError):
        ex.verify_repeat(rows[:-1] + rows[:1], rows)
    changed = [dict(r) for r in rows]
    changed[0]["x"] = 2.0
    assert not ex.verify_repeat(rows, changed)


def test_unknown_inputs_rejected():
    with pytest.raises(ValueError):
        ex.run_single_simulation(11, "calm", "low", "bogus")
    with pytest.raises(ValueError):
        ex.run_single_simulation(11, "bogus", "low", "reactive")
    with pytest.raises(ValueError):
        ex.run_single_simulation(11, "calm", "bogus", "reactive")


def test_committed_outputs_are_complete_and_consistent():
    with (RESULTS / "raw_data.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = {(int(r["seed"]), r["stress"], r["noise"], r["condition"]) for r in rows}
    assert len(rows) == 240 and keys == ex.REQUIRED_KEYS
    assert max(float(r["ledger_residual_kJ"]) for r in rows) < 1e-6

    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_rows"] == 240 and summary["verify_repeat"] is True
    assert summary["regime_parameters"] == ex.REGIMES

    # Spot-check that committed rows match the current code exactly.
    fresh = ex.run_single_simulation(41, "lethal", "high", "overconfident")
    saved = next(
        r
        for r in rows
        if (int(r["seed"]), r["stress"], r["noise"], r["condition"])
        == (41, "lethal", "high", "overconfident")
    )
    for k in (
        "survival_rate",
        "deaths_shock",
        "deaths_starvation",
        "total_damage_taken",
    ):
        assert float(saved[k]) == pytest.approx(float(fresh[k]), abs=1e-9)

    effects = json.loads((RESULTS / "paired_effects.json").read_text(encoding="utf-8"))
    assert effects["n_paired_seeds"] == 10 and len(effects["slices"]) == 8
    sens = json.loads(
        (RESULTS / "sensitivity_self_model_cost.json").read_text(encoding="utf-8")
    )
    assert set(sens["by_cost"]) == {"0", "0.04", "0.08"}

    report = (RESULTS / "REPORT.md").read_text(encoding="utf-8")
    for line in summary["findings"]:
        assert line in report
    guardian = json.loads((RESULTS / "guardian_v4.json").read_text(encoding="utf-8"))
    assert guardian["passes_threshold"] is True
