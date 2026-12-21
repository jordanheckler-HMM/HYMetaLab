"""Tests for EX04 adaptive shelter and energy policy.

Fast by design: small slices plus consistency checks on the committed outputs. The full
run (training grid + held-out evaluation, with --verify-repeat) is the reproduction
command.
"""

import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.run_exp03_noisy_lethal_shocks as ex3  # noqa: E402
import scripts.run_exp04_adaptive_shelter_policy as ex  # noqa: E402

RESULTS = ROOT / "results" / "exp04_adaptive_shelter_policy"
EX03_RESULTS = ROOT / "results" / "exp03_noisy_lethal_shocks"


def test_design_is_480_rows_and_seeds_are_disjoint():
    assert len(ex.REQUIRED_KEYS) == 480
    assert ex.TEST_SEEDS == ex3.REQUIRED_SEEDS
    assert not set(ex.TRAIN_SEEDS) & set(ex.TEST_SEEDS)
    assert len(ex.TRAIN_SEEDS) == len(set(ex.TRAIN_SEEDS)) == 10
    assert len(ex.POLICY_GRID) == 3000 == len(set(ex.POLICY_GRID))
    assert ex.FIXED_POLICY in ex.POLICY_GRID


def test_training_refuses_test_seeds():
    with pytest.raises(ValueError):
        ex.tune_all(["calm"], ["low"], ["reactive"], 0.08, seeds=[11, 101])


def test_fixed_policy_shelter_equals_ex03_rule():
    rng = np.random.default_rng(0)
    anticip = rng.uniform(0, 1, (1, 40))
    recent = rng.uniform(0, 0.5, (1, 40))
    energy = rng.uniform(0, 120, (1, 40))
    p = ex.FIXED_POLICY
    got = ex.shelter_action(
        anticip,
        recent,
        energy,
        np.array([[p.gain]]),
        np.array([[p.reactive_gain]]),
        np.array([[p.bias]]),
        np.array([[p.energy_reserve]]),
    )
    want = np.clip(anticip + ex3.REACTIVE_GAIN * recent, 0.0, 1.0)
    assert np.array_equal(got, want)


def test_energy_reserve_scales_shelter_down_when_energy_is_low():
    anticip = np.full((1, 3), 0.8)
    recent = np.zeros((1, 3))
    energy = np.array([[0.0, 15.0, 90.0]])
    got = ex.shelter_action(
        anticip,
        recent,
        energy,
        np.array([[1.0]]),
        np.array([[0.0]]),
        np.array([[0.0]]),
        np.array([[30.0]]),
    )
    assert got[0].tolist() == pytest.approx([0.0, 0.4, 0.8])


@pytest.mark.parametrize(
    "cell",
    [
        (41, "lethal", "high", "overconfident"),
        (11, "extreme", "low", "reactive"),
        (23, "repeated", "high", "calibrated"),
    ],
)
def test_fixed_arm_reproduces_committed_ex03_rows(cell):
    seed, stress, noise, cond = cell
    with (EX03_RESULTS / "raw_data.csv").open(encoding="utf-8") as f:
        saved = next(
            r
            for r in csv.DictReader(f)
            if (int(r["seed"]), r["stress"], r["noise"], r["condition"]) == cell
        )
    res = ex.simulate_policies(seed, stress, noise, cond, [ex.FIXED_POLICY])
    row = ex.rows_from_result(
        res, seed, stress, noise, cond, [ex.FIXED_POLICY], ["fixed"], ex.SELF_MODEL_COST
    )[0]
    for k in ("survival_rate", "deaths_shock", "deaths_starvation"):
        assert float(saved[k]) == row[k]
    for k in (
        "alive_fraction",
        "mean_energy_kJ",
        "total_damage_taken",
        "mean_shelter",
        "ledger_repair_kJ",
    ):
        assert float(saved[k]) == pytest.approx(row[k], abs=1e-9)


def test_batched_policies_do_not_interact():
    policies = [ex.POLICY_GRID[i] for i in (0, 377, 1900, 2999)]
    together = ex.simulate_policies(29, "lethal", "high", "calibrated", policies)
    for i, p in enumerate(policies):
        alone = ex.simulate_policies(29, "lethal", "high", "calibrated", [p])
        assert together["survivors"][i] == alone["survivors"][0]
        assert together["deaths_starvation"][i] == alone["deaths_starvation"][0]
        assert together["total_damage_taken"][i] == pytest.approx(
            alone["total_damage_taken"][0], abs=1e-9
        )


@pytest.mark.parametrize("stress", ["repeated", "extreme"])
def test_ledger_closes_and_dead_agents_count_as_zero(stress):
    policies = ex.POLICY_GRID[::97]
    for cond in ex.CONDITIONS:
        res = ex.simulate_policies(11, stress, "high", cond, policies)
        rows = ex.rows_from_result(
            res, 11, stress, "high", cond, policies, ["x"] * len(policies), 0.08
        )
        for row in rows:
            assert row["ledger_residual_kJ"] < 1e-6
            n_alive = round(row["survival_rate"] * ex.N_AGENTS)
            assert row["deaths_shock"] + row["deaths_starvation"] == 40 - n_alive
            expected = row["survivor_mean_energy_kJ"] * n_alive / ex.N_AGENTS
            assert row["mean_energy_kJ"] == pytest.approx(expected, abs=1e-9)
            assert (row["ledger_self_model_kJ"] == 0.0) == (cond == "reactive")


def test_repair_reserve_blocks_repair_spending():
    lo = ex.Policy(repair_reserve=10.0)
    hi = ex.Policy(repair_reserve=1e9)
    res = ex.simulate_policies(17, "repeated", "low", "reactive", [lo, hi])
    assert res["ledger_totals"]["repair"][0] > 0.0
    assert res["ledger_totals"]["repair"][1] == 0.0


def test_select_policy_is_lexicographic_with_grid_order_ties():
    surv = np.array([5, 7, 7, 7])
    alive = np.array([9.0, 3.0, 4.0, 4.0])
    energy = np.array([1.0, 9.0, 2.0, 2.0])
    assert ex.select_policy(surv, alive, energy) == 2
    energy = np.array([1.0, 9.0, 2.0, 2.5])
    assert ex.select_policy(surv, alive, energy) == 3


def test_tuning_never_loses_to_fixed_rule_on_training_seeds():
    sel = ex.tune_all(["lethal"], ["low"], ["reactive"], 0.08, seeds=[101, 103])
    info = sel[("lethal", "low", "reactive")]
    assert info["train_survival"] >= info["train_survival_fixed"]
    assert info["n_policies"] == len(ex.POLICY_GRID)


def test_unknown_inputs_rejected():
    for args in (
        (11, "calm", "low", "bogus"),
        (11, "bogus", "low", "reactive"),
        (11, "calm", "bogus", "reactive"),
    ):
        with pytest.raises(ValueError):
            ex.simulate_policies(*args, [ex.FIXED_POLICY])
    with pytest.raises(ValueError):
        ex.simulate_policies(11, "calm", "low", "reactive", [ex.FIXED_POLICY], -1.0)
    with pytest.raises(ValueError):
        ex.simulate_policies(11, "calm", "low", "reactive", [])


def test_validate_rows_rejects_incomplete_or_duplicated_rows():
    rows = [
        {
            "seed": s,
            "stress": v,
            "noise": n,
            "condition": c,
            "policy_type": p,
            "ledger_residual_kJ": 0.0,
            "survival_rate": 1.0,
            "deaths_shock": 0,
            "deaths_starvation": 0,
        }
        for (s, v, n, c, p) in sorted(ex.REQUIRED_KEYS)
    ]
    ex.validate_rows(rows)
    with pytest.raises(ValueError):
        ex.validate_rows(rows[:-1])
    with pytest.raises(ValueError):
        ex.validate_rows(rows[:-1] + rows[:1])
    bad = [dict(r) for r in rows]
    bad[0]["deaths_shock"] = 3
    with pytest.raises(ValueError):
        ex.validate_rows(bad)


def test_committed_outputs_are_complete_and_consistent():
    with (RESULTS / "raw_data.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = {
        (int(r["seed"]), r["stress"], r["noise"], r["condition"], r["policy_type"])
        for r in rows
    }
    assert len(rows) == 480 and keys == ex.REQUIRED_KEYS
    assert max(float(r["ledger_residual_kJ"]) for r in rows) < 1e-6

    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_rows"] == 480 and summary["verify_repeat"] is True
    assert summary["regime_parameters"] == ex3.REGIMES
    assert summary["fixed_policy"] == asdict(ex.FIXED_POLICY)

    # Fixed-rule arm equals the committed EX03 results.
    with (EX03_RESULTS / "raw_data.csv").open(encoding="utf-8") as f:
        ex03 = {
            (int(r["seed"]), r["stress"], r["noise"], r["condition"]): r
            for r in csv.DictReader(f)
        }
    for r in rows:
        if r["policy_type"] != "fixed":
            continue
        old = ex03[(int(r["seed"]), r["stress"], r["noise"], r["condition"])]
        for k in ("survival_rate", "deaths_shock", "deaths_starvation"):
            assert float(r[k]) == float(old[k])
        assert float(r["mean_energy_kJ"]) == pytest.approx(
            float(old["mean_energy_kJ"]), abs=1e-9
        )

    # A committed tuned row matches a fresh run of the selected policy.
    selection = json.loads(
        (RESULTS / "selected_policies.json").read_text(encoding="utf-8")
    )
    pol = ex.Policy(**selection["0.08"]["lethal/high/calibrated"]["policy"])
    res = ex.simulate_policies(41, "lethal", "high", "calibrated", [pol])
    saved = next(
        r
        for r in rows
        if (int(r["seed"]), r["stress"], r["noise"], r["condition"], r["policy_type"])
        == (41, "lethal", "high", "calibrated", "tuned")
    )
    assert float(saved["survival_rate"]) == int(res["survivors"][0]) / ex.N_AGENTS
    assert float(saved["total_damage_taken"]) == pytest.approx(
        float(res["total_damage_taken"][0]), abs=1e-9
    )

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
