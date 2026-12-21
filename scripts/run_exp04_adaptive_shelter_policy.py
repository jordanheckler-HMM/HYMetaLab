#!/usr/bin/env python3
"""Reproducible EX04 experiment: adaptive shelter and energy policy under noisy lethal shocks.

Question
--------
EX03 used one fixed shelter rule for every condition. Self-modeling agents cut shock damage
but traded shock deaths for starvation, and pooled survival versus reactive agents was not
distinguishable. EX04 asks: if every condition may *tune* its shelter / energy policy, does
the damage reduction turn into a real survival advantage without starving?

World
-----
Identical to EX03 (imported, not copied): same hazard regimes, observation noise, energy
economy, ledger, initial agents and random streams. The EX03 world was not re-tuned.

Policy family (per agent, applied every step)
--------------------------------------------
    anticip = clip((p_eff - lam_calm) / (lam_storm - lam_calm), 0, 1)        (EX03)
    raw     = clip(gain * anticip + reactive_gain * recent_damage - bias, 0, 1)
    guard   = clip(energy / energy_reserve, 0, 1)   (1 when energy_reserve = 0)
    shelter = raw * guard
    repair only while energy > repair_reserve

The EX03 rule is exactly gain=1, reactive_gain=1.5, bias=0, energy_reserve=0,
repair_reserve=10 (``FIXED_POLICY``); it is a member of the search grid.

Tuning protocol (no test-set peeking)
-------------------------------------
For every (stress regime, noise level, condition, self-model cost) the whole grid is
scored on 10 independent TRAINING seeds (disjoint from the 10 EX03 test seeds). The
policy with the most training survivors wins; ties go to more agent-time alive, then
higher mean final energy, then grid order. Only the selected policy is then evaluated on
the held-out paired TEST seeds, next to the EX03 fixed rule.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.run_exp03_noisy_lethal_shocks as ex3  # noqa: E402

TEST_SEEDS = list(ex3.REQUIRED_SEEDS)
TRAIN_SEEDS = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149]
STRESS_REGIMES = list(ex3.STRESS_REGIMES)
NOISE_LEVELS = list(ex3.NOISE_LEVELS)
CONDITIONS = list(ex3.EXPERIMENT_CONDITIONS)
POLICY_TYPES = ["fixed", "tuned"]
N_AGENTS = ex3.N_AGENTS
TIMESTEPS = ex3.TIMESTEPS
SELF_MODEL_COST = ex3.SELF_MODEL_COST
SENSITIVITY_COSTS = (0.0, 0.04, SELF_MODEL_COST)


@dataclass(frozen=True)
class Policy:
    gain: float = 1.0
    reactive_gain: float = ex3.REACTIVE_GAIN
    bias: float = 0.0
    energy_reserve: float = 0.0
    repair_reserve: float = ex3.REPAIR_RESERVE


FIXED_POLICY = Policy()
POLICY_FIELDS = tuple(f.name for f in fields(Policy))
POLICY_GRID_AXES = {
    "gain": (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0),
    "reactive_gain": (0.0, 0.75, 1.5, 3.0, 5.0),
    "bias": (-0.1, 0.0, 0.1, 0.25, 0.4),
    "energy_reserve": (0.0, 5.0, 15.0, 30.0, 60.0),
    "repair_reserve": (10.0, 30.0, 60.0),
}
# Grid history (training seeds only, before any test-seed evaluation of a tuned policy):
# a first 1,152-policy grid (gain <= 3, reactive_gain <= 3, bias <= 0.25,
# energy_reserve in {0, 15, 30, 60}) put many winners on its edges, so it was widened
# once to this 3,000-policy grid. GRID_HISTORY records that in the outputs.
GRID_HISTORY = (
    "widened once after a training-seed-only look found winners on the edges of a "
    "1,152-policy grid; no test-seed evaluation of a tuned policy had been run"
)
assert tuple(POLICY_GRID_AXES) == POLICY_FIELDS
POLICY_GRID = [
    Policy(**dict(zip(POLICY_FIELDS, values)))
    for values in itertools.product(*POLICY_GRID_AXES.values())
]
assert FIXED_POLICY in POLICY_GRID


def shelter_action(
    anticip: np.ndarray,
    recent_damage: np.ndarray,
    energy: np.ndarray,
    gain: np.ndarray,
    reactive_gain: np.ndarray,
    bias: np.ndarray,
    energy_reserve: np.ndarray,
) -> np.ndarray:
    """Parametrized shelter rule. With FIXED_POLICY it equals EX03's rule bit for bit."""
    raw = np.clip(gain * anticip + reactive_gain * recent_damage - bias, 0.0, 1.0)
    has_reserve = energy_reserve > 0.0
    safe_reserve = np.where(has_reserve, energy_reserve, 1.0)
    guard = np.where(has_reserve, np.clip(energy / safe_reserve, 0.0, 1.0), 1.0)
    return raw * guard


def _check_inputs(stress: str, noise: str, condition: str, cost: float) -> None:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    if stress not in ex3.REGIMES:
        raise ValueError(f"unknown stress regime: {stress}")
    if noise not in ex3.OBS_SIGMA:
        raise ValueError(f"unknown noise level: {noise}")
    if cost < 0:
        raise ValueError("self_model_cost must be non-negative")


def simulate_policies(
    seed: int,
    stress: str,
    noise: str,
    condition: str,
    policies: list[Policy],
    self_model_cost: float = SELF_MODEL_COST,
) -> dict:
    """Run P policies side by side on one paired EX03 world history.

    Every policy sees the identical environment, initial agents and self-model forecast
    (the forecast depends only on the agent's observations, not on its action). Returns
    per-policy metric arrays of length P.
    """
    _check_inputs(stress, noise, condition, self_model_cost)
    if not policies:
        raise ValueError("need at least one policy")
    cell = ex3.Cell(int(seed), stress, noise)
    regime = ex3.REGIMES[stress]
    calibration = ex3.calibration_for(cell)
    confidence = ex3.confidence_for(condition, calibration)
    uses_self_model = condition != "reactive"
    prior = ex3.base_rate(regime)
    env = ex3.generate_environment(cell, TIMESTEPS, stream=1)

    n_pol = len(policies)
    shape = (n_pol, N_AGENTS)

    def col(name: str) -> np.ndarray:
        return np.array([getattr(p, name) for p in policies], dtype=float)[:, None]

    gain, reactive_gain, bias = col("gain"), col("reactive_gain"), col("bias")
    energy_reserve, repair_reserve = col("energy_reserve"), col("repair_reserve")

    h0, e0 = ex3.initial_agents(seed)
    health = np.tile(h0, (n_pol, 1))
    energy = np.tile(e0, (n_pol, 1))
    energy0 = energy.copy()
    alive = np.ones(shape, dtype=bool)
    shock_dead = np.zeros(shape, dtype=bool)
    starve_dead = np.zeros(shape, dtype=bool)
    alive_steps = np.zeros(shape)
    recent_damage = np.zeros(shape)
    ledger = {k: np.zeros(shape) for k in ex3.LEDGER_KEYS}
    filt = ex3.HazardFilter(regime, N_AGENTS)
    model_cost_value = self_model_cost if uses_self_model else 0.0

    shelter_sum = np.zeros(n_pol)
    live_n = np.zeros(n_pol)
    brier_sum = np.zeros(n_pol)
    risk_sum = np.zeros(n_pol)
    damage_taken = np.zeros(n_pol)

    for t in range(TIMESTEPS):
        forecast = filt.update(env["obs"][t])
        p_eff = ex3.risk_estimate(confidence, forecast, prior)
        anticip = ex3.anticipatory_shelter(p_eff, regime)[None, :]
        shelter = shelter_action(
            anticip, recent_damage, energy, gain, reactive_gain, bias, energy_reserve
        )
        event = bool(env["events"][t])

        live = alive.copy()
        if not live.any():
            break
        alive_steps[live] += 1
        shelter_sum += np.where(live, shelter, 0.0).sum(axis=1)
        live_n += live.sum(axis=1)
        brier_sum += np.where(live, (p_eff[None, :] - float(event)) ** 2, 0.0).sum(
            axis=1
        )
        risk_sum += np.where(live, p_eff[None, :], 0.0).sum(axis=1)

        income = np.maximum(
            0.0,
            ex3.INCOME_BASE
            * (1.0 - ex3.INCOME_SHELTER_PENALTY * shelter)
            * (1.0 + ex3.INCOME_NOISE * env["income_noise"][t][None, :]),
        )
        shelter_cost = ex3.SHELTER_COST * shelter
        model_cost = np.full(shape, model_cost_value)
        repair_health = np.where(
            (health < 1.0) & (energy > repair_reserve),
            np.minimum(ex3.REPAIR_RATE, 1.0 - health),
            0.0,
        )
        repair_cost = ex3.REPAIR_COST_PER_HEALTH * repair_health
        if event:
            exposure = 1.0 - ex3.SHELTER_PROTECTION * shelter
            hit = env["magnitude"][t][None, :] * exposure
            shock_energy = ex3.SHOCK_ENERGY_PER_DAMAGE * hit
        else:
            hit = np.zeros(shape)
            shock_energy = np.zeros(shape)

        income = np.where(live, income, 0.0)
        shelter_cost = np.where(live, shelter_cost, 0.0)
        model_cost = np.where(live, model_cost, 0.0)
        metabolism = np.where(live, ex3.METABOLISM, 0.0)
        repair_health = np.where(live, repair_health, 0.0)
        repair_cost = np.where(live, repair_cost, 0.0)
        hit = np.where(live, hit, 0.0)
        shock_energy = np.where(live, shock_energy, 0.0)

        ledger["income"] += income
        ledger["metabolism"] += metabolism
        ledger["shelter"] += shelter_cost
        ledger["self_model"] += model_cost
        ledger["repair"] += repair_cost
        ledger["shock_energy"] += shock_energy

        energy = (
            energy
            + income
            - metabolism
            - shelter_cost
            - model_cost
            - repair_cost
            - shock_energy
        )
        health = np.minimum(1.0, health + repair_health) - hit
        damage_taken += hit.sum(axis=1)
        recent_damage = ex3.RECENT_DAMAGE_DECAY * recent_damage + hit

        starved = live & (energy <= 0.0)
        ledger["unpaid_deficit"] += np.where(starved, -energy, 0.0)
        energy = np.where(starved, 0.0, energy)
        killed = live & (health <= 0.0)
        health = np.maximum(health, 0.0)
        shock_dead |= killed
        starve_dead |= starved & ~killed
        alive = live & ~(killed | starved)

    net = (
        ledger["income"]
        - ledger["metabolism"]
        - ledger["shelter"]
        - ledger["self_model"]
        - ledger["repair"]
        - ledger["shock_energy"]
        + ledger["unpaid_deficit"]
    )
    n_alive = alive.sum(axis=1)
    safe_alive = np.maximum(n_alive, 1)
    safe_live_n = np.maximum(live_n, 1)
    return {
        "confidence": float(confidence),
        "calibration": calibration,
        "uses_self_model": uses_self_model,
        "shock_events": int(env["events"].sum()),
        "storm_fraction": float(env["states"].mean()),
        "survivors": n_alive,
        "deaths_shock": (shock_dead & ~alive).sum(axis=1),
        "deaths_starvation": (starve_dead & ~alive).sum(axis=1),
        "alive_steps": alive_steps.sum(axis=1),
        "survivor_mean_health": np.where(
            n_alive > 0, np.where(alive, health, 0.0).sum(axis=1) / safe_alive, 0.0
        ),
        "survivor_mean_energy_kJ": np.where(
            n_alive > 0, np.where(alive, energy, 0.0).sum(axis=1) / safe_alive, 0.0
        ),
        "mean_energy_kJ": np.where(alive, energy, 0.0).mean(axis=1),
        "mean_shelter": np.where(live_n > 0, shelter_sum / safe_live_n, 0.0),
        "test_brier": np.where(live_n > 0, brier_sum / safe_live_n, 0.0),
        "test_mean_risk_estimate": np.where(live_n > 0, risk_sum / safe_live_n, 0.0),
        "total_damage_taken": damage_taken,
        "ledger_totals": {k: v.sum(axis=1) for k, v in ledger.items()},
        "ledger_residual_kJ": np.max(np.abs(energy0 + net - energy), axis=1),
    }


def rows_from_result(
    result: dict,
    seed: int,
    stress: str,
    noise: str,
    condition: str,
    policies: list[Policy],
    policy_types: list[str],
    self_model_cost: float,
) -> list[dict]:
    rows = []
    cal = result["calibration"]
    for i, (policy, ptype) in enumerate(zip(policies, policy_types)):
        row = {
            "seed": int(seed),
            "stress": stress,
            "noise": noise,
            "condition": condition,
            "policy_type": ptype,
            **{f"policy_{k}": float(v) for k, v in asdict(policy).items()},
            "obs_sigma": ex3.OBS_SIGMA[noise],
            "model_sigma": ex3.MODEL_SIGMA,
            "confidence_parameter": result["confidence"],
            "self_model_cost_kJ_per_step": float(
                self_model_cost if result["uses_self_model"] else 0.0
            ),
            "calibrated_confidence": float(cal["calibrated_confidence"]),
            "shock_events": result["shock_events"],
            "storm_fraction": result["storm_fraction"],
            "survival_rate": int(result["survivors"][i]) / N_AGENTS,
            "deaths_shock": int(result["deaths_shock"][i]),
            "deaths_starvation": int(result["deaths_starvation"][i]),
            "alive_fraction": float(result["alive_steps"][i] / (N_AGENTS * TIMESTEPS)),
            "survivor_mean_health": float(result["survivor_mean_health"][i]),
            "survivor_mean_energy_kJ": float(result["survivor_mean_energy_kJ"][i]),
            "mean_energy_kJ": float(result["mean_energy_kJ"][i]),
            "mean_shelter": float(result["mean_shelter"][i]),
            "test_brier": float(result["test_brier"][i]),
            "test_mean_risk_estimate": float(result["test_mean_risk_estimate"][i]),
            "total_damage_taken": float(result["total_damage_taken"][i]),
            **{
                f"ledger_{k}_kJ": float(v[i])
                for k, v in result["ledger_totals"].items()
            },
            "ledger_residual_kJ": float(result["ledger_residual_kJ"][i]),
            "n_agents": N_AGENTS,
            "timesteps": TIMESTEPS,
        }
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- tuning


def _score_task(args: tuple) -> tuple:
    seed, stress, noise, condition, cost = args
    res = simulate_policies(seed, stress, noise, condition, POLICY_GRID, cost)
    if float(np.max(res["ledger_residual_kJ"])) > 1e-6:
        raise ValueError(f"ledger does not close in training run {args}")
    return (
        args,
        res["survivors"].astype(np.int64),
        res["alive_steps"],
        res["mean_energy_kJ"],
    )


def select_policy(
    survivors: np.ndarray, alive_steps: np.ndarray, mean_energy: np.ndarray
) -> int:
    """Lexicographic best: survivors, then agent-time alive, then energy, then grid order."""
    order = np.lexsort((-mean_energy, -alive_steps, -survivors))
    return int(order[0])


def tune_all(
    stresses: Iterable[str],
    noises: Iterable[str],
    conditions: Iterable[str],
    cost: float,
    seeds: list[int] = TRAIN_SEEDS,
    workers: int = 1,
) -> dict:
    """Pick one policy per (stress, noise, condition) using TRAINING seeds only."""
    if set(seeds) & set(TEST_SEEDS):
        raise ValueError("training seeds must be disjoint from test seeds")
    cells = [(v, n, c) for v in stresses for n in noises for c in conditions]
    tasks = [(s, v, n, c, cost) for (v, n, c) in cells for s in seeds]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_score_task, tasks, chunksize=1))
    else:
        results = [_score_task(t) for t in tasks]
    agg: dict = {}
    for (s, v, n, c, _), surv, alive_steps, energy in results:
        a = agg.setdefault((v, n, c), [0, 0.0, 0.0])
        a[0] = a[0] + surv
        a[1] = a[1] + alive_steps
        a[2] = a[2] + energy
    fixed_idx = POLICY_GRID.index(FIXED_POLICY)
    out = {}
    denom_agents = N_AGENTS * len(seeds)
    for v, n, c in cells:
        surv, alive_steps, energy = agg[(v, n, c)]
        best = select_policy(surv, alive_steps, energy)
        out[(v, n, c)] = {
            "policy": POLICY_GRID[best],
            "train_survival": float(surv[best] / denom_agents),
            "train_survival_fixed": float(surv[fixed_idx] / denom_agents),
            "train_mean_energy_kJ": float(energy[best] / len(seeds)),
            "n_policies_tied_on_survival": int(np.sum(surv == surv[best])),
            "n_policies": len(POLICY_GRID),
        }
    return out


# ------------------------------------------------------------------------ evaluation


def evaluate(
    tuned: dict,
    seeds: list[int],
    stresses: Iterable[str],
    noises: Iterable[str],
    conditions: Iterable[str],
    cost: float,
) -> list[dict]:
    """Held-out evaluation: EX03 fixed rule and the tuned rule on the same test worlds."""
    rows: list[dict] = []
    for s in seeds:
        for v in stresses:
            for n in noises:
                for c in conditions:
                    policies = [FIXED_POLICY, tuned[(v, n, c)]["policy"]]
                    res = simulate_policies(s, v, n, c, policies, cost)
                    rows += rows_from_result(
                        res, s, v, n, c, policies, POLICY_TYPES, cost
                    )
    return _canonical(rows)


def _key(row: dict) -> tuple:
    return (
        row["seed"],
        row["stress"],
        row["noise"],
        row["condition"],
        row["policy_type"],
    )


def _canonical(rows: Iterable[dict]) -> list[dict]:
    normalized = sorted((dict(r) for r in rows), key=_key)
    for row in normalized:
        for key, value in row.items():
            if isinstance(value, (float, np.floating)):
                if not math.isfinite(float(value)):
                    raise ValueError(f"non-finite value in row {_key(row)}: {key}")
                row[key] = round(float(value), 12)
    return normalized


REQUIRED_KEYS = {
    (s, v, n, c, p)
    for s in TEST_SEEDS
    for v in STRESS_REGIMES
    for n in NOISE_LEVELS
    for c in CONDITIONS
    for p in POLICY_TYPES
}


def validate_rows(rows: list[dict]) -> None:
    keys = [_key(r) for r in rows]
    if len(rows) != len(REQUIRED_KEYS) or len(set(keys)) != len(keys):
        raise ValueError(f"expected {len(REQUIRED_KEYS)} unique rows, got {len(rows)}")
    if set(keys) != REQUIRED_KEYS:
        raise ValueError("row keys do not match the required design")
    for row in rows:
        if row["ledger_residual_kJ"] > 1e-6:
            raise ValueError(f"energy ledger does not close for row {_key(row)}")
        if row["deaths_shock"] + row["deaths_starvation"] != round(
            (1.0 - row["survival_rate"]) * N_AGENTS
        ):
            raise ValueError(f"death accounting mismatch for row {_key(row)}")


def verify_repeat(first: dict, second: dict) -> bool:
    validate_rows(first["rows"])
    validate_rows(second["rows"])
    return _canonical(first["rows"]) == _canonical(second["rows"]) and json.dumps(
        first["selection"], sort_keys=True
    ) == json.dumps(second["selection"], sort_keys=True)


# ------------------------------------------------------------------------ statistics

ARMS = [(c, p) for c in CONDITIONS for p in POLICY_TYPES]
CONTRASTS = (
    (("reactive", "tuned"), ("reactive", "fixed"), "reactive_tuned_minus_fixed"),
    (("calibrated", "tuned"), ("calibrated", "fixed"), "calibrated_tuned_minus_fixed"),
    (
        ("overconfident", "tuned"),
        ("overconfident", "fixed"),
        "overconfident_tuned_minus_fixed",
    ),
    (
        ("calibrated", "fixed"),
        ("reactive", "fixed"),
        "fixed_calibrated_minus_reactive",
    ),
    (
        ("calibrated", "tuned"),
        ("reactive", "tuned"),
        "tuned_calibrated_minus_reactive",
    ),
    (
        ("overconfident", "tuned"),
        ("reactive", "tuned"),
        "tuned_overconfident_minus_reactive",
    ),
    (
        ("calibrated", "tuned"),
        ("overconfident", "tuned"),
        "tuned_calibrated_minus_overconfident",
    ),
)
ENDPOINTS = (
    "survival_rate",
    "alive_fraction",
    "survivor_mean_health",
    "mean_energy_kJ",
    "total_damage_taken",
    "deaths_shock",
    "deaths_starvation",
)


def _by(rows: list[dict]) -> dict:
    return {_key(r): r for r in rows}


def paired_effects(rows: list[dict], seeds: list[int]) -> dict:
    by = _by(rows)
    out: dict = {
        "n_paired_seeds": len(seeds),
        "interval": "two-sided 95% t interval across 10 seed-level paired differences (df=9; t*=2.262157)",
        "interpretation": "descriptive uncertainty only; fixed seed set; no significance claims",
        "slices": {},
        "pooled": {},
    }
    for v in STRESS_REGIMES:
        for n in NOISE_LEVELS:
            label = f"{v}/{n}"
            out["slices"][label] = {}
            for left, right, name in CONTRASTS:
                out["slices"][label][name] = {
                    ep: ex3._t_interval(
                        [
                            by[(s, v, n, *left)][ep] - by[(s, v, n, *right)][ep]
                            for s in seeds
                        ]
                    )
                    for ep in ENDPOINTS
                }
    for left, right, name in CONTRASTS:
        out["pooled"][name] = {
            ep: ex3._t_interval(
                [
                    statistics.mean(
                        by[(s, v, n, *left)][ep] - by[(s, v, n, *right)][ep]
                        for v in STRESS_REGIMES
                        for n in NOISE_LEVELS
                    )
                    for s in seeds
                ]
            )
            for ep in ENDPOINTS
        }
    return out


def _pooled(by: dict, seeds, left, right, ep="survival_rate") -> dict:
    return ex3._t_interval(
        [
            statistics.mean(
                by[(s, v, n, *left)][ep] - by[(s, v, n, *right)][ep]
                for v in STRESS_REGIMES
                for n in NOISE_LEVELS
            )
            for s in seeds
        ]
    )


def _selection_json(selection: dict) -> dict:
    return {
        f"{v}/{n}/{c}": {**info, "policy": asdict(info["policy"])}
        for (v, n, c), info in sorted(selection.items())
    }


def run_experiment(workers: int = 1, include_sensitivity: bool = True) -> dict:
    """Tune on training seeds, then evaluate on the held-out EX03 test seeds."""
    ex3._CALIBRATION_CACHE.clear()
    selection = tune_all(
        STRESS_REGIMES, NOISE_LEVELS, CONDITIONS, SELF_MODEL_COST, workers=workers
    )
    rows = evaluate(
        selection, TEST_SEEDS, STRESS_REGIMES, NOISE_LEVELS, CONDITIONS, SELF_MODEL_COST
    )
    validate_rows(rows)
    out = {
        "rows": rows,
        "selection": {f"{SELF_MODEL_COST:g}": _selection_json(selection)},
    }
    if include_sensitivity:
        sens_rows = {}
        for cost in SENSITIVITY_COSTS:
            if cost == SELF_MODEL_COST:
                continue
            sel = tune_all(
                STRESS_REGIMES,
                NOISE_LEVELS,
                ["calibrated", "overconfident"],
                cost,
                workers=workers,
            )
            out["selection"][f"{cost:g}"] = _selection_json(sel)
            sens_rows[f"{cost:g}"] = evaluate(
                sel,
                TEST_SEEDS,
                STRESS_REGIMES,
                NOISE_LEVELS,
                ["calibrated", "overconfident"],
                cost,
            )
        out["sensitivity_rows"] = sens_rows
    return out


def cost_sensitivity(result: dict) -> dict:
    """Pooled survival contrasts with self-modelers re-tuned at each self-model cost."""
    primary = _by(result["rows"])
    seeds = TEST_SEEDS
    out: dict = {
        "note": (
            "robustness check: calibrated and overconfident policies are re-tuned on the "
            "training seeds at each self-model cost and evaluated on the test seeds; the "
            "reactive arm does not pay this cost, so its primary rows are reused. "
            f"Primary cost is {SELF_MODEL_COST} kJ/step."
        ),
        "costs_kJ_per_step": list(SENSITIVITY_COSTS),
        "by_cost": {},
    }
    for cost in SENSITIVITY_COSTS:
        label = f"{cost:g}"
        if cost == SELF_MODEL_COST:
            by = primary
        else:
            by = dict(primary)
            by.update(_by(result["sensitivity_rows"][label]))
        out["by_cost"][label] = {
            "tuned_calibrated_minus_reactive": _pooled(
                by, seeds, ("calibrated", "tuned"), ("reactive", "tuned")
            ),
            "tuned_overconfident_minus_reactive": _pooled(
                by, seeds, ("overconfident", "tuned"), ("reactive", "tuned")
            ),
            "fixed_calibrated_minus_reactive": _pooled(
                by, seeds, ("calibrated", "fixed"), ("reactive", "fixed")
            ),
            "calibrated_tuned_minus_fixed": _pooled(
                by, seeds, ("calibrated", "tuned"), ("calibrated", "fixed")
            ),
        }
    return out


# ---------------------------------------------------------------------------- report

_fmt_ci = ex3._fmt_ci
_excludes_zero = ex3._excludes_zero


def slice_means(rows: list[dict]) -> dict:
    numeric = [
        k
        for k, v in rows[0].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and k != "seed"
    ]
    out: dict = {}
    for v in STRESS_REGIMES:
        for n in NOISE_LEVELS:
            out[f"{v}/{n}"] = {}
            for c, p in ARMS:
                sel = [
                    r
                    for r in rows
                    if r["stress"] == v
                    and r["noise"] == n
                    and r["condition"] == c
                    and r["policy_type"] == p
                ]
                out[f"{v}/{n}"][f"{c}/{p}"] = {
                    k: statistics.mean(r[k] for r in sel) for k in numeric
                }
    return out


def _deaths(cm: dict, arm: str) -> tuple[float, float]:
    return (
        statistics.mean(cm[k][arm]["deaths_shock"] for k in cm),
        statistics.mean(cm[k][arm]["deaths_starvation"] for k in cm),
    )


def _slice_signs(effects: dict, label: str, ep: str = "survival_rate") -> tuple:
    pos, neg, null = [], [], []
    for slice_label, s in effects["slices"].items():
        d = _excludes_zero(s[label][ep])
        (pos if d > 0 else neg if d < 0 else null).append(f"`{slice_label}`")
    return pos, neg, null


def _on_grid_edge(policy: dict) -> bool:
    """True if a selected policy sits on a boundary of the search grid."""
    for k in ("gain", "reactive_gain", "bias"):
        axis = POLICY_GRID_AXES[k]
        if policy[k] in (min(axis), max(axis)):
            return True
    nonzero = [x for x in POLICY_GRID_AXES["energy_reserve"] if x > 0]
    return policy["energy_reserve"] in (min(nonzero), max(nonzero))


def derive_findings(summary: dict, effects: dict, sensitivity: dict) -> list[str]:
    """Plain-language findings generated from the numbers (no hand-written claims)."""
    out = []
    cm = summary["slice_means"]
    n_slices = len(effects["slices"])
    sel = summary["selection"][f"{SELF_MODEL_COST:g}"]
    n_changed = sum(
        1 for info in sel.values() if info["policy"] != asdict(FIXED_POLICY)
    )
    out.append(
        f"- Tuning picked a policy different from the EX03 fixed rule in {n_changed} of "
        f"{len(sel)} condition-slices (grid of {len(POLICY_GRID)} policies, "
        f"{len(TRAIN_SEEDS)} training seeds)."
    )
    gap = [info["train_survival"] for info in sel.values()]
    edge = sum(1 for info in sel.values() if _on_grid_edge(info["policy"]))
    out.append(
        f"- Grid coverage: {edge} of {len(sel)} selected policies sit on an edge of the "
        "search grid (lowest or highest gain, reactive_gain or bias; smallest non-zero or "
        "largest energy_reserve), so a wider search might find somewhat different rules."
    )
    test = [
        cm[f"{k.split('/')[0]}/{k.split('/')[1]}"][f"{k.split('/')[2]}/tuned"][
            "survival_rate"
        ]
        for k in sel
    ]
    out.append(
        f"- Selection optimism: mean training survival of the chosen policies is "
        f"{statistics.mean(gap):.3f}; the same policies reach {statistics.mean(test):.3f} on the held-out test seeds."
    )
    for cond in CONDITIONS:
        label = f"{cond}_tuned_minus_fixed"
        pooled = effects["pooled"][label]
        pos, neg, null = _slice_signs(effects, label)
        out.append(
            f"- {cond.capitalize()}: tuned minus fixed rule, survival (pooled) "
            f"{_fmt_ci(pooled['survival_rate'])}; starvation deaths per run "
            f"{_fmt_ci(pooled['deaths_starvation'], 2)}; shock deaths per run "
            f"{_fmt_ci(pooled['deaths_shock'], 2)}. Survival interval above zero in "
            f"{len(pos)} of {n_slices} slices, below zero in {len(neg)}."
        )
    for label, text in (
        (
            "fixed_calibrated_minus_reactive",
            "Fixed rule (EX03 baseline), calibrated vs reactive",
        ),
        ("tuned_calibrated_minus_reactive", "Tuned rules, calibrated vs reactive"),
        (
            "tuned_overconfident_minus_reactive",
            "Tuned rules, overconfident vs reactive",
        ),
        (
            "tuned_calibrated_minus_overconfident",
            "Tuned rules, calibrated vs overconfident",
        ),
    ):
        pooled = effects["pooled"][label]["survival_rate"]
        pos, neg, null = _slice_signs(effects, label)
        out.append(
            f"- {text}, survival (pooled): {_fmt_ci(pooled)}. Interval above zero in "
            f"{len(pos)} of {n_slices} slices"
            + (f" ({', '.join(pos)})" if pos else "")
            + f"; below zero in {len(neg)}"
            + (f" ({', '.join(neg)})" if neg else "")
            + f"; overlapping zero in {len(null)}."
        )
    dmg = effects["pooled"]["tuned_calibrated_minus_reactive"]["total_damage_taken"]
    lower = [
        k
        for k, s in effects["slices"].items()
        if _excludes_zero(s["tuned_calibrated_minus_reactive"]["total_damage_taken"])
        < 0
    ]
    out.append(
        f"- Tuned calibrated vs tuned reactive, shock damage absorbed (pooled): "
        f"{_fmt_ci(dmg, 2)}; interval below zero in {len(lower)} of {n_slices} slices."
    )
    out.append(
        "- Cause of death (mean per run across slices, shock / starvation): "
        + "; ".join(
            f"{arm} {_deaths(cm, arm)[0]:.2f} / {_deaths(cm, arm)[1]:.2f}"
            for arm in (f"{c}/{p}" for c, p in ARMS)
        )
        + "."
    )
    fixed_starve = statistics.mean(_deaths(cm, f"{c}/fixed")[1] for c in CONDITIONS)
    tuned_starve = statistics.mean(_deaths(cm, f"{c}/tuned")[1] for c in CONDITIONS)
    fixed_shock = statistics.mean(_deaths(cm, f"{c}/fixed")[0] for c in CONDITIONS)
    tuned_shock = statistics.mean(_deaths(cm, f"{c}/tuned")[0] for c in CONDITIONS)
    out.append(
        f"- Across all conditions, tuning moved mean starvation deaths per run from "
        f"{fixed_starve:.2f} to {tuned_starve:.2f} and shock deaths from {fixed_shock:.2f} "
        f"to {tuned_shock:.2f}."
    )
    sens = sensitivity["by_cost"]
    signs = {
        _excludes_zero(e["tuned_calibrated_minus_reactive"]) for e in sens.values()
    }
    out.append(
        "- Self-model cost sensitivity (self-modelers re-tuned at each cost), pooled tuned "
        "calibrated - tuned reactive survival: "
        + "; ".join(
            f"{cost} kJ/step {_fmt_ci(e['tuned_calibrated_minus_reactive'])}"
            for cost, e in sens.items()
        )
        + (
            ". The interval's position relative to zero changes with this stipulated cost."
            if len(signs) > 1
            else ". The interval's position relative to zero is the same at every tested cost."
        )
    )
    return out


def build_report(summary: dict, effects: dict, sensitivity: dict) -> str:
    cm = summary["slice_means"]
    sel = summary["selection"][f"{SELF_MODEL_COST:g}"]
    axes = "; ".join(f"`{k}` in {list(v)}" for k, v in POLICY_GRID_AXES.items())
    lines = [
        "# EX04: Adaptive shelter and energy policy under noisy lethal shocks",
        "",
        "## Question",
        "",
        "In EX03 every condition used one fixed shelter rule. Self-modeling agents absorbed less shock damage but traded shock deaths for starvation, and pooled survival versus reactive agents was not distinguishable. EX04 asks whether letting each condition tune its shelter and energy policy turns that damage reduction into a survival advantage without starving.",
        "",
        "## Design",
        "",
        "- World: the EX03 world is imported unchanged (same hazard regimes, observation noise, energy economy, energy ledger, initial agents and random streams). No world parameter was changed for EX04.",
        f"- Arms: {len(CONDITIONS)} conditions (reactive, calibrated, overconfident; same confidence weights as EX03) x 2 policy types (`fixed` = the EX03 rule, `tuned` = the rule selected on training seeds).",
        f"- Test design: {len(TEST_SEEDS)} held-out paired test seeds (the EX03 seeds {TEST_SEEDS}) x {len(STRESS_REGIMES)} stress regimes x {len(NOISE_LEVELS)} noise levels x {len(ARMS)} arms = {summary['n_rows']} rows; {N_AGENTS} agents x {TIMESTEPS} timesteps each. All arms in a seed/regime/noise cell see the identical world history (common random numbers).",
        f"- Training design: {len(TRAIN_SEEDS)} independent training seeds {TRAIN_SEEDS}, disjoint from the test seeds. Each training world uses its own random streams and its own rehearsal-fitted calibration.",
        "",
        "## Policy family",
        "",
        "```",
        "anticip = clip((p_eff - lam_calm) / (lam_storm - lam_calm), 0, 1)",
        "raw     = clip(gain * anticip + reactive_gain * recent_damage - bias, 0, 1)",
        "guard   = clip(energy / energy_reserve, 0, 1)    (guard = 1 when energy_reserve = 0)",
        "shelter = raw * guard",
        "repair health only while energy > repair_reserve",
        "```",
        "",
        f"Search grid ({len(POLICY_GRID)} policies): {axes}. The EX03 rule is gain=1, reactive_gain=1.5, bias=0, energy_reserve=0, repair_reserve=10, and it is in the grid, so tuning can always fall back to it.",
        "",
        "`energy_reserve` lets an agent shelter less (and forage more) when its energy is low; `repair_reserve` stops paying for health repair below that energy level. These are the two energy levers aimed at the EX03 shock-versus-starvation trade-off.",
        "",
        "## Tuning protocol",
        "",
        "For each stress regime x noise level x condition, every grid policy was run on all training seeds. The winner has the most training survivors; ties go to more agent-time alive, then higher mean final energy, then grid order. Only the selected policy was evaluated on the test seeds. The world, grid, training seeds, objective and tie-break were committed before any test-seed evaluation of a tuned policy was run. The grid was widened once (from 1,152 to 3,000 policies) after a training-seed-only look showed many winners on the edges of the first grid; that look did not touch the test seeds.",
        "",
        "Energy accounting is unchanged from EX03: every agent carries a ledger (income, metabolism, shelter, self-model, repair, shock energy loss, unpaid deficit at starvation), every run checks that it closes "
        + f"(max residual {summary['max_ledger_residual_kJ']:.2e} kJ across all test runs), and dead agents count as 0 kJ in mean final energy.",
        "",
        "## Selected policies (primary self-model cost)",
        "",
        "| Regime | Noise | Condition | gain | reactive_gain | bias | energy_reserve | repair_reserve | Train survival (tuned / fixed) | Test survival (tuned / fixed) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in STRESS_REGIMES:
        for n in NOISE_LEVELS:
            for c in CONDITIONS:
                info = sel[f"{v}/{n}/{c}"]
                p = info["policy"]
                lines.append(
                    f"| {v} | {n} | {c} | {p['gain']:g} | {p['reactive_gain']:g} | {p['bias']:g} | "
                    f"{p['energy_reserve']:g} | {p['repair_reserve']:g} | "
                    f"{info['train_survival']:.3f} / {info['train_survival_fixed']:.3f} | "
                    f"{cm[f'{v}/{n}'][f'{c}/tuned']['survival_rate']:.3f} / "
                    f"{cm[f'{v}/{n}'][f'{c}/fixed']['survival_rate']:.3f} |"
                )
    lines += [
        "",
        "## Outcomes by slice (test seeds, means over 10 seeds)",
        "",
        "| Regime | Noise | Arm | Survival | Alive fraction | Survivor health | Mean energy (kJ) | Mean shelter | Damage absorbed | Deaths: shock / starvation |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in STRESS_REGIMES:
        for n in NOISE_LEVELS:
            for c, p in ARMS:
                m = cm[f"{v}/{n}"][f"{c}/{p}"]
                lines.append(
                    f"| {v} | {n} | {c} / {p} | {m['survival_rate']:.3f} | {m['alive_fraction']:.3f} | "
                    f"{m['survivor_mean_health']:.3f} | {m['mean_energy_kJ']:.1f} | {m['mean_shelter']:.3f} | "
                    f"{m['total_damage_taken']:.2f} | {m['deaths_shock']:.1f} / {m['deaths_starvation']:.1f} |"
                )
    lines += [
        "",
        "## Does tuning help each condition? (survival, tuned - fixed, mean [95% t interval])",
        "",
        "| Regime | Noise | Reactive | Calibrated | Overconfident |",
        "|---|---|---:|---:|---:|",
    ]
    for v in STRESS_REGIMES:
        for n in NOISE_LEVELS:
            s = effects["slices"][f"{v}/{n}"]
            lines.append(
                f"| {v} | {n} | {_fmt_ci(s['reactive_tuned_minus_fixed']['survival_rate'])} | "
                f"{_fmt_ci(s['calibrated_tuned_minus_fixed']['survival_rate'])} | "
                f"{_fmt_ci(s['overconfident_tuned_minus_fixed']['survival_rate'])} |"
            )
    lines += [
        "",
        "## Does self-modeling beat reactive once everyone is tuned? (survival)",
        "",
        "| Regime | Noise | Fixed: calibrated - reactive (EX03) | Tuned: calibrated - reactive | Tuned: overconfident - reactive | Tuned: calibrated - overconfident |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for v in STRESS_REGIMES:
        for n in NOISE_LEVELS:
            s = effects["slices"][f"{v}/{n}"]
            lines.append(
                f"| {v} | {n} | {_fmt_ci(s['fixed_calibrated_minus_reactive']['survival_rate'])} | "
                f"{_fmt_ci(s['tuned_calibrated_minus_reactive']['survival_rate'])} | "
                f"{_fmt_ci(s['tuned_overconfident_minus_reactive']['survival_rate'])} | "
                f"{_fmt_ci(s['tuned_calibrated_minus_overconfident']['survival_rate'])} |"
            )
    lines += [
        "",
        "## Sensitivity to the self-model energy cost (robustness check)",
        "",
        "Calibrated and overconfident policies were re-tuned on the training seeds at each cost and evaluated on the test seeds. Pooled survival differences, mean [95% t interval] over 10 seeds:",
        "",
        "| Self-model cost (kJ/step) | Tuned calibrated - tuned reactive | Tuned overconfident - tuned reactive | Fixed calibrated - fixed reactive | Calibrated tuned - fixed |",
        "|---:|---:|---:|---:|---:|",
    ]
    for cost, e in sensitivity["by_cost"].items():
        lines.append(
            f"| {cost} | {_fmt_ci(e['tuned_calibrated_minus_reactive'])} | "
            f"{_fmt_ci(e['tuned_overconfident_minus_reactive'])} | "
            f"{_fmt_ci(e['fixed_calibrated_minus_reactive'])} | "
            f"{_fmt_ci(e['calibrated_tuned_minus_fixed'])} |"
        )
    lines += ["", "## Findings", ""]
    lines += summary["findings"]
    lines += [
        "",
        "## Limitations",
        "",
        "- This is a stylized simulation with stipulated parameters, not an empirical, biological or clinical model. Results describe this implementation only.",
        "- Tuning is a coarse grid search over one five-parameter rule family; a richer policy class or a different objective could change which condition does better.",
        "- Each policy is tuned per regime and noise level, so agents are assumed to know which regime they are in (as in EX03, where the regime's hazard rates enter the action rule). This is favourable to every condition equally.",
        "- Selection uses 10 training seeds; the train-versus-test survival gap is reported above as a check on selection optimism.",
        "- Calibration is model-internal (fitted on a simulated rehearsal history from the same process), not validated against external data.",
        "- Intervals are descriptive over a fixed set of 10 test seeds and are not significance tests; eight slices and several contrasts are reported without multiplicity correction.",
        "- The self-model cost sensitivity check re-tunes the self-modelers at each cost; it is a robustness check, not the primary analysis.",
        "",
        "## Study metadata",
        "",
        "- study_id: EX04-adaptive-shelter-policy",
        "- classification: UNDER_REVIEW",
        f"- test seeds: {TEST_SEEDS}",
        f"- training seeds: {TRAIN_SEEDS}",
        "- preregistration: not preregistered; design frozen in git before the held-out evaluation (see EXPERIMENTS.md)",
        "- data_availability: `results/exp04_adaptive_shelter_policy/raw_data.csv`, `paired_contrasts.csv`, `paired_effects.json`, `summary.json`, `selected_policies.json`, `sensitivity_self_model_cost.json`",
        "- code_availability: `scripts/run_exp04_adaptive_shelter_policy.py` (imports the EX03 world from `scripts/run_exp03_noisy_lethal_shocks.py`)",
        "- reproduction_instructions: `python scripts/run_exp04_adaptive_shelter_policy.py --out results/exp04_adaptive_shelter_policy --verify-repeat`",
        "",
        "## Data and code references",
        "",
        "- Runner: https://github.com/jordanheckler-HMM/HYMetaLab/blob/main/scripts/run_exp04_adaptive_shelter_policy.py",
        "- Raw results: https://github.com/jordanheckler-HMM/HYMetaLab/tree/main/results/exp04_adaptive_shelter_policy",
        "- Previous experiment (EX03): https://github.com/jordanheckler-HMM/HYMetaLab/tree/main/results/exp03_noisy_lethal_shocks",
        "- Documentation: https://github.com/jordanheckler-HMM/HYMetaLab/blob/main/EXPERIMENTS.md",
        "",
        "## Reproducibility",
        "",
        f"Fixed seeds, seeded NumPy generators per cell and stream, deterministic grid order and tie-breaks, canonical row ordering, complete-row-set, death-accounting and ledger-closure checks. The EX03 fixed-rule arm reproduces the committed EX03 results. verify_repeat = {summary['verify_repeat']} (an independent second tuning + evaluation pass matched exactly, including every selected policy). The report text is scored by Guardian v4 as a document-quality check only; that score is not evidence for the findings.",
        "",
    ]
    return "\n".join(lines)


def _write_outputs(out: Path, result: dict, repeated: bool) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows = result["rows"]
    validate_rows(rows)
    with (out / "raw_data.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "selected_policies.json").write_text(
        json.dumps(result["selection"], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    effects = paired_effects(rows, TEST_SEEDS)
    sensitivity = cost_sensitivity(result)
    (out / "sensitivity_self_model_cost.json").write_text(
        json.dumps(sensitivity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = {
        "experiment": "EX04 Adaptive Shelter Policy",
        "n_rows": len(rows),
        "verify_repeat": repeated,
        "test_seeds": TEST_SEEDS,
        "train_seeds": TRAIN_SEEDS,
        "stress_regimes": STRESS_REGIMES,
        "noise_levels": NOISE_LEVELS,
        "conditions": CONDITIONS,
        "policy_types": POLICY_TYPES,
        "regime_parameters": ex3.REGIMES,
        "fixed_policy": asdict(FIXED_POLICY),
        "policy_grid_axes": {k: list(v) for k, v in POLICY_GRID_AXES.items()},
        "n_policies": len(POLICY_GRID),
        "grid_history": GRID_HISTORY,
        "tuning_objective": "max training survivors; ties: agent-time alive, mean final energy, grid order",
        "primary_endpoint": "survival_rate",
        "secondary_endpoints": [
            "alive_fraction",
            "survivor_mean_health",
            "mean_energy_kJ",
            "total_damage_taken",
            "deaths_shock",
            "deaths_starvation",
        ],
        "max_ledger_residual_kJ": max(r["ledger_residual_kJ"] for r in rows),
        "selection": result["selection"],
        "slice_means": slice_means(rows),
    }
    summary["findings"] = derive_findings(summary, effects, sensitivity)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    by = _by(rows)
    contrasts = []
    for s in TEST_SEEDS:
        for v in STRESS_REGIMES:
            for n in NOISE_LEVELS:
                row = {"seed": s, "stress": v, "noise": n}
                for left, right, name in CONTRASTS:
                    for ep in ENDPOINTS:
                        row[f"{name}_{ep}"] = (
                            by[(s, v, n, *left)][ep] - by[(s, v, n, *right)][ep]
                        )
                contrasts.append(row)
    with (out / "paired_contrasts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(contrasts[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(contrasts)
    (out / "paired_effects.json").write_text(
        json.dumps(effects, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = build_report(summary, effects, sensitivity)
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    from tools.guardian_client import score_with_guardian_v4

    guardian = score_with_guardian_v4(report)
    (out / "guardian_v4.json").write_text(
        json.dumps(guardian, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="results/exp04_adaptive_shelter_policy")
    p.add_argument("--verify-repeat", action="store_true")
    p.add_argument(
        "--workers",
        type=int,
        default=max(1, min(8, (os.cpu_count() or 1))),
        help="processes for the training grid (results do not depend on this)",
    )
    p.add_argument(
        "--train-only",
        action="store_true",
        help="run the training-seed selection only and print it (no test-seed evaluation)",
    )
    args = p.parse_args(argv)
    if args.train_only:
        sel = tune_all(
            STRESS_REGIMES,
            NOISE_LEVELS,
            CONDITIONS,
            SELF_MODEL_COST,
            workers=args.workers,
        )
        print(json.dumps(_selection_json(sel), indent=2, sort_keys=True))
        return 0
    result = run_experiment(workers=args.workers)
    repeated = False
    if args.verify_repeat:
        second = run_experiment(workers=args.workers)
        if not verify_repeat(result, second):
            raise RuntimeError("repeat run canonical comparison failed")
        for cost, rows in result["sensitivity_rows"].items():
            if _canonical(rows) != _canonical(second["sensitivity_rows"][cost]):
                raise RuntimeError(f"repeat run sensitivity rows differ at cost {cost}")
        repeated = True
    _write_outputs(Path(args.out), result, repeated)
    print(f"Wrote {len(result['rows'])} rows to {args.out}; repeat_match={repeated}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
