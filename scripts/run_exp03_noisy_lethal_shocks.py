#!/usr/bin/env python3
"""Reproducible EX03 experiment: self-modeling under noisy, unpredictable, lethal shocks.

World
-----
A hidden two-state hazard regime (calm / storm) follows a Markov chain. Shocks are
world-level events drawn each timestep with probability ``lam_calm`` or ``lam_storm``.
Every agent receives a *private, noisy* precursor signal ``y = 1[storm] + N(0, obs_sigma)``.
Shock magnitudes, foraging income and precursor noise are random. Shocks can kill
(health <= 0) and over-sheltering can starve an agent (energy <= 0).

Agents
------
All three conditions share one action equation. Shelter level ``a`` in [0, 1]:

    p_eff = c * r + (1 - c) * p_base            (risk estimate)
    a     = clip((p_eff - lam_calm) / (lam_storm - lam_calm) + 1.5 * recent_damage, 0, 1)

``r`` is the self-model's one-step hazard forecast from a forward (HMM) filter over the
agent's own noisy observations. The self-model assumes ``obs_sigma = MODEL_SIGMA``; it is
correctly specified in the low-noise world and misspecified in the high-noise world.
``p_base`` is the stationary hazard rate (the prior every condition knows). ``c`` is the
only thing that differs between conditions:

* reactive       c = 0.0 (no self-model, no self-model energy cost)
* calibrated     c = holdout-fitted shrinkage weight on an independent rehearsal history
* overconfident  c = 1.0 regardless of holdout evidence

Shelter cuts damage (x(1 - 0.75 a)) but costs maintenance energy and foraging income.
Energy is tracked in a per-agent ledger that must close exactly.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REQUIRED_SEEDS = [11, 17, 23, 29, 35, 41, 47, 53, 59, 67]
STRESS_REGIMES = ["calm", "repeated", "lethal", "extreme"]
NOISE_LEVELS = ["low", "high"]
EXPERIMENT_CONDITIONS = ["reactive", "calibrated", "overconfident"]
N_AGENTS = 40
TIMESTEPS = 600
REHEARSAL_STEPS = 1500
T_CRIT_DF9 = 2.262157  # two-sided 95% t critical value, df = 9

# Observation model. The agents' self-model always assumes MODEL_SIGMA.
MODEL_SIGMA = 0.35
OBS_SIGMA = {"low": 0.35, "high": 1.0}

# Hazard regimes (world-level). Frozen after checking reactive-condition survival only
# (target ladder ~1.0 / ~0.75 / ~0.6 / ~0.2), before any self-modeling contrast was run.
REGIMES = {
    "calm": dict(lam_calm=0.002, lam_storm=0.03, damage=0.08, q_cs=0.01, q_sc=0.10),
    "repeated": dict(lam_calm=0.01, lam_storm=0.15, damage=0.10, q_cs=0.02, q_sc=0.10),
    "lethal": dict(lam_calm=0.002, lam_storm=0.06, damage=0.35, q_cs=0.01, q_sc=0.08),
    "extreme": dict(lam_calm=0.01, lam_storm=0.15, damage=0.12, q_cs=0.02, q_sc=0.08),
}

# Energy economy (kJ per timestep unless noted).
INCOME_BASE = 1.7
INCOME_SHELTER_PENALTY = 0.6  # foraging income multiplied by (1 - 0.6 a)
INCOME_NOISE = 0.35
METABOLISM = 1.0
SHELTER_COST = 0.3  # maintenance cost x a
SELF_MODEL_COST = (
    0.08  # flat cost of running the self-model (calibrated + overconfident)
)
REPAIR_RATE = 0.004  # max health repaired per step
REPAIR_COST_PER_HEALTH = 250.0  # kJ per unit of health repaired
REPAIR_RESERVE = 10.0  # no repair spending below this reserve
SHOCK_ENERGY_PER_DAMAGE = 15.0  # kJ lost per unit of (unsheltered) shock magnitude
SHELTER_PROTECTION = 0.75
REACTIVE_GAIN = 1.5
RECENT_DAMAGE_DECAY = 0.85
MAGNITUDE_LOG_SD = 0.5

LEDGER_KEYS = (
    "income",
    "metabolism",
    "shelter",
    "self_model",
    "repair",
    "shock_energy",
    "unpaid_deficit",
)


@dataclass(frozen=True)
class Cell:
    seed: int
    stress: str
    noise: str


def stationary_storm_probability(regime: dict) -> float:
    return regime["q_cs"] / (regime["q_cs"] + regime["q_sc"])


def base_rate(regime: dict) -> float:
    """Stationary shock hazard: the prior every condition knows."""
    pi_storm = stationary_storm_probability(regime)
    return pi_storm * regime["lam_storm"] + (1.0 - pi_storm) * regime["lam_calm"]


def anticipatory_shelter(p_eff: np.ndarray, regime: dict) -> np.ndarray:
    span = regime["lam_storm"] - regime["lam_calm"]
    return np.clip((p_eff - regime["lam_calm"]) / span, 0.0, 1.0)


def risk_estimate(confidence: float, forecast: np.ndarray, prior: float) -> np.ndarray:
    """Common risk equation; only ``confidence`` varies across conditions."""
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be in [0, 1]")
    return confidence * forecast + (1.0 - confidence) * prior


def fit_calibrated_confidence(
    forecasts: np.ndarray, outcomes: np.ndarray, prior: float
) -> float:
    """Least-squares shrinkage weight c minimizing Brier of c*r + (1-c)*prior.

    This is linear recalibration of the self-model's forecasts toward the prior,
    fitted on an independent rehearsal history. Clipped to [0, 1].
    """
    r = np.asarray(forecasts, dtype=float).ravel()
    s = np.asarray(outcomes, dtype=float).ravel()
    if r.size == 0 or r.size != s.size or not np.all(np.isfinite(r)):
        raise ValueError("forecasts and outcomes must be equal-length finite arrays")
    dr = r - prior
    denom = float(np.dot(dr, dr))
    if denom <= 0.0:
        return 0.0
    return float(np.clip(np.dot(dr, s - prior) / denom, 0.0, 1.0))


def brier(p: np.ndarray, outcomes: np.ndarray) -> float:
    p = np.asarray(p, dtype=float).ravel()
    s = np.asarray(outcomes, dtype=float).ravel()
    return float(np.mean((p - s) ** 2))


def _transition(regime: dict) -> np.ndarray:
    return np.array(
        [[1.0 - regime["q_cs"], regime["q_cs"]], [regime["q_sc"], 1.0 - regime["q_sc"]]]
    )


class HazardFilter:
    """Vectorized forward filter for the calm/storm regime, one posterior per agent."""

    def __init__(self, regime: dict, n_agents: int, sigma: float = MODEL_SIGMA):
        self.P = _transition(regime)
        self.lam = np.array([regime["lam_calm"], regime["lam_storm"]])
        self.sigma = sigma
        pi_storm = stationary_storm_probability(regime)
        self.post = np.tile([1.0 - pi_storm, pi_storm], (n_agents, 1))

    def update(self, y: np.ndarray) -> np.ndarray:
        """Incorporate observation y (per agent); return hazard forecast per agent."""
        prior = self.post @ self.P
        lik = np.stack(
            [
                np.exp(-0.5 * (y / self.sigma) ** 2),
                np.exp(-0.5 * ((y - 1.0) / self.sigma) ** 2),
            ],
            axis=1,
        )
        post = prior * lik
        total = post.sum(axis=1, keepdims=True)
        # Guard against underflow for extreme observations: fall back to the prior.
        bad = total[:, 0] <= 1e-300
        post[bad] = prior[bad]
        total[bad] = 1.0
        self.post = post / total
        return self.post @ self.lam


def _regime_path(rng: np.random.Generator, regime: dict, steps: int) -> np.ndarray:
    P = _transition(regime)
    state = np.empty(steps, dtype=int)
    current = int(rng.random() < stationary_storm_probability(regime))
    u = rng.random(steps)
    for t in range(steps):
        state[t] = current
        current = int(u[t] < P[current, 1])
    return state


def generate_environment(cell: Cell, steps: int, stream: int) -> dict:
    """All randomness for one world history.

    Identical across conditions (paired) and across noise levels: the regime path, shock
    events, magnitudes and income noise do not depend on the noise level; only the scale
    of the precursor noise does (same standard-normal draws, multiplied by sigma_obs).
    """
    regime = REGIMES[cell.stress]
    rng = np.random.default_rng([cell.seed, STRESS_REGIMES.index(cell.stress), stream])
    states = _regime_path(rng, regime, steps)
    lam = np.where(states == 1, regime["lam_storm"], regime["lam_calm"])
    events = rng.random(steps) < lam
    obs_z = rng.normal(0.0, 1.0, (steps, N_AGENTS))
    magnitude = regime["damage"] * rng.lognormal(
        0.0, MAGNITUDE_LOG_SD, (steps, N_AGENTS)
    )
    income_noise = rng.normal(0.0, 1.0, (steps, N_AGENTS))
    return {
        "states": states,
        "events": events,
        "obs": states[:, None] + OBS_SIGMA[cell.noise] * obs_z,
        "magnitude": magnitude,
        "income_noise": income_noise,
    }


def rehearsal_calibration(cell: Cell) -> dict:
    """Held-out calibration on an independent rehearsal history (no agents harmed)."""
    regime = REGIMES[cell.stress]
    env = generate_environment(cell, REHEARSAL_STEPS, stream=2)
    filt = HazardFilter(regime, N_AGENTS)
    forecasts = np.empty((REHEARSAL_STEPS, N_AGENTS))
    for t in range(REHEARSAL_STEPS):
        forecasts[t] = filt.update(env["obs"][t])
    outcomes = np.repeat(env["events"][:, None].astype(float), N_AGENTS, axis=1)
    prior = base_rate(regime)
    c = fit_calibrated_confidence(forecasts, outcomes, prior)
    return {
        "calibrated_confidence": c,
        "holdout_brier_self_model": brier(forecasts, outcomes),
        "holdout_brier_prior": brier(np.full_like(forecasts, prior), outcomes),
        "holdout_brier_calibrated": brier(risk_estimate(c, forecasts, prior), outcomes),
        "holdout_mean_forecast": float(forecasts.mean()),
        "holdout_event_rate": float(env["events"].mean()),
    }


def initial_agents(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Seed-specific initial state, identical across stress, noise and condition."""
    rng = np.random.default_rng([seed, 0])
    health = 0.85 + rng.uniform(-0.05, 0.05, N_AGENTS)
    energy = 100.0 + rng.uniform(-10.0, 10.0, N_AGENTS)
    return health, energy


_CALIBRATION_CACHE: dict[Cell, dict] = {}


def calibration_for(cell: Cell) -> dict:
    if cell not in _CALIBRATION_CACHE:
        _CALIBRATION_CACHE[cell] = rehearsal_calibration(cell)
    return dict(_CALIBRATION_CACHE[cell])


def confidence_for(condition: str, calibration: dict) -> float:
    if condition == "reactive":
        return 0.0
    if condition == "calibrated":
        return float(calibration["calibrated_confidence"])
    if condition == "overconfident":
        return 1.0
    raise ValueError(f"unknown condition: {condition}")


def run_single_simulation(
    seed: int,
    stress: str,
    noise: str,
    condition: str,
    self_model_cost: float = SELF_MODEL_COST,
) -> dict:
    if condition not in EXPERIMENT_CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    if stress not in REGIMES:
        raise ValueError(f"unknown stress regime: {stress}")
    if noise not in OBS_SIGMA:
        raise ValueError(f"unknown noise level: {noise}")
    if self_model_cost < 0:
        raise ValueError("self_model_cost must be non-negative")
    cell = Cell(int(seed), stress, noise)
    regime = REGIMES[stress]
    calibration = calibration_for(cell)
    confidence = confidence_for(condition, calibration)
    uses_self_model = condition != "reactive"
    prior = base_rate(regime)

    env = generate_environment(cell, TIMESTEPS, stream=1)
    health, energy = initial_agents(seed)
    energy0 = energy.copy()
    alive = np.ones(N_AGENTS, dtype=bool)
    death_cause = np.array([""] * N_AGENTS, dtype=object)
    alive_steps = np.zeros(N_AGENTS)
    recent_damage = np.zeros(N_AGENTS)
    ledger = {k: np.zeros(N_AGENTS) for k in LEDGER_KEYS}
    filt = HazardFilter(regime, N_AGENTS)

    shelter_sum = 0.0
    shelter_n = 0
    brier_sum = 0.0
    forecast_sum = 0.0
    risk_n = 0
    damage_taken = 0.0

    for t in range(TIMESTEPS):
        forecast = filt.update(env["obs"][t])
        p_eff = risk_estimate(confidence, forecast, prior)
        shelter = np.clip(
            anticipatory_shelter(p_eff, regime) + REACTIVE_GAIN * recent_damage,
            0.0,
            1.0,
        )
        event = bool(env["events"][t])

        live = alive.copy()
        n_live = int(live.sum())
        if n_live == 0:
            break
        alive_steps[live] += 1
        shelter_sum += float(shelter[live].sum())
        shelter_n += n_live
        brier_sum += float(((p_eff[live] - float(event)) ** 2).sum())
        forecast_sum += float(p_eff[live].sum())
        risk_n += n_live

        income = np.maximum(
            0.0,
            INCOME_BASE
            * (1.0 - INCOME_SHELTER_PENALTY * shelter)
            * (1.0 + INCOME_NOISE * env["income_noise"][t]),
        )
        shelter_cost = SHELTER_COST * shelter
        model_cost = np.full(N_AGENTS, self_model_cost if uses_self_model else 0.0)
        repair_health = np.where(
            (health < 1.0) & (energy > REPAIR_RESERVE),
            np.minimum(REPAIR_RATE, 1.0 - health),
            0.0,
        )
        repair_cost = REPAIR_COST_PER_HEALTH * repair_health

        if event:
            exposure = 1.0 - SHELTER_PROTECTION * shelter
            hit = env["magnitude"][t] * exposure
            shock_energy = SHOCK_ENERGY_PER_DAMAGE * hit
        else:
            hit = np.zeros(N_AGENTS)
            shock_energy = np.zeros(N_AGENTS)

        # Apply only to living agents; dead agents neither earn nor spend.
        income = np.where(live, income, 0.0)
        shelter_cost = np.where(live, shelter_cost, 0.0)
        model_cost = np.where(live, model_cost, 0.0)
        metabolism = np.where(live, METABOLISM, 0.0)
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
        damage_taken += float(hit.sum())
        recent_damage = RECENT_DAMAGE_DECAY * recent_damage + hit

        starved = live & (energy <= 0.0)
        ledger["unpaid_deficit"] += np.where(starved, -energy, 0.0)
        energy = np.where(starved, 0.0, energy)
        killed = live & (health <= 0.0)
        health = np.maximum(health, 0.0)
        death_cause[killed] = "shock"
        death_cause[starved & ~killed] = "starvation"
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
    ledger_residual = float(np.max(np.abs(energy0 + net - energy)))
    survivors = alive
    n_alive = int(survivors.sum())
    totals = {f"ledger_{k}_kJ": float(v.sum()) for k, v in ledger.items()}
    return {
        "seed": int(seed),
        "stress": stress,
        "noise": noise,
        "condition": condition,
        "obs_sigma": OBS_SIGMA[noise],
        "model_sigma": MODEL_SIGMA,
        "confidence_parameter": float(confidence),
        "self_model_cost_kJ_per_step": float(
            self_model_cost if uses_self_model else 0.0
        ),
        "calibrated_confidence": float(calibration["calibrated_confidence"]),
        "calibration_gap": float(
            abs(confidence - calibration["calibrated_confidence"])
        ),
        "holdout_brier_self_model": calibration["holdout_brier_self_model"],
        "holdout_brier_prior": calibration["holdout_brier_prior"],
        "holdout_brier_calibrated": calibration["holdout_brier_calibrated"],
        "shock_events": int(env["events"].sum()),
        "storm_fraction": float(env["states"].mean()),
        "survival_rate": n_alive / N_AGENTS,
        "deaths_shock": int(np.sum(death_cause == "shock")),
        "deaths_starvation": int(np.sum(death_cause == "starvation")),
        "alive_fraction": float(alive_steps.sum() / (N_AGENTS * TIMESTEPS)),
        "survivor_mean_health": float(health[survivors].mean()) if n_alive else 0.0,
        "survivor_mean_energy_kJ": float(energy[survivors].mean()) if n_alive else 0.0,
        "mean_energy_kJ": float(np.where(survivors, energy, 0.0).mean()),
        "mean_shelter": shelter_sum / shelter_n if shelter_n else 0.0,
        "test_brier": brier_sum / risk_n if risk_n else 0.0,
        "test_mean_risk_estimate": forecast_sum / risk_n if risk_n else 0.0,
        "total_damage_taken": damage_taken,
        **totals,
        "ledger_residual_kJ": ledger_residual,
        "n_agents": N_AGENTS,
        "timesteps": TIMESTEPS,
    }


def _key(row: dict) -> tuple:
    return (row["seed"], row["stress"], row["noise"], row["condition"])


def _canonical(rows: Iterable[dict]) -> list[dict]:
    normalized = sorted((dict(r) for r in rows), key=_key)
    for row in normalized:
        for key, value in row.items():
            if isinstance(value, (float, np.floating)):
                if not math.isfinite(float(value)):
                    raise ValueError(
                        f"non-finite value in row {_key(row)}: {key}={value}"
                    )
                row[key] = round(float(value), 12)
    return normalized


def expected_keys(
    seeds: Iterable[int],
    stresses: Iterable[str],
    noises: Iterable[str],
    conditions: Iterable[str],
) -> set[tuple]:
    return {
        (s, v, n, c)
        for s in seeds
        for v in stresses
        for n in noises
        for c in conditions
    }


def _validate_rows(rows: list[dict], expected: set[tuple]) -> None:
    keys = [_key(r) for r in rows]
    if (
        len(rows) != len(expected)
        or len(set(keys)) != len(keys)
        or set(keys) != expected
    ):
        raise ValueError(
            f"row set mismatch: expected {len(expected)} unique rows, got {len(rows)}"
        )
    for row in rows:
        for key, value in row.items():
            if isinstance(value, (float, np.floating)) and not math.isfinite(
                float(value)
            ):
                raise ValueError(f"non-finite {key} in row {_key(row)}")
        if row["ledger_residual_kJ"] > 1e-6:
            raise ValueError(f"energy ledger does not close for row {_key(row)}")


REQUIRED_KEYS = expected_keys(
    REQUIRED_SEEDS, STRESS_REGIMES, NOISE_LEVELS, EXPERIMENT_CONDITIONS
)


def verify_repeat(first: list[dict], second: list[dict]) -> bool:
    """Require the exact 240-row required set in both runs, then exact equality."""
    for rows in (first, second):
        _validate_rows(rows, REQUIRED_KEYS)
    return _canonical(first) == _canonical(second)


def run_sweep(
    seeds: Iterable[int],
    stresses: Iterable[str],
    noises: Iterable[str],
    conditions: Iterable[str],
) -> list[dict]:
    rows = [
        run_single_simulation(s, v, n, c)
        for s in seeds
        for v in stresses
        for n in noises
        for c in conditions
    ]
    keys = [_key(r) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate condition rows")
    return _canonical(rows)


def _t_interval(values: list[float]) -> dict:
    mean = statistics.mean(values)
    if len(values) < 2:
        return {
            "mean_difference": mean,
            "ci95_low": mean,
            "ci95_high": mean,
            "n": len(values),
        }
    if len(values) != 10:
        raise ValueError("t interval constant assumes 10 paired seeds (df=9)")
    margin = T_CRIT_DF9 * statistics.stdev(values) / math.sqrt(len(values))
    return {
        "mean_difference": mean,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
        "n": len(values),
    }


CONTRASTS = (
    ("calibrated", "reactive", "calibrated_minus_reactive"),
    ("overconfident", "reactive", "overconfident_minus_reactive"),
    ("calibrated", "overconfident", "calibrated_minus_overconfident"),
)
ENDPOINTS = (
    "survival_rate",
    "alive_fraction",
    "survivor_mean_health",
    "mean_energy_kJ",
    "total_damage_taken",
)


def paired_effects(rows: list[dict], seeds: list[int]) -> dict:
    by = {_key(r): r for r in rows}
    stresses = sorted({r["stress"] for r in rows}, key=STRESS_REGIMES.index)
    noises = sorted({r["noise"] for r in rows}, key=NOISE_LEVELS.index)
    out: dict = {
        "n_paired_seeds": len(seeds),
        "interval": "two-sided 95% t interval across 10 seed-level paired differences (df=9; t*=2.262157)",
        "interpretation": "descriptive uncertainty only; fixed seed set; no significance claims",
        "slices": {},
        "pooled": {},
    }
    for stress in stresses:
        for noise in noises:
            slice_label = f"{stress}/{noise}"
            out["slices"][slice_label] = {}
            for left, right, label in CONTRASTS:
                out["slices"][slice_label][label] = {
                    ep: _t_interval(
                        [
                            by[(s, stress, noise, left)][ep]
                            - by[(s, stress, noise, right)][ep]
                            for s in seeds
                        ]
                    )
                    for ep in ENDPOINTS
                }
    for left, right, label in CONTRASTS:
        out["pooled"][label] = {
            ep: _t_interval(
                [
                    statistics.mean(
                        by[(s, v, n, left)][ep] - by[(s, v, n, right)][ep]
                        for v in stresses
                        for n in noises
                    )
                    for s in seeds
                ]
            )
            for ep in ENDPOINTS
        }
    return out


SENSITIVITY_COSTS = (0.0, 0.04, SELF_MODEL_COST)


def self_model_cost_sensitivity(seeds: list[int], primary_rows: list[dict]) -> dict:
    """Robustness check: rerun self-model conditions at other self-model energy costs.

    The reactive condition does not pay this cost, so its rows are reused. Survival only.
    """
    reactive = {_key(r)[:3]: r for r in primary_rows if r["condition"] == "reactive"}
    out: dict = {
        "note": (
            "robustness check, not the primary analysis; primary cost is "
            f"{SELF_MODEL_COST} kJ/step"
        ),
        "costs_kJ_per_step": list(SENSITIVITY_COSTS),
        "by_cost": {},
    }
    for cost in SENSITIVITY_COSTS:
        rows = {}
        for s in seeds:
            for v in STRESS_REGIMES:
                for n in NOISE_LEVELS:
                    for c in ("calibrated", "overconfident"):
                        rows[(s, v, n, c)] = run_single_simulation(
                            s, v, n, c, self_model_cost=cost
                        )
        entry: dict = {"slice_survival": {}, "pooled_survival_contrasts": {}}
        for v in STRESS_REGIMES:
            for n in NOISE_LEVELS:
                entry["slice_survival"][f"{v}/{n}"] = {
                    "reactive": statistics.mean(
                        reactive[(s, v, n)]["survival_rate"] for s in seeds
                    ),
                    **{
                        c: statistics.mean(
                            rows[(s, v, n, c)]["survival_rate"] for s in seeds
                        )
                        for c in ("calibrated", "overconfident")
                    },
                }
        for c in ("calibrated", "overconfident"):
            entry["pooled_survival_contrasts"][f"{c}_minus_reactive"] = _t_interval(
                [
                    statistics.mean(
                        rows[(s, v, n, c)]["survival_rate"]
                        - reactive[(s, v, n)]["survival_rate"]
                        for v in STRESS_REGIMES
                        for n in NOISE_LEVELS
                    )
                    for s in seeds
                ]
            )
        entry["pooled_survival_contrasts"]["calibrated_minus_overconfident"] = (
            _t_interval(
                [
                    statistics.mean(
                        rows[(s, v, n, "calibrated")]["survival_rate"]
                        - rows[(s, v, n, "overconfident")]["survival_rate"]
                        for v in STRESS_REGIMES
                        for n in NOISE_LEVELS
                    )
                    for s in seeds
                ]
            )
        )
        out["by_cost"][f"{cost:g}"] = entry
    return out


def _fmt_ci(effect: dict, digits: int = 3) -> str:
    return (
        f"{effect['mean_difference']:+.{digits}f} "
        f"[{effect['ci95_low']:+.{digits}f}, {effect['ci95_high']:+.{digits}f}]"
    )


def _excludes_zero(effect: dict) -> int:
    if effect["ci95_low"] > 0:
        return 1
    if effect["ci95_high"] < 0:
        return -1
    return 0


def build_report(
    rows: list[dict], summary: dict, effects: dict, sensitivity: dict
) -> str:
    cm = summary["slice_means"]
    lines = [
        "# EX03: Self-modeling under noisy, unpredictable, lethal shocks",
        "",
        "## Question",
        "",
        "EX02 found that, in a calm deterministic world where nobody died, self-modeling was only an energy cost and calibrated and overconfident agents barely differed. EX03 asks whether self-modeling and accurate confidence calibration change survival or recovery when the world is noisy, shocks repeat, and shocks can kill.",
        "",
        "## Design",
        "",
        f"- {len(summary['seeds'])} paired seeds x {len(STRESS_REGIMES)} stress regimes x {len(NOISE_LEVELS)} observation-noise levels x {len(EXPERIMENT_CONDITIONS)} conditions = {summary['n_rows']} runs; {N_AGENTS} agents x {TIMESTEPS} timesteps each.",
        "- A hidden calm/storm regime follows a Markov chain. Shocks are world-level events with regime-dependent probability. Each agent sees a private noisy precursor `y = 1[storm] + N(0, sigma_obs)`. Shock magnitudes (lognormal), foraging income and precursor noise are random.",
        "- Stress regimes: "
        + "; ".join(
            f"`{name}` (hazard calm/storm {p['lam_calm']}/{p['lam_storm']}, mean damage scale {p['damage']})"
            for name, p in REGIMES.items()
        )
        + ".",
        f"- Noise levels: `low` sigma_obs = {OBS_SIGMA['low']} (the self-model is correctly specified) and `high` sigma_obs = {OBS_SIGMA['high']} (the self-model, which assumes {MODEL_SIGMA}, is misspecified).",
        "- Pairing: within each seed/regime/noise cell, all three conditions see the identical regime path, shock events, magnitudes, precursor noise, income noise and initial agent states (common random numbers).",
        "",
        "## Agents and causality",
        "",
        "All conditions use one action equation; only the confidence weight `c` differs:",
        "",
        "```",
        "p_eff = c * r + (1 - c) * p_base",
        "a     = clip((p_eff - lam_calm) / (lam_storm - lam_calm) + 1.5 * recent_damage, 0, 1)",
        "```",
        "",
        "`r` is the self-model's one-step hazard forecast from a forward filter over the agent's own noisy precursor; `p_base` is the stationary hazard (the shared prior). Shelter `a` cuts shock damage by `0.75 a` but costs `0.3 a` kJ/step and reduces foraging income by `0.6 a`. Over-sheltering therefore risks starvation, and under-sheltering risks lethal damage. The `recent_damage` term is a reactive response shared by every condition.",
        "",
        "- `reactive`: c = 0 (acts on the prior only; no self-model, no self-model energy cost).",
        f"- `calibrated`: c = least-squares shrinkage weight of the self-model's forecasts toward the prior, fitted on an independent {REHEARSAL_STEPS}-step rehearsal history (separate random stream; no agents harmed). Pays a flat self-model cost of {SELF_MODEL_COST} kJ/step.",
        f"- `overconfident`: c = 1.0 regardless of the rehearsal evidence. Pays the same {SELF_MODEL_COST} kJ/step.",
        "",
        "Energy accounting: every agent carries a ledger (income, metabolism, shelter, self-model, repair, shock energy loss, unpaid deficit at starvation). Each run asserts the ledger closes against the final energy (max residual "
        + f"{summary['max_ledger_residual_kJ']:.2e} kJ across all runs). Death occurs when health reaches 0 (shock) or energy reaches 0 (starvation).",
        "",
        "Environment parameters were set by checking reactive-condition survival only (so that survival falls below 1.0 under high stress), before the self-modeling contrasts were computed. The parameters are stipulated, not fitted to any real system.",
        "",
        "## Endpoints",
        "",
        "Primary endpoint: survival rate at t = 600. Secondary endpoints: alive fraction (agent-time alive / total), mean final health of survivors (recovery), mean final energy (all agents; dead = 0 kJ), test-period Brier score of each condition's risk estimate, deaths by cause.",
        "",
        "## Calibration (rehearsal holdout)",
        "",
        "| Regime | Noise | Calibrated c (mean over seeds) | Brier: self-model | Brier: prior | Brier: calibrated |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for stress in STRESS_REGIMES:
        for noise in NOISE_LEVELS:
            m = cm[f"{stress}/{noise}"]["calibrated"]
            lines.append(
                f"| {stress} | {noise} | {m['calibrated_confidence']:.3f} | "
                f"{m['holdout_brier_self_model']:.5f} | {m['holdout_brier_prior']:.5f} | "
                f"{m['holdout_brier_calibrated']:.5f} |"
            )
    lines += [
        "",
        "## Outcomes by slice (means over 10 seeds)",
        "",
        "| Regime | Noise | Condition | Survival | Alive fraction | Survivor health | Mean energy (kJ) | Mean shelter | Test Brier | Deaths: shock / starvation |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for stress in STRESS_REGIMES:
        for noise in NOISE_LEVELS:
            for cond in EXPERIMENT_CONDITIONS:
                m = cm[f"{stress}/{noise}"][cond]
                lines.append(
                    f"| {stress} | {noise} | {cond} | {m['survival_rate']:.3f} | {m['alive_fraction']:.3f} | "
                    f"{m['survivor_mean_health']:.3f} | {m['mean_energy_kJ']:.1f} | {m['mean_shelter']:.3f} | "
                    f"{m['test_brier']:.5f} | {m['deaths_shock']:.1f} / {m['deaths_starvation']:.1f} |"
                )
    lines += [
        "",
        "## Paired survival contrasts (mean difference [95% t interval], 10 seeds)",
        "",
        "| Regime | Noise | Calibrated - reactive | Overconfident - reactive | Calibrated - overconfident |",
        "|---|---|---:|---:|---:|",
    ]
    for stress in STRESS_REGIMES:
        for noise in NOISE_LEVELS:
            s = effects["slices"][f"{stress}/{noise}"]
            lines.append(
                f"| {stress} | {noise} | {_fmt_ci(s['calibrated_minus_reactive']['survival_rate'])} | "
                f"{_fmt_ci(s['overconfident_minus_reactive']['survival_rate'])} | "
                f"{_fmt_ci(s['calibrated_minus_overconfident']['survival_rate'])} |"
            )
    lines += [
        "",
        "## Paired damage contrasts (total shock damage absorbed per run, summed over 40 agents)",
        "",
        "| Regime | Noise | Calibrated - reactive | Overconfident - reactive | Calibrated - overconfident |",
        "|---|---|---:|---:|---:|",
    ]
    for stress in STRESS_REGIMES:
        for noise in NOISE_LEVELS:
            s = effects["slices"][f"{stress}/{noise}"]
            lines.append(
                f"| {stress} | {noise} | {_fmt_ci(s['calibrated_minus_reactive']['total_damage_taken'], 2)} | "
                f"{_fmt_ci(s['overconfident_minus_reactive']['total_damage_taken'], 2)} | "
                f"{_fmt_ci(s['calibrated_minus_overconfident']['total_damage_taken'], 2)} |"
            )
    lines += [
        "",
        "## Sensitivity to the self-model energy cost (robustness check)",
        "",
        "The self-model cost is a stipulated parameter. The self-modeling conditions were rerun at other costs (the reactive condition does not pay it). Pooled survival differences, mean [95% t interval] over 10 seeds:",
        "",
        "| Self-model cost (kJ/step) | Calibrated - reactive | Overconfident - reactive | Calibrated - overconfident |",
        "|---:|---:|---:|---:|",
    ]
    for cost, entry in sensitivity["by_cost"].items():
        pc = entry["pooled_survival_contrasts"]
        lines.append(
            f"| {cost} | {_fmt_ci(pc['calibrated_minus_reactive'])} | "
            f"{_fmt_ci(pc['overconfident_minus_reactive'])} | "
            f"{_fmt_ci(pc['calibrated_minus_overconfident'])} |"
        )
    lines += ["", "## Findings", ""]
    lines += summary["findings"]
    lines += [
        "",
        "## Limitations",
        "",
        "- This is a stylized simulation with stipulated parameters, not an empirical, biological or clinical model. Results describe this implementation only and may not hold under other parameters, policies or seeds.",
        "- The action rule is fixed and not optimized; a different rule could change which condition does better.",
        "- Calibration is model-internal (fitted on a simulated rehearsal history from the same process), not validated against external data.",
        "- Intervals are descriptive over a small fixed set of 10 seeds and are not significance tests; eight slices are reported without multiplicity correction.",
        f"- Analysis order: environment parameters were frozen (checked on reactive survival only) and the primary self-model cost ({SELF_MODEL_COST} kJ/step) was fixed before any self-modeling contrast was run. The damage-absorbed endpoint and the self-model cost sensitivity check were added after inspecting the first full results, so they are exploratory, not pre-planned.",
        "",
        "## Study metadata",
        "",
        "- study_id: EX03-noisy-lethal-shocks",
        "- classification: UNDER_REVIEW",
        f"- seeds: {summary['seeds']}",
        "- preregistration: not preregistered",
        "- data_availability: `results/exp03_noisy_lethal_shocks/raw_data.csv`, `paired_contrasts.csv`, `paired_effects.json`, `summary.json`, `sensitivity_self_model_cost.json`",
        "- code_availability: `scripts/run_exp03_noisy_lethal_shocks.py`",
        "- reproduction_instructions: `python scripts/run_exp03_noisy_lethal_shocks.py --out results/exp03_noisy_lethal_shocks --verify-repeat`",
        "",
        "## Data and code references",
        "",
        "- Runner: https://github.com/jordanheckler-HMM/HYMetaLab/blob/main/scripts/run_exp03_noisy_lethal_shocks.py",
        "- Raw results: https://github.com/jordanheckler-HMM/HYMetaLab/tree/main/results/exp03_noisy_lethal_shocks",
        "- Previous experiment (EX02): https://github.com/jordanheckler-HMM/HYMetaLab/tree/main/results/exp02_self_modeling_shock",
        "- Documentation: https://github.com/jordanheckler-HMM/HYMetaLab/blob/main/EXPERIMENTS.md",
        "",
        "## Reproducibility",
        "",
        f"Fixed seeds, seeded NumPy generators per cell and stream, canonical row ordering, finite-value, complete-row-set and ledger-closure checks. verify_repeat = {summary['verify_repeat']} (an independent second sweep matched exactly). The report text is scored by Guardian v4 as a document-quality check only; that score is not evidence for the findings.",
        "",
    ]
    return "\n".join(lines)


def derive_findings(summary: dict, effects: dict, sensitivity: dict) -> list[str]:
    """Plain-language findings generated from the numbers (no hand-written claims)."""
    out = []
    cm = summary["slice_means"]
    n_slices = len(effects["slices"])
    reactive_surv = {k: v["reactive"]["survival_rate"] for k, v in cm.items()}
    worst = min(reactive_surv, key=reactive_surv.get)
    out.append(
        f"- Survival is a real outcome here: reactive survival ranges from {min(reactive_surv.values()):.3f} "
        f"(`{worst}`) to {max(reactive_surv.values()):.3f}."
    )
    for noise in NOISE_LEVELS:
        cs = [
            cm[f"{s}/{noise}"]["calibrated"]["calibrated_confidence"]
            for s in STRESS_REGIMES
        ]
        out.append(
            f"- With `{noise}` observation noise, the rehearsal-fitted calibrated confidence averages "
            f"{statistics.mean(cs):.3f} (range {min(cs):.3f}-{max(cs):.3f}) versus the overconfident 1.0."
        )
    for label, text in (
        ("calibrated_minus_reactive", "Calibrated vs reactive"),
        ("overconfident_minus_reactive", "Overconfident vs reactive"),
    ):
        lower = [
            k
            for k, s in effects["slices"].items()
            if _excludes_zero(s[label]["total_damage_taken"]) < 0
        ]
        pooled = effects["pooled"][label]["total_damage_taken"]
        out.append(
            f"- {text}, shock damage absorbed (pooled): {_fmt_ci(pooled, 2)}; interval below zero "
            f"(less damage) in {len(lower)} of {n_slices} slices."
        )
    for label, text in (
        ("calibrated_minus_reactive", "Calibrated vs reactive"),
        ("overconfident_minus_reactive", "Overconfident vs reactive"),
        ("calibrated_minus_overconfident", "Calibrated vs overconfident"),
    ):
        pos, neg, null = [], [], []
        for slice_label, s in effects["slices"].items():
            d = _excludes_zero(s[label]["survival_rate"])
            (pos if d > 0 else neg if d < 0 else null).append(f"`{slice_label}`")
        pooled = effects["pooled"][label]["survival_rate"]
        out.append(
            f"- {text}, survival (pooled over all slices): {_fmt_ci(pooled)}. "
            f"Interval above zero in {len(pos)} of {n_slices} slices"
            + (f" ({', '.join(pos)})" if pos else "")
            + f"; below zero in {len(neg)}"
            + (f" ({', '.join(neg)})" if neg else "")
            + f"; overlapping zero in {len(null)}."
        )
    deaths = {
        c: (
            statistics.mean(cm[k][c]["deaths_shock"] for k in cm),
            statistics.mean(cm[k][c]["deaths_starvation"] for k in cm),
        )
        for c in EXPERIMENT_CONDITIONS
    }
    shift = (
        deaths["calibrated"][1] > deaths["reactive"][1]
        and deaths["calibrated"][0] < deaths["reactive"][0]
    )
    out.append(
        "- Cause of death (mean per run across slices, shock / starvation): "
        + "; ".join(f"{c} {s:.1f} / {v:.1f}" for c, (s, v) in deaths.items())
        + (
            ". Calibrated agents had fewer shock deaths but more starvation deaths than reactive agents."
            if shift
            else "."
        )
    )
    sens = sensitivity["by_cost"]
    signs = {
        _excludes_zero(e["pooled_survival_contrasts"]["calibrated_minus_reactive"])
        for e in sens.values()
    }
    out.append(
        "- Self-model cost sensitivity, pooled calibrated - reactive survival: "
        + "; ".join(
            f"{cost} kJ/step {_fmt_ci(e['pooled_survival_contrasts']['calibrated_minus_reactive'])}"
            for cost, e in sens.items()
        )
        + (
            ". The interval's position relative to zero changes with this stipulated cost."
            if len(signs) > 1
            else ". The interval's position relative to zero is the same at every tested cost."
        )
    )
    return out


def _write_outputs(
    out: Path, rows: list[dict], repeated: bool, seeds: list[int]
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    _validate_rows(rows, REQUIRED_KEYS)
    with (out / "raw_data.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    numeric = [
        k for k, v in rows[0].items() if isinstance(v, (int, float)) and k != "seed"
    ]
    slice_means: dict = {}
    for stress in STRESS_REGIMES:
        for noise in NOISE_LEVELS:
            slice_means[f"{stress}/{noise}"] = {
                cond: {
                    k: statistics.mean(
                        r[k]
                        for r in rows
                        if r["stress"] == stress
                        and r["noise"] == noise
                        and r["condition"] == cond
                    )
                    for k in numeric
                }
                for cond in EXPERIMENT_CONDITIONS
            }
    effects = paired_effects(rows, seeds)
    sensitivity = self_model_cost_sensitivity(seeds, rows)
    (out / "sensitivity_self_model_cost.json").write_text(
        json.dumps(sensitivity, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    summary = {
        "experiment": "EX03 Noisy Lethal Shocks",
        "n_rows": len(rows),
        "verify_repeat": repeated,
        "seeds": seeds,
        "stress_regimes": STRESS_REGIMES,
        "noise_levels": NOISE_LEVELS,
        "conditions": EXPERIMENT_CONDITIONS,
        "regime_parameters": REGIMES,
        "obs_sigma": OBS_SIGMA,
        "model_sigma": MODEL_SIGMA,
        "primary_endpoint": "survival_rate",
        "secondary_endpoints": [
            "alive_fraction",
            "survivor_mean_health",
            "mean_energy_kJ",
            "test_brier",
        ],
        "calibration_protocol": (
            "least-squares shrinkage weight of self-model forecasts toward the stationary prior, "
            f"fitted on an independent {REHEARSAL_STEPS}-step rehearsal history; clipped to [0, 1]"
        ),
        "max_ledger_residual_kJ": max(r["ledger_residual_kJ"] for r in rows),
        "slice_means": slice_means,
    }
    summary["findings"] = derive_findings(summary, effects, sensitivity)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    by = {_key(r): r for r in rows}
    contrasts = []
    for s in seeds:
        for stress in STRESS_REGIMES:
            for noise in NOISE_LEVELS:
                row = {"seed": s, "stress": stress, "noise": noise}
                for left, right, label in CONTRASTS:
                    for ep in ENDPOINTS:
                        row[f"{label}_{ep}"] = (
                            by[(s, stress, noise, left)][ep]
                            - by[(s, stress, noise, right)][ep]
                        )
                contrasts.append(row)
    with (out / "paired_contrasts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(contrasts[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(contrasts)
    (out / "paired_effects.json").write_text(
        json.dumps(effects, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    report = build_report(rows, summary, effects, sensitivity)
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    from tools.guardian_client import score_with_guardian_v4

    guardian = score_with_guardian_v4(report)
    (out / "guardian_v4.json").write_text(
        json.dumps(guardian, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", default=",".join(map(str, REQUIRED_SEEDS)))
    p.add_argument("--stress", default=",".join(STRESS_REGIMES))
    p.add_argument("--noise", default=",".join(NOISE_LEVELS))
    p.add_argument("--conditions", default=",".join(EXPERIMENT_CONDITIONS))
    p.add_argument("--out", default="results/exp03_noisy_lethal_shocks")
    p.add_argument("--verify-repeat", action="store_true")
    p.add_argument(
        "--summary-only",
        action="store_true",
        help="print per-slice condition means instead of writing outputs (for exploration)",
    )
    args = p.parse_args(argv)
    seeds = [int(x) for x in args.seeds.split(",")]
    stresses = args.stress.split(",")
    noises = args.noise.split(",")
    conditions = args.conditions.split(",")
    rows = run_sweep(seeds, stresses, noises, conditions)
    if args.summary_only:
        for stress in stresses:
            for noise in noises:
                for cond in conditions:
                    sel = [
                        r
                        for r in rows
                        if r["stress"] == stress
                        and r["noise"] == noise
                        and r["condition"] == cond
                    ]
                    print(
                        f"{stress:9s} {noise:5s} {cond:13s} "
                        f"surv={statistics.mean(r['survival_rate'] for r in sel):.3f} "
                        f"alive={statistics.mean(r['alive_fraction'] for r in sel):.3f} "
                        f"shock/starve={statistics.mean(r['deaths_shock'] for r in sel):.1f}/"
                        f"{statistics.mean(r['deaths_starvation'] for r in sel):.1f} "
                        f"shelter={statistics.mean(r['mean_shelter'] for r in sel):.3f} "
                        f"c={statistics.mean(r['confidence_parameter'] for r in sel):.3f}"
                    )
        return 0
    expected = expected_keys(seeds, stresses, noises, conditions)
    _validate_rows(rows, expected)
    if expected != REQUIRED_KEYS:
        raise SystemExit(
            "writing outputs requires the full required sweep; use --summary-only for subsets"
        )
    repeated = False
    if args.verify_repeat:
        _CALIBRATION_CACHE.clear()
        rows2 = run_sweep(seeds, stresses, noises, conditions)
        if not verify_repeat(rows, rows2):
            raise RuntimeError("repeat run canonical comparison failed")
        repeated = True
    _write_outputs(Path(args.out), rows, repeated, seeds)
    print(f"Wrote {len(rows)} rows to {args.out}; repeat_match={repeated}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
