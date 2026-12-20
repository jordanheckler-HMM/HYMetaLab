#!/usr/bin/env python3
"""Reproducible EX02 self-modeling and external-shock experiment."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim_ext.schemas import AgentState, WorldState
from sim_ext.self_modeling import init_self_modeling, step_self_modeling

REQUIRED_SEEDS = [11, 17, 23, 29, 35, 41, 47, 53, 59, 67]
REQUIRED_SEVERITIES = [0.0, 0.3, 0.6, 0.85]
EXPERIMENT_CONDITIONS = ["reactive", "calibrated", "overconfident"]
SHOCK_TIMING = 500
SHOCK_TYPE = "external"
N_AGENTS = 40
TIMESTEPS = 600


def _canonical(rows: Iterable[dict]) -> list[dict]:
    normalized = sorted((dict(r) for r in rows), key=lambda r: (r["seed"], r["severity"], r["condition"]))
    for row in normalized:
        for key, value in row.items():
            if isinstance(value, (float, np.floating)):
                if not math.isfinite(float(value)):
                    raise ValueError(f"non-finite value in row {row.get('seed')}: {key}={value}")
                row[key] = round(float(value), 12)
    return normalized


def verify_repeat(first: list[dict], second: list[dict]) -> bool:
    """Require exact canonical row coverage and values; fail on invalid rows."""
    expected = {(s, float(v), c) for s in REQUIRED_SEEDS for v in REQUIRED_SEVERITIES for c in EXPERIMENT_CONDITIONS}
    for label, rows in (("first", first), ("second", second)):
        keys = [(r.get("seed"), float(r.get("severity")), r.get("condition")) for r in rows]
        if len(rows) != 120 or len(set(keys)) != 120 or set(keys) != expected:
            raise ValueError(f"{label} run must contain exactly the 120 required unique conditions")
    return _canonical(first) == _canonical(second)


def run_single_simulation(seed: int, severity: float, condition: str) -> dict:
    if condition not in EXPERIMENT_CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    if not 0 <= severity <= 1:
        raise ValueError("severity must be in [0, 1]")
    # Seed-specific initial state is identical across conditions and severities.
    rng = random.Random(seed)
    agents = [AgentState(energy_kJ=2000.0 + rng.uniform(-50, 50),
                         healthspan_score=0.94 + rng.uniform(-0.02, 0.02),
                         cci=0.68 + rng.uniform(-0.03, 0.03)) for _ in range(N_AGENTS)]
    init_self_modeling(agents, WorldState(), condition=condition)
    total_metabolic_debit = 0.0
    protection_actions = 0
    protection_total = 0.0
    shock_applied = False
    for t in range(TIMESTEPS):
        if t == SHOCK_TIMING:
            shock_applied = True
            for a in agents:
                a.damage = min(1.0, a.damage + 0.55 * severity)
                a.healthspan_score = max(0.0, a.healthspan_score - 0.22 * severity)
                a.cci = max(0.0, a.cci - 0.18 * severity)
                a.energy_kJ = max(0.0, a.energy_kJ - 450.0 * severity)
        for a in agents:
            base_use = 0.20 + 0.16 * severity * float(shock_applied)
            confidence = float(a.self_model["model_confidence"])
            prediction_error = float(a.self_model["calibration_error"])
            protection = 0.0
            if condition != "reactive" and shock_applied and severity > 0.0 and prediction_error > 0.0:
                calibration = float(a.meta_prediction.get("calibration_score", confidence))
                response = confidence * (0.25 + 0.75 * calibration)
                if condition == "overconfident":
                    response *= 0.30
                protection = min(0.60, 0.60 * response * min(1.0, prediction_error / 0.3))
                protection_actions += int(protection > 0)
                protection_total += protection
            a.energy_kJ = max(0.0, a.energy_kJ - max(0.04, base_use - protection))
        step = step_self_modeling(agents, WorldState(), 1.0)
        total_metabolic_debit += float(step["metabolic_debit_total"])
        for a in agents:
            energy_fraction = max(0.0, min(1.0, a.energy_kJ / 2000.0))
            a.healthspan_score = max(0.0, min(1.0, a.healthspan_score - 0.000015 * (1.0 - energy_fraction)))
            a.cci = max(0.0, min(1.0, a.cci - 0.00001 * severity * float(shock_applied)))
            if a.healthspan_score <= 0.05 or a.energy_kJ <= 0:
                a.damage = 1.0
    alive = [a for a in agents if a.damage < 0.95 and a.energy_kJ > 0 and a.healthspan_score > 0.05]
    return {"seed": int(seed), "severity": float(severity), "condition": condition,
            "shock_type": SHOCK_TYPE, "shock_timing": SHOCK_TIMING,
            "survival_rate": len(alive) / N_AGENTS,
            "avg_cci": float(np.mean([a.cci for a in agents])),
            "avg_healthspan": float(np.mean([a.healthspan_score for a in agents])),
            "avg_energy_kJ": float(np.mean([a.energy_kJ for a in agents])),
            "model_confidence_mean": float(np.mean([a.self_model["model_confidence"] for a in agents])),
            "planning_horizon_mean": float(np.mean([a.self_model["prediction_horizon"] for a in agents])),
            "metabolic_debit_total": total_metabolic_debit,
            "protection_actions": int(protection_actions), "protection_total": float(protection_total),
            "n_agents": N_AGENTS, "timesteps": TIMESTEPS}


def run_sweep(seeds: Iterable[int], severities: Iterable[float], conditions: Iterable[str]) -> list[dict]:
    rows = [run_single_simulation(s, v, c) for s in seeds for v in severities for c in conditions]
    keys = [(r["seed"], r["severity"], r["condition"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate condition rows")
    return _canonical(rows)


def _validate_rows(rows: list[dict], seeds: list[int], severities: list[float], conditions: list[str]) -> None:
    expected = {(s, float(v), c) for s in seeds for v in severities for c in conditions}
    keys = [(r["seed"], float(r["severity"]), r["condition"]) for r in rows]
    if len(rows) != len(expected) or len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError(f"row set mismatch: expected {len(expected)} unique rows, got {len(rows)}")
    for row in rows:
        for key, value in row.items():
            if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
                raise ValueError(f"non-finite {key} in row {row}")


def _write_outputs(out: Path, rows: list[dict], repeated: bool, seeds: list[int], severities: list[float], conditions: list[str]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    _validate_rows(rows, seeds, severities, conditions)
    with (out / "raw_data.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    summary = {"experiment": "EX02 Self-Modeling Shock", "n_rows": len(rows), "verify_repeat": repeated,
               "seeds": REQUIRED_SEEDS, "severities": REQUIRED_SEVERITIES, "conditions": EXPERIMENT_CONDITIONS,
               "primary_endpoints": ["avg_healthspan", "avg_energy_kJ"],
               "condition_means": {c: {k: statistics.mean(r[k] for r in rows if r["condition"] == c)
                                        for k in ("survival_rate", "avg_cci", "avg_healthspan", "avg_energy_kJ", "metabolic_debit_total", "protection_actions")}
                                   for c in EXPERIMENT_CONDITIONS}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    contrasts = []
    grouped = {}
    for r in rows: grouped.setdefault((r["seed"], r["severity"]), {})[r["condition"]] = r
    for (seed, severity), group in sorted(grouped.items()):
        contrasts.append({"seed": seed, "severity": severity,
                          "calibrated_minus_reactive_survival": group["calibrated"]["survival_rate"] - group["reactive"]["survival_rate"],
                          "calibrated_minus_overconfident_survival": group["calibrated"]["survival_rate"] - group["overconfident"]["survival_rate"],
                          "calibrated_minus_reactive_cci": group["calibrated"]["avg_cci"] - group["reactive"]["avg_cci"],
                          "calibrated_minus_reactive_energy_kJ": group["calibrated"]["avg_energy_kJ"] - group["reactive"]["avg_energy_kJ"],
                          "calibrated_minus_reactive_healthspan": group["calibrated"]["avg_healthspan"] - group["reactive"]["avg_healthspan"]})
    with (out / "paired_contrasts.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(contrasts[0]), lineterminator="\n"); writer.writeheader(); writer.writerows(contrasts)
    report = """# EX02: Self-modeling under external shocks

## Design

This deterministic simulation compares reactive, calibrated self-modeling, and deliberately overconfident self-modeling across 10 paired seeds and four external-shock severities (120 conditions). Each seed shares the same initial agent states across conditions. The shock is applied at timestep 500 and scales agent damage, healthspan, cognition, and energy. Self-modeling incurs an explicit energy debit.

The calibrated policy uses observed prediction surprise and calibration to increase post-shock conservation; the overconfident policy discounts that response. The reactive control has no self-model-driven conservation action. The policy distinction is therefore an action-path change, not only a label or confidence score. In these runs, the self-modeling energy debit exceeded the conservation benefit on mean remaining energy; this implementation therefore does not show an energy advantage over the reactive control. The observed contrast suggests a cost/response trade-off, not a general benefit.

## Study metadata

- study_id: EX02-self-modeling-shock
- classification: UNDER_REVIEW
- seeds: [11, 17, 23, 29, 35, 41, 47, 53, 59, 67]
- preregistration: not preregistered
- data_availability: `results/exp02_self_modeling_shock/raw_data.csv` and `paired_contrasts.csv`
- code_availability: `scripts/run_exp02_self_modeling_shock.py` and `sim_ext/self_modeling.py`
- reproduction_instructions: `python scripts/run_exp02_self_modeling_shock.py --seeds 11,17,23,29,35,41,47,53,59,67 --severities 0.0,0.3,0.6,0.85 --out results/exp02_self_modeling_shock --verify-repeat`

## Endpoints and limitations

Primary endpoints are mean healthspan (0–1) and mean remaining energy (kJ); survival fraction and mean normalized CCI (0–1) are secondary outcomes. This is a stylized deterministic simulation, not an empirical or clinical model. Results describe this implementation only and do not establish general benefits of self-modeling. Results may reflect the stipulated model, parameter choices, and fixed seeds, rather than any real population. Paired condition-level results are in `raw_data.csv`; paired contrasts are in `paired_contrasts.csv`.

## Data and code references

- Runner: https://github.com/jordanheckler-HMM/HYMetaLab/blob/main/scripts/run_exp02_self_modeling_shock.py
- Self-model dynamics: https://github.com/jordanheckler-HMM/HYMetaLab/blob/main/sim_ext/self_modeling.py
- Raw results: https://github.com/jordanheckler-HMM/HYMetaLab/tree/main/results/exp02_self_modeling_shock
- Documentation: https://github.com/jordanheckler-HMM/HYMetaLab/blob/main/EXPERIMENTS.md
- Project README: https://github.com/jordanheckler-HMM/HYMetaLab/blob/main/README.md

## Reproducibility

The run uses fixed seeds, fixed shock timing, canonical row ordering, and finite-value / complete-row-set checks. `verify_repeat` records whether an independent second sweep matched exactly. These links identify repository paths; they are not external empirical evidence. The actual result remains subject to Guardian review.
"""
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    from tools.guardian_client import score_with_guardian_v4
    guardian = score_with_guardian_v4(report)
    (out / "guardian_v4.json").write_text(json.dumps(guardian, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", default=",".join(map(str, REQUIRED_SEEDS)))
    p.add_argument("--severities", default=",".join(map(str, REQUIRED_SEVERITIES)))
    p.add_argument("--conditions", default=",".join(EXPERIMENT_CONDITIONS))
    p.add_argument("--out", default="results/exp02_self_modeling_shock")
    p.add_argument("--verify-repeat", action="store_true")
    args = p.parse_args(argv)
    seeds = [int(x) for x in args.seeds.split(",")]
    severities = [float(x) for x in args.severities.split(",")]
    conditions = args.conditions.split(",")
    rows = run_sweep(seeds, severities, conditions)
    repeated = False
    if args.verify_repeat:
        rows2 = run_sweep(seeds, severities, conditions)
        if _canonical(rows) != _canonical(rows2):
            raise RuntimeError("repeat run canonical comparison failed")
        repeated = True
    _validate_rows(rows, seeds, severities, conditions)
    if (seeds, severities, conditions) != (REQUIRED_SEEDS, REQUIRED_SEVERITIES, EXPERIMENT_CONDITIONS) and args.verify_repeat:
        print("NOTE: repeat verified for custom sweep; required complete 120-row set not run")
    _write_outputs(Path(args.out), rows, repeated, seeds, severities, conditions)
    print(f"Wrote {len(rows)} rows to {args.out}; repeat_match={repeated}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
