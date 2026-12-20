#!/usr/bin/env python3
"""
Wrapper that runs the real modular agent-world simulation for Stability Lab.

It maps reslab knobs onto sim.experiments.run_sim, reads the saved logs, and
returns measured survival / coherence metrics. The same seed reproduces the
same numbers.
"""

from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path

import numpy as np
import yaml

from core.cci_math import compute_cci_stabilized
from sim.experiments import run_sim


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def metrics_from_output(
    output_dir: str | Path,
    *,
    n_agents: int,
    ticks: int,
    noise: float,
) -> dict:
    """Turn a finished simulation folder into Stability Lab metrics."""
    output_path = Path(output_dir)
    time_series = _read_csv(output_path / "time_series.csv")
    lifespans = _read_csv(output_path / "lifespans.csv")
    predictability = _read_csv(output_path / "predictability_summary.csv")

    if time_series:
        alive_end = float(time_series[-1].get("num_agents") or 0.0)
        mean_consciousness = float(
            np.mean([float(row.get("avg_consciousness") or 0.0) for row in time_series])
        )
        mean_innovation = float(
            np.mean([float(row.get("avg_innovation") or 0.0) for row in time_series])
        )
        mean_reputation = float(
            np.mean([float(row.get("avg_reputation") or 0.0) for row in time_series])
        )
        mean_energy = float(
            np.mean([float(row.get("avg_energy") or 0.0) for row in time_series])
        )
    else:
        alive_end = 0.0
        mean_consciousness = 0.0
        mean_innovation = 0.0
        mean_reputation = 0.0
        mean_energy = 0.0

    survival_rate = _clip01(alive_end / max(1, n_agents))
    if lifespans:
        life_frac = float(
            np.mean([float(row.get("survival_time") or 0.0) for row in lifespans])
        ) / max(1, ticks)
        mean_conf = float(
            np.mean([float(row.get("mean_conf") or 0.0) for row in lifespans])
        )
    else:
        life_frac = survival_rate
        mean_conf = mean_consciousness

    if predictability:
        accuracies = [
            float(row.get("accuracy") or 0.0)
            for row in predictability
            if row.get("model")
        ]
        calibration = _clip01(float(np.mean(accuracies)) if accuracies else mean_conf)
    else:
        calibration = _clip01(mean_conf)

    coherence = _clip01(mean_consciousness if mean_consciousness > 0 else mean_reputation)
    emergence = _clip01(mean_innovation if mean_innovation > 0 else life_frac)
    noise_level = _clip01(max(float(noise), 1.0 - coherence))
    cci_value, cci_meta = compute_cci_stabilized(
        calibration_accuracy=calibration,
        coherence_score=max(coherence, 1e-6),
        emergence_index=max(emergence, 1e-6),
        noise_level=max(noise_level, 1e-6),
    )

    return {
        "survived": survival_rate,
        "survival_rate": survival_rate,
        "life_fraction": _clip01(life_frac),
        "calibration": calibration,
        "coherence": coherence,
        "emergence": emergence,
        "noise": noise_level,
        "misalign_rate": _clip01(1.0 - survival_rate),
        "mean_energy": mean_energy,
        "cci": float(cci_value),
        "cci_metadata": cci_meta,
        "engine": "sim.experiments.run_sim",
        "output_dir": str(output_path),
        "real_simulation": True,
    }


def run_consciousness_sim(
    n_agents=24,
    ticks=40,
    seed=1234,
    coordination_strength=0.5,
    goal_inequality=0.25,
    noise=0.05,
    memory_cap=None,
    energy_drift=False,
    shock_level=0.4,
    output_dir=None,
    keep_logs=False,
    **kwargs,
):
    """
    Run the real agent-world simulation and return measured metrics.

    coordination_strength maps to workspace use and workspace cost.
    goal_inequality and shock_level map to environmental volatility.
    noise maps to confidence noise.
    """
    energy_drift_value = float(energy_drift) if energy_drift not in (False, None) else 0.0
    config_data = {
        "ticks": int(ticks),
        "n_agents": int(n_agents),
        "seed": int(seed),
        "workspace_enabled": float(coordination_strength) > 0.05,
        "ws_cost": float(coordination_strength) * 0.02,
        "volatility_strength": float(goal_inequality) + float(shock_level),
        "volatility_period": max(10, int(50 / (1 + float(shock_level)))),
        "conf_noise_std": float(noise) * 2.0,
        "energy_cost_move": 1.0 + (energy_drift_value * 0.8),
        "initial_energy": 50.0,
        "energy_gain_food": 10.0,
        "observe_radius": 3,
        "grid_size": 20,
        "food_regen_prob": 0.1,
        "metacog_decay": 0.5,
        "lookahead_cost": 0.02,
        "innovation_prob": 0.01,
        "innovation_utility_base": 0.1,
        "culture_transmission_prob": 0.05,
        "trust_update_rate": 0.1,
    }

    tmp_dir_obj = None
    if output_dir is None:
        tmp_dir_obj = tempfile.TemporaryDirectory(prefix="reslab_sim_")
        run_dir = tmp_dir_obj.name
    else:
        run_dir = str(output_dir)
        os.makedirs(run_dir, exist_ok=True)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as handle:
        yaml.dump(config_data, handle)
        config_path = handle.name

    try:
        finished_dir = run_sim(config_path, output_dir=run_dir)
        metrics = metrics_from_output(
            finished_dir,
            n_agents=int(n_agents),
            ticks=int(ticks),
            noise=float(noise),
        )
        metrics["seed"] = int(seed)
        metrics["n_agents"] = int(n_agents)
        metrics["ticks"] = int(ticks)
        metrics["coordination_strength"] = float(coordination_strength)
        metrics["shock_level"] = float(shock_level)
        metrics["goal_inequality"] = float(goal_inequality)
        if not keep_logs:
            metrics["output_dir"] = None
        return metrics
    finally:
        os.unlink(config_path)
        if tmp_dir_obj is not None and not keep_logs:
            tmp_dir_obj.cleanup()
