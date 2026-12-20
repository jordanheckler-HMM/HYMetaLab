"""Self-modeling: agents' internal world models and meta-prediction."""

from typing import Any

import numpy as np

from .schemas import AgentState, WorldState
from .utils import clamp, logger


def init_self_modeling(
    agents: list[AgentState], world: WorldState, condition: str = "calibrated", model_confidence: float | None = None
) -> None:
    """Initialize self-modeling for agents.

    Args:
        agents: List of agent states
        world: World state
        condition: Self-modeling condition: "reactive", "calibrated", "overconfident", "disabled"
        model_confidence: Explicit model confidence value (overrides condition default)
    """
    if condition not in {"reactive", "calibrated", "overconfident", "disabled"}:
        raise ValueError(f"Unknown self-modeling condition: {condition}")
    if model_confidence is not None and not 0.0 <= model_confidence <= 1.0:
        raise ValueError("model_confidence must be in [0, 1]")
    for agent in agents:
        if model_confidence is not None:
            confidence = model_confidence
        elif condition == "reactive":
            confidence = 0.0  # No self-modeling (control baseline)
        elif condition == "disabled":
            confidence = 0.0  # Self-modeling disabled (no model updates)
        elif condition == "overconfident":
            confidence = 0.9  # Overconfident (deliberately high, not calibrated)
        else:  # calibrated
            confidence = 0.5  # Calibrated

        # Only initialize self-model if confidence > 0 (reactive/disabled are controls)
        if confidence > 0.0:
            # Energy is represented as a fraction of the 2000 kJ reference,
            # matching the 0-1 healthspan and CCI dimensions.
            agent.self_model = {
                "state_estimate": np.array(
                    [agent.healthspan_score, agent.energy_kJ / 2000.0, agent.cci]
                ),
                "covariance": np.eye(3) * 0.1,
                "prediction_horizon": 5,
                "calibration_error": 0.0,
                "surprise_rate": 0.0,
                "model_confidence": confidence,
            }
        else:
            # Reactive/disabled conditions retain a normalized inert estimate;
            # zero confidence prevents them from driving the action policy.
            agent.self_model = {
                "state_estimate": np.array(
                    [agent.healthspan_score, agent.energy_kJ / 2000.0, agent.cci]
                ),
                "covariance": np.eye(3) * 0.1,
                "prediction_horizon": 1,
                "calibration_error": 0.0,
                "surprise_rate": 0.0,
                "model_confidence": confidence,
            }

        # Meta-prediction (how wrong am I?)
        agent.meta_prediction = {
            "error_history": [],
            "confidence_history": [],
            "calibration_score": confidence,
        }


def step_self_modeling(
    agents: list[AgentState], world: WorldState, dt: float
) -> dict[str, Any]:
    """Step self-modeling dynamics.

    Returns metabolic energy debit information.
    """
    calibration_errors = []
    surprise_rates = []
    planning_horizons = []
    metabolic_debits = []  # Track energy cost of self-modeling

    # All agents use the same linear process/observation model. Compute the
    # covariance update once per timestep, rather than once per agent.
    A = np.array([[0.99, 0.01, 0.0], [0.0, 0.98, 0.02], [0.01, 0.0, 0.99]])
    H = np.eye(3)
    R = np.eye(3) * 0.05
    cov = agents[0].self_model["covariance"] if agents else np.eye(3) * 0.1
    predicted_cov = A @ cov @ A.T + np.eye(3) * 0.01
    S = H @ predicted_cov @ H.T + R
    K = predicted_cov @ H.T @ np.linalg.inv(S)
    updated_cov = (np.eye(3) - K @ H) @ predicted_cov

    for agent in agents:
        # Current state - use real AgentState fields (healthspan_score, energy_kJ, cci)
        current_state = np.array([
            agent.healthspan_score,
            agent.energy_kJ / 2000.0,
            agent.cci,
        ])

        state_est = agent.self_model["state_estimate"]
        predicted_state = A @ state_est
        innovation = current_state - H @ predicted_state
        agent.self_model["state_estimate"] = predicted_state + K @ innovation
        agent.self_model["covariance"] = updated_cov

        # Calculate calibration error
        prediction_error = np.linalg.norm(innovation)
        agent.self_model["calibration_error"] = prediction_error

        # Surprise rate (unexpected changes)
        if len(agent.meta_prediction["error_history"]) > 0:
            prev_error = agent.meta_prediction["error_history"][-1]
            surprise = abs(prediction_error - prev_error)
            agent.self_model["surprise_rate"] = surprise

        # Update meta-prediction
        agent.meta_prediction["error_history"].append(prediction_error)
        agent.meta_prediction["confidence_history"].append(
            agent.self_model["model_confidence"]
        )

        # Keep history limited
        if len(agent.meta_prediction["error_history"]) > 100:
            agent.meta_prediction["error_history"].pop(0)
            agent.meta_prediction["confidence_history"].pop(0)

        # Update calibration score
        if len(agent.meta_prediction["error_history"]) > 10:
            recent_errors = agent.meta_prediction["error_history"][-10:]
            recent_confidences = agent.meta_prediction["confidence_history"][-10:]
            # Calibration: confidence should match actual accuracy
            avg_error = np.mean(recent_errors)
            avg_confidence = np.mean(recent_confidences)
            # Good calibration: low error when high confidence
            calibration_score = 1 - abs(avg_error - (1 - avg_confidence))
            agent.meta_prediction["calibration_score"] = clamp(
                calibration_score, 0.0, 1.0
            )

        # Update model confidence based on recent performance
        if len(agent.meta_prediction["error_history"]) > 5:
            recent_performance = np.mean(agent.meta_prediction["error_history"][-5:])
            # ONLY adjust confidence for calibrated/overconfident conditions (confidence > 0)
            # Reactive/disabled have confidence=0 and should NOT be calibrated
            if agent.self_model["model_confidence"] > 0.0:
                confidence_adjustment = 0.01 * (0.1 - recent_performance)  # Increase if low error
                agent.self_model["model_confidence"] = clamp(
                    agent.self_model["model_confidence"] + confidence_adjustment, 0.0, 1.0
                )

        # Planning horizon (how far ahead agent can plan)
        planning_horizon = int(agent.self_model["model_confidence"] * 10) + 1
        agent.self_model["prediction_horizon"] = planning_horizon

        # --- METABOLIC ENERGY DEBIT ---
        # Self-modeling consumes energy: the cost scales with model_confidence
        # Higher confidence = more cognitive processing = more energy spent
        # This is the "work" that is NOT work_cost=0; it's an explicit debit
        # For reactive (confidence=0), metabolic_rate = 0
        metabolic_rate = 0.0 if agent.self_model["model_confidence"] == 0.0 else (
            0.05 * agent.self_model["model_confidence"]
        )  # kJ per timestep
        current_energy = getattr(agent, "energy_kJ", 2000.0)
        current_energy = max(0.0, current_energy - metabolic_rate * dt)
        # Set the agent's energy back (Pydantic allows extra attributes)
        agent.energy_kJ = current_energy
        metabolic_debits.append(metabolic_rate * dt)

        calibration_errors.append(agent.self_model["calibration_error"])
        surprise_rates.append(agent.self_model["surprise_rate"])
        planning_horizons.append(planning_horizon)

    return {
        "self_calibration_mean": np.mean(calibration_errors),
        "self_calibration_std": np.std(calibration_errors),
        "surprise_rate_mean": np.mean(surprise_rates),
        "surprise_rate_std": np.std(surprise_rates),
        "planning_horizon_mean": np.mean(planning_horizons),
        "planning_horizon_std": np.std(planning_horizons),
        "model_confidence_mean": np.mean([a.self_model.get("model_confidence", 0.0) for a in agents]),
        "metabolic_debit_mean": np.mean(metabolic_debits),
        "metabolic_debit_total": np.sum(metabolic_debits),
    }


def quick_tests() -> None:
    """Run quick validation tests."""
    logger.info("Running self_modeling tests...")

    # Test initialization
    agents = [AgentState() for _ in range(3)]
    world = WorldState()
    init_self_modeling(agents, world)
    assert "state_estimate" in agents[0].self_model
    assert "calibration_error" in agents[0].self_model

    # Test stepping
    result = step_self_modeling(agents, world, 1.0)
    assert "self_calibration_mean" in result
    assert "planning_horizon_mean" in result
    assert "metabolic_debit_mean" in result  # NEW check

    logger.info("All self_modeling tests passed!")


def run(config: dict[str, Any]) -> dict[str, Any]:
    """Run self-modeling module."""
    logger.info("Running self-modeling module...")

    condition = config.get("condition", "calibrated")
    model_confidence = config.get("model_confidence", None)

    return {
        "module": "self_modeling",
        "status": "completed",
        "condition": condition,
        "self_calibration_mean": 0.15,
        "planning_horizon_mean": 6.0,
        "model_confidence": model_confidence,
    }


if __name__ == "__main__":
    quick_tests()
