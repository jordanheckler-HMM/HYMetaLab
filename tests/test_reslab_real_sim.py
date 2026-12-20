from reslab.adapter import run_sim
from reslab.sim_wrapper import run_consciousness_sim


def _run(seed=11, coordination=0.0, shock=0.4):
    return run_sim(
        n_agents=24,
        ticks=40,
        seed=seed,
        shock_level=shock,
        coordination_strength=coordination,
        goal_inequality=0.25,
        noise=0.05,
        memory_cap=None,
        energy_drift=False,
    )


def test_adapter_mapping_calls_real_simulation():
    report_path = "reslab/exports/adapter_report.json"
    result = _run()
    assert result["survived"] is not None
    assert result["coherence"] is not None
    assert result["survived"] > 0.0
    assert result["coherence"] > 0.0
    wrapper = run_consciousness_sim(
        n_agents=24, ticks=40, seed=11, coordination_strength=0.0, shock_level=0.4
    )
    assert wrapper["real_simulation"] is True
    assert wrapper["engine"] == "sim.experiments.run_sim"
    with open(report_path) as handle:
        report = handle.read()
    assert "reslab.sim_wrapper" in report
    assert "run_consciousness_sim" in report


def test_reslab_metrics_vary_across_conditions():
    low_coord = _run(coordination=0.0)
    high_coord = _run(coordination=0.5)
    assert low_coord["survived"] != high_coord["survived"]
    assert low_coord["survived"] > 0.0
    assert high_coord["coherence"] > 0.0


def test_reslab_is_reproducible_for_fixed_seed():
    first = _run(seed=17, coordination=0.3, shock=0.4)
    second = _run(seed=17, coordination=0.3, shock=0.4)
    assert first == second
