# Stability and Alignment Lab

This lab runs four sweeps on the real modular agent-world simulation:

1. **coord_sweep**: coordination strength versus survival at shock 0.40
2. **ineq_ramp**: inequality versus survival
3. **shock_chaos**: recovery after larger shocks
4. **stability_grid**: coordination versus inequality

## How it uses the simulation

- `reslab/adapter.py` calls the mapped simulation function.
- `configs/adapter_mapping.yaml` points at `reslab.sim_wrapper.run_consciousness_sim`.
- That wrapper runs `sim.experiments.run_sim` and returns measured survival and coherence.

The older saved files under `reslab/results/` were mostly zeros from the broken adapter path. After Step 3, Stability Lab calls the real simulation. The first verified multi-seed result is in [../results/verified_step3/](../results/verified_step3/).

## Quick start

From the repository root:

```bash
bash reslab/run.sh
```

That script installs `reslab/requirements.txt` and then runs the four sweeps. The sweep configs include `configs/base.yaml`, which is a long run. For a short verified check, use:

```bash
python scripts/run_verified_step3.py --seeds 11,17,23,29,35 --out results/verified_step3 --verify-repeat
```

## Outputs

`bash reslab/run.sh` writes into `reslab/exports/`:

- `coord_sweep.csv` / `.png`
- `ineq_ramp.csv` / `.png`
- `shock_chaos.csv` / `.png`
- `stability_grid.csv` / `.png`
- `adapter_report.json`
- `summary.md`

## Methods

The verified Step 3 run used 24 agents, 40 ticks, and seeds 11, 17, 23, 29, and 35. It swept coordination at shock 0.40 and shock at coordination 0.30. CCI was scored from the measured calibration, coherence, emergence, and noise. Guardian v4 scored the written report.

The longer `reslab/run.sh` sweeps use the settings in `configs/base.yaml` and the four experiment YAML files under `configs/`.

## Limitations

These runs are simulation results. They depend on the current model, the chosen seeds, and the bounded settings. They are not measurements of people, institutions, or the physical world.

The first verified run found that, at shock 0.40, higher coordination went with lower survival. That is a result from this model and these settings. It is not a general policy rule.

## Related docs

- [../README.md](../README.md)
- [../RESEARCH_AUDIT.md](../RESEARCH_AUDIT.md)
- [../results/verified_step3/REPORT.md](../results/verified_step3/REPORT.md)
