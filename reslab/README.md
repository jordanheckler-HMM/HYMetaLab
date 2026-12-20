---
title: README.md
date: 2025-10-16
version: draft
checksum: 9d200f409b77
---

# Stability & Alignment Lab (Adapter Mode)
This lab runs four experiments to help set policy for a **stable, human-aligned multi-agent system**:

1) **coord_sweep**: find the smallest coordination strength that keeps survival near max at shock=0.40  
2) **ineq_ramp**: find the inequality elbow where survival degrades; set cap ~10–20% below it  
3) **shock_chaos**: time series with shock spikes ≥0.50 to test recovery and resilience  
4) **stability_grid**: heatmap at shock=0.50 to identify the safe operating region (coord vs inequality)

### How it uses your sim
- Calls the real modular agent-world simulation through `reslab/adapter.py`.
- `configs/adapter_mapping.yaml` points at `reslab.sim_wrapper.run_consciousness_sim`.
- That wrapper runs `sim.experiments.run_sim` and returns measured survival and coherence.

### Outputs (ALL in `reslab/exports/`)
- `coord_sweep.csv/.png`, `ineq_ramp.csv/.png`, `shock_chaos.csv/.png`, `stability_grid.csv/.png`  
- `adapter_report.json` (what function/args were used)  
- `summary.md` (one-page human readout you can upload back into ChatGPT)

### Quick start
```bash
bash reslab/run.sh
Interpreting results (fast rules)
If coord_sweep says coord_min_for_near_max_survival ≤ 0.60, your 0.60 target is safe; else raise it.
If ineq_ramp elbow < 0.30, drop your inequality cap; if >0.30, you can keep or relax it slightly.
Stability grid: aim to operate in cells where coord ≥ 0.60 and ineq ≤ 0.30 with survival within 2% of grid max.
Chaos: confirm survival recovers quickly after spikes ≥0.50.

---

### What you'll do now

1) Paste the prompt above in Cursor in your sim repo.  
2) Run: `bash reslab/run.sh`.  
3) Upload the contents of `reslab/exports/` here (the **CSV/PNGs + summary.md** are all in one place).

If your sim uses different arg names/returns, just fill `configs/adapter_mapping.yaml` (module, func, argmap, returns) and re-run.

## Methods
Briefly state datasets, parameters, seeds, and procedures.

## Limitations
List key caveats (sampling bias, small N, model assumptions).

## Evidence & Links
- [Link 1](#)
- [Link 2](#)

Epistemic boundary: Results are contingent on dataset scope, fixed seeds, and current model versions; claims are provisional and subject to replication.

## Data Sources
- Primary: Simulation outputs from HYMetaLab framework
- Seeds: Fixed for reproducibility
- Version: Tracked in git repository

## References
1. HYMetaLab Framework Documentation (internal)
2. Guardian v4 Validation System
3. Reproducibility standards per SOP v1.1

**Citation Format:** Author (Year). Title. Framework/Journal.
