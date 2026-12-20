---
title: README.md
date: 2025-10-16
version: draft
t48803d4054
---

Sim package
===========

Utilities for writing/validating simulation outputs and a tiny deterministic smoke-run.

Quick start
-----------

Run the smoke-run (no external data required):

```bash
python3 smoke_run.py
```

This creates `outputs/smoke_<timestamp>/` with `run_manifest.json` and `decisions.jsonl` and validates the JSONL file against the schema in `schema/`.

Analysis
--------
Use `examples/quick_analysis.py` to plot average reported confidence from a run:

```bash
python3 examples/quick_analysis.py outputs/smoke_YYYYMMDD_HHMMSS
```


## Methods
`sim/` is the modular agent-world package. Stability Lab and AutoLab call `sim.experiments.run_sim`. The first verified multi-seed run is saved in `results/verified_step3/`.

## Limitations
A smoke-run or a short simulation is a software check. It is not, by itself, a completed research study. Check `RESEARCH_AUDIT.md` before treating a saved output as real.

## Evidence and links
- Package runner: `sim/experiments.py`
- Stability Lab wrapper: `reslab/sim_wrapper.py`
- Verified experiment: `results/verified_step3/REPORT.md`
