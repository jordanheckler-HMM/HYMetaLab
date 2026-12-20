# Step 3 verified experiment

study_id: step3_verified_coord_shock_sweep
classification: UNDER_REVIEW
seeds: [11, 17, 23, 29, 35]
preregistration: this bounded comparison was planned before the saved run.
data_availability: results/verified_step3/
code_availability: github.com/jordanheckler-HMM/HYMetaLab
reproduction_instructions: python scripts/run_verified_step3.py --seeds 11,17,23,29,35 --out results/verified_step3 --verify-repeat

This note reports a real multi-seed run of the agent-world simulation.
Stability Lab called the real simulation, CCI math scored the measured
calibration, coherence, emergence, and noise, and Guardian v4 scored this report.

Agents per run: 24. Ticks per run: 40.
Saved condition rows: 35.

## Coordination sweep at shock 0.40

- coordination 0.0: mean survival 1.0000, mean coherence 0.1235, mean CCI 0.0003
- coordination 0.3: mean survival 0.7917, mean coherence 0.1243, mean CCI 0.0003
- coordination 0.5: mean survival 0.3583, mean coherence 0.1269, mean CCI 0.0003
- coordination 0.8: mean survival 0.0583, mean coherence 0.1310, mean CCI 0.0002

## Shock sweep at coordination 0.30

- shock 0.2: mean survival 0.7917, mean coherence 0.1243, mean CCI 0.0003
- shock 0.4: mean survival 0.7917, mean coherence 0.1243, mean CCI 0.0003
- shock 0.6: mean survival 0.8083, mean coherence 0.1243, mean CCI 0.0003
- shock 0.8: mean survival 0.7583, mean coherence 0.1244, mean CCI 0.0003

## Guardian v4

- Guardian alignment score: 78.44/100
- Passes Guardian v4 threshold: True

These numbers may change if the seeds or model settings change.
A later run with the same command is expected to reproduce this summary.

Rerun: `python scripts/run_verified_step3.py --seeds 11,17,23,29,35 --out results/verified_step3 --verify-repeat`
