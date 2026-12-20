# EX02: Self-modeling under external shocks

## Design

This deterministic simulation compares reactive, calibrated self-modeling, and deliberately overconfident self-modeling across 10 paired seeds and four external-shock severities (120 conditions). Each seed shares the same initial agent states across conditions. The shock is applied at timestep 500 and scales agent damage, healthspan, cognition, and energy. Self-modeling incurs an explicit energy debit.

## Calibration protocol and policy

All conditions use a common confidence-free model through t=499. One-step-ahead normalized forecast residuals from the held-out pre-shock window t=400..499 are computed as `min(1, ||innovation||₂ / sqrt(3))` and pooled across agents and timesteps. The calibrated confidence parameter is `1 - mean(held-out normalized error)`. The overconfident manipulation sets confidence to 1.0 regardless of that measured target; reactive sets it to 0.0. Both self-modeling conditions use the identical action equation `min(0.60, 0.60 × confidence × min(1, prediction_error / 0.3))`; no condition-specific multiplier is applied. This is a model-internal held-out calibration protocol, not empirical calibration against external data.

Calibration metrics are recorded per row and summarized in `summary.json` (confidence, held-out error, accuracy target, and absolute calibration gap). Paired effects in `paired_effects.json` average the four severities within each of 10 seeds and report two-sided 95% t intervals (df=9). These intervals are descriptive with a small fixed seed set; they are not significance claims.

The reactive control has no self-model-driven conservation action. This simulation does not establish general benefits of self-modeling; outcomes describe only this stipulated model and its fixed parameters/seeds.

## Study metadata

- study_id: EX02-self-modeling-shock
- classification: UNDER_REVIEW
- seeds: [11, 17, 23, 29, 35, 41, 47, 53, 59, 67]
- preregistration: not preregistered
- data_availability: `results/exp02_self_modeling_shock/raw_data.csv`, `paired_contrasts.csv`, `paired_effects.json`, and `summary.json`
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

## Calibration metrics by condition

| Condition | Confidence | Mean holdout error | Accuracy target | Absolute gap |
|---|---:|---:|---:|---:|
| reactive | 0.000000 | 0.009517 | 0.990483 | 0.990483 |
| calibrated | 0.990483 | 0.009517 | 0.990483 | 0.000000 |
| overconfident | 1.000000 | 0.009517 | 0.990483 | 0.009517 |
