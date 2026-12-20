# EX03: Self-modeling under noisy, unpredictable, lethal shocks

## Question

EX02 found that, in a calm deterministic world where nobody died, self-modeling was only an energy cost and calibrated and overconfident agents barely differed. EX03 asks whether self-modeling and accurate confidence calibration change survival or recovery when the world is noisy, shocks repeat, and shocks can kill.

## Design

- 10 paired seeds x 4 stress regimes x 2 observation-noise levels x 3 conditions = 240 runs; 40 agents x 600 timesteps each.
- A hidden calm/storm regime follows a Markov chain. Shocks are world-level events with regime-dependent probability. Each agent sees a private noisy precursor `y = 1[storm] + N(0, sigma_obs)`. Shock magnitudes (lognormal), foraging income and precursor noise are random.
- Stress regimes: `calm` (hazard calm/storm 0.002/0.03, mean damage scale 0.08); `repeated` (hazard calm/storm 0.01/0.15, mean damage scale 0.1); `lethal` (hazard calm/storm 0.002/0.06, mean damage scale 0.35); `extreme` (hazard calm/storm 0.01/0.15, mean damage scale 0.12).
- Noise levels: `low` sigma_obs = 0.35 (the self-model is correctly specified) and `high` sigma_obs = 1.0 (the self-model, which assumes 0.35, is misspecified).
- Pairing: within each seed/regime/noise cell, all three conditions see the identical regime path, shock events, magnitudes, precursor noise, income noise and initial agent states (common random numbers).

## Agents and causality

All conditions use one action equation; only the confidence weight `c` differs:

```
p_eff = c * r + (1 - c) * p_base
a     = clip((p_eff - lam_calm) / (lam_storm - lam_calm) + 1.5 * recent_damage, 0, 1)
```

`r` is the self-model's one-step hazard forecast from a forward filter over the agent's own noisy precursor; `p_base` is the stationary hazard (the shared prior). Shelter `a` cuts shock damage by `0.75 a` but costs `0.3 a` kJ/step and reduces foraging income by `0.6 a`. Over-sheltering therefore risks starvation, and under-sheltering risks lethal damage. The `recent_damage` term is a reactive response shared by every condition.

- `reactive`: c = 0 (acts on the prior only; no self-model, no self-model energy cost).
- `calibrated`: c = least-squares shrinkage weight of the self-model's forecasts toward the prior, fitted on an independent 1500-step rehearsal history (separate random stream; no agents harmed). Pays a flat self-model cost of 0.08 kJ/step.
- `overconfident`: c = 1.0 regardless of the rehearsal evidence. Pays the same 0.08 kJ/step.

Energy accounting: every agent carries a ledger (income, metabolism, shelter, self-model, repair, shock energy loss, unpaid deficit at starvation). Each run asserts the ledger closes against the final energy (max residual 9.00e-12 kJ across all runs). Death occurs when health reaches 0 (shock) or energy reaches 0 (starvation).

Environment parameters were set by checking reactive-condition survival only (so that survival falls below 1.0 under high stress), before the self-modeling contrasts were computed. The parameters are stipulated, not fitted to any real system.

## Endpoints

Primary endpoint: survival rate at t = 600. Secondary endpoints: alive fraction (agent-time alive / total), mean final health of survivors (recovery), mean final energy (all agents; dead = 0 kJ), test-period Brier score of each condition's risk estimate, deaths by cause.

## Calibration (rehearsal holdout)

| Regime | Noise | Calibrated c (mean over seeds) | Brier: self-model | Brier: prior | Brier: calibrated |
|---|---|---:|---:|---:|---:|
| calm | low | 0.796 | 0.00438 | 0.00445 | 0.00437 |
| calm | high | 0.223 | 0.00453 | 0.00445 | 0.00443 |
| repeated | low | 0.963 | 0.03040 | 0.03297 | 0.03039 |
| repeated | high | 0.333 | 0.03426 | 0.03297 | 0.03252 |
| lethal | low | 0.867 | 0.00792 | 0.00826 | 0.00790 |
| lethal | high | 0.259 | 0.00857 | 0.00826 | 0.00821 |
| extreme | low | 0.940 | 0.03388 | 0.03686 | 0.03385 |
| extreme | high | 0.369 | 0.03783 | 0.03686 | 0.03624 |

## Outcomes by slice (means over 10 seeds)

| Regime | Noise | Condition | Survival | Alive fraction | Survivor health | Mean energy (kJ) | Mean shelter | Test Brier | Deaths: shock / starvation |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| calm | low | reactive | 1.000 | 1.000 | 0.997 | 347.9 | 0.095 | 0.00448 | 0.0 / 0.0 |
| calm | low | calibrated | 1.000 | 1.000 | 0.998 | 305.8 | 0.099 | 0.00447 | 0.0 / 0.0 |
| calm | low | overconfident | 1.000 | 1.000 | 0.998 | 306.9 | 0.106 | 0.00447 | 0.0 / 0.0 |
| calm | high | reactive | 1.000 | 1.000 | 0.997 | 347.9 | 0.095 | 0.00448 | 0.0 / 0.0 |
| calm | high | calibrated | 1.000 | 1.000 | 0.998 | 273.5 | 0.131 | 0.00449 | 0.0 / 0.0 |
| calm | high | overconfident | 1.000 | 1.000 | 0.998 | 181.3 | 0.264 | 0.00459 | 0.0 / 0.0 |
| repeated | low | reactive | 0.735 | 0.949 | 0.628 | 47.3 | 0.192 | 0.02680 | 10.5 / 0.1 |
| repeated | low | calibrated | 0.700 | 0.883 | 0.807 | 90.4 | 0.182 | 0.02548 | 0.0 / 12.0 |
| repeated | low | overconfident | 0.720 | 0.884 | 0.815 | 93.4 | 0.180 | 0.02560 | 0.0 / 11.2 |
| repeated | high | reactive | 0.735 | 0.949 | 0.628 | 47.3 | 0.192 | 0.02680 | 10.5 / 0.1 |
| repeated | high | calibrated | 0.685 | 0.936 | 0.568 | 26.2 | 0.236 | 0.02655 | 10.3 / 2.3 |
| repeated | high | overconfident | 0.510 | 0.810 | 0.667 | 19.2 | 0.325 | 0.02888 | 1.1 / 18.5 |
| lethal | low | reactive | 0.635 | 0.878 | 0.636 | 151.5 | 0.132 | 0.00766 | 13.0 / 1.6 |
| lethal | low | calibrated | 0.938 | 0.981 | 0.879 | 180.6 | 0.124 | 0.00708 | 0.7 / 1.8 |
| lethal | low | overconfident | 0.953 | 0.983 | 0.905 | 192.3 | 0.120 | 0.00706 | 0.2 / 1.7 |
| lethal | high | reactive | 0.635 | 0.878 | 0.636 | 151.5 | 0.132 | 0.00766 | 13.0 / 1.6 |
| lethal | high | calibrated | 0.665 | 0.895 | 0.646 | 101.7 | 0.173 | 0.00772 | 8.8 / 4.6 |
| lethal | high | overconfident | 0.672 | 0.891 | 0.793 | 72.9 | 0.280 | 0.00810 | 2.8 / 10.3 |
| extreme | low | reactive | 0.203 | 0.719 | 0.154 | 8.1 | 0.240 | 0.03981 | 29.9 / 2.0 |
| extreme | low | calibrated | 0.225 | 0.680 | 0.587 | 13.0 | 0.258 | 0.03775 | 0.1 / 30.9 |
| extreme | low | overconfident | 0.238 | 0.692 | 0.614 | 16.0 | 0.254 | 0.03731 | 0.0 / 30.5 |
| extreme | high | reactive | 0.203 | 0.719 | 0.154 | 8.1 | 0.240 | 0.03981 | 29.9 / 2.0 |
| extreme | high | calibrated | 0.140 | 0.680 | 0.127 | 3.4 | 0.284 | 0.03802 | 16.9 / 17.5 |
| extreme | high | overconfident | 0.050 | 0.561 | 0.170 | 0.9 | 0.355 | 0.03886 | 1.2 / 36.8 |

## Paired survival contrasts (mean difference [95% t interval], 10 seeds)

| Regime | Noise | Calibrated - reactive | Overconfident - reactive | Calibrated - overconfident |
|---|---|---:|---:|---:|
| calm | low | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| calm | high | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| repeated | low | -0.035 [-0.121, +0.051] | -0.015 [-0.134, +0.104] | -0.020 [-0.065, +0.025] |
| repeated | high | -0.050 [-0.103, +0.003] | -0.225 [-0.371, -0.079] | +0.175 [+0.051, +0.299] |
| lethal | low | +0.302 [+0.115, +0.490] | +0.318 [+0.118, +0.517] | -0.015 [-0.043, +0.013] |
| lethal | high | +0.030 [-0.063, +0.123] | +0.037 [-0.127, +0.202] | -0.007 [-0.109, +0.094] |
| extreme | low | +0.023 [-0.174, +0.219] | +0.035 [-0.139, +0.209] | -0.013 [-0.041, +0.016] |
| extreme | high | -0.062 [-0.149, +0.024] | -0.152 [-0.328, +0.023] | +0.090 [-0.016, +0.196] |

## Paired damage contrasts (total shock damage absorbed per run, summed over 40 agents)

| Regime | Noise | Calibrated - reactive | Overconfident - reactive | Calibrated - overconfident |
|---|---|---:|---:|---:|
| calm | low | -1.45 [-2.24, -0.66] | -2.38 [-3.88, -0.88] | +0.93 [-0.33, +2.19] |
| calm | high | -0.37 [-0.65, -0.08] | -2.40 [-3.61, -1.20] | +2.03 [+0.77, +3.30] |
| repeated | low | -25.18 [-35.54, -14.82] | -25.43 [-35.72, -15.14] | +0.25 [+0.05, +0.45] |
| repeated | high | -7.37 [-10.35, -4.40] | -25.45 [-36.23, -14.67] | +18.07 [+10.11, +26.04] |
| lethal | low | -23.55 [-31.85, -15.26] | -26.20 [-34.87, -17.53] | +2.64 [-2.25, +7.54] |
| lethal | high | -5.03 [-7.18, -2.88] | -19.92 [-26.76, -13.07] | +14.89 [+9.25, +20.52] |
| extreme | low | -33.38 [-38.53, -28.23] | -34.40 [-38.69, -30.11] | +1.02 [-0.47, +2.51] |
| extreme | high | -14.39 [-20.66, -8.13] | -36.20 [-39.90, -32.51] | +21.81 [+17.85, +25.77] |

## Sensitivity to the self-model energy cost (robustness check)

The self-model cost is a stipulated parameter. The self-modeling conditions were rerun at other costs (the reactive condition does not pay it). Pooled survival differences, mean [95% t interval] over 10 seeds:

| Self-model cost (kJ/step) | Calibrated - reactive | Overconfident - reactive | Calibrated - overconfident |
|---:|---:|---:|---:|
| 0 | +0.107 [+0.067, +0.147] | +0.092 [+0.051, +0.134] | +0.015 [-0.008, +0.037] |
| 0.04 | +0.064 [+0.030, +0.098] | +0.043 [+0.002, +0.083] | +0.021 [-0.002, +0.044] |
| 0.08 | +0.026 [-0.014, +0.066] | -0.000 [-0.053, +0.053] | +0.026 [+0.005, +0.048] |

## Findings

- Survival is a real outcome here: reactive survival ranges from 0.203 (`extreme/low`) to 1.000.
- With `low` observation noise, the rehearsal-fitted calibrated confidence averages 0.891 (range 0.796-0.963) versus the overconfident 1.0.
- With `high` observation noise, the rehearsal-fitted calibrated confidence averages 0.296 (range 0.223-0.369) versus the overconfident 1.0.
- Calibrated vs reactive, shock damage absorbed (pooled): -13.84 [-14.92, -12.76]; interval below zero (less damage) in 8 of 8 slices.
- Overconfident vs reactive, shock damage absorbed (pooled): -21.55 [-23.91, -19.18]; interval below zero (less damage) in 8 of 8 slices.
- Calibrated vs reactive, survival (pooled over all slices): +0.026 [-0.014, +0.066]. Interval above zero in 1 of 8 slices (`lethal/low`); below zero in 0; overlapping zero in 7.
- Overconfident vs reactive, survival (pooled over all slices): -0.000 [-0.053, +0.053]. Interval above zero in 1 of 8 slices (`lethal/low`); below zero in 1 (`repeated/high`); overlapping zero in 6.
- Calibrated vs overconfident, survival (pooled over all slices): +0.026 [+0.005, +0.048]. Interval above zero in 1 of 8 slices (`repeated/high`); below zero in 0; overlapping zero in 7.
- Cause of death (mean per run across slices, shock / starvation): reactive 13.3 / 0.9; calibrated 4.6 / 8.6; overconfident 0.7 / 13.6. Calibrated agents had fewer shock deaths but more starvation deaths than reactive agents.
- Self-model cost sensitivity, pooled calibrated - reactive survival: 0 kJ/step +0.107 [+0.067, +0.147]; 0.04 kJ/step +0.064 [+0.030, +0.098]; 0.08 kJ/step +0.026 [-0.014, +0.066]. The interval's position relative to zero changes with this stipulated cost.

## Limitations

- This is a stylized simulation with stipulated parameters, not an empirical, biological or clinical model. Results describe this implementation only and may not hold under other parameters, policies or seeds.
- The action rule is fixed and not optimized; a different rule could change which condition does better.
- Calibration is model-internal (fitted on a simulated rehearsal history from the same process), not validated against external data.
- Intervals are descriptive over a small fixed set of 10 seeds and are not significance tests; eight slices are reported without multiplicity correction.
- Analysis order: environment parameters were frozen (checked on reactive survival only) and the primary self-model cost (0.08 kJ/step) was fixed before any self-modeling contrast was run. The damage-absorbed endpoint and the self-model cost sensitivity check were added after inspecting the first full results, so they are exploratory, not pre-planned.

## Study metadata

- study_id: EX03-noisy-lethal-shocks
- classification: UNDER_REVIEW
- seeds: [11, 17, 23, 29, 35, 41, 47, 53, 59, 67]
- preregistration: not preregistered
- data_availability: `results/exp03_noisy_lethal_shocks/raw_data.csv`, `paired_contrasts.csv`, `paired_effects.json`, `summary.json`, `sensitivity_self_model_cost.json`
- code_availability: `scripts/run_exp03_noisy_lethal_shocks.py`
- reproduction_instructions: `python scripts/run_exp03_noisy_lethal_shocks.py --out results/exp03_noisy_lethal_shocks --verify-repeat`

## Data and code references

- Runner: https://github.com/jordanheckler-HMM/HYMetaLab/blob/main/scripts/run_exp03_noisy_lethal_shocks.py
- Raw results: https://github.com/jordanheckler-HMM/HYMetaLab/tree/main/results/exp03_noisy_lethal_shocks
- Previous experiment (EX02): https://github.com/jordanheckler-HMM/HYMetaLab/tree/main/results/exp02_self_modeling_shock
- Documentation: https://github.com/jordanheckler-HMM/HYMetaLab/blob/main/EXPERIMENTS.md

## Reproducibility

Fixed seeds, seeded NumPy generators per cell and stream, canonical row ordering, finite-value, complete-row-set and ledger-closure checks. verify_repeat = True (an independent second sweep matched exactly). The report text is scored by Guardian v4 as a document-quality check only; that score is not evidence for the findings.
