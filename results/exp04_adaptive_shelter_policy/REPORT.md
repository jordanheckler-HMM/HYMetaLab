# EX04: Adaptive shelter and energy policy under noisy lethal shocks

## Question

In EX03 every condition used one fixed shelter rule. Self-modeling agents absorbed less shock damage but traded shock deaths for starvation, and pooled survival versus reactive agents was not distinguishable. EX04 asks whether letting each condition tune its shelter and energy policy turns that damage reduction into a survival advantage without starving.

## Design

- World: the EX03 world is imported unchanged (same hazard regimes, observation noise, energy economy, energy ledger, initial agents and random streams). No world parameter was changed for EX04.
- Arms: 3 conditions (reactive, calibrated, overconfident; same confidence weights as EX03) x 2 policy types (`fixed` = the EX03 rule, `tuned` = the rule selected on training seeds).
- Test design: 10 held-out paired test seeds (the EX03 seeds [11, 17, 23, 29, 35, 41, 47, 53, 59, 67]) x 4 stress regimes x 2 noise levels x 6 arms = 480 rows; 40 agents x 600 timesteps each. All arms in a seed/regime/noise cell see the identical world history (common random numbers).
- Training design: 10 independent training seeds [101, 103, 107, 109, 113, 127, 131, 137, 139, 149], disjoint from the test seeds. Each training world uses its own random streams and its own rehearsal-fitted calibration.

## Policy family

```
anticip = clip((p_eff - lam_calm) / (lam_storm - lam_calm), 0, 1)
raw     = clip(gain * anticip + reactive_gain * recent_damage - bias, 0, 1)
guard   = clip(energy / energy_reserve, 0, 1)    (guard = 1 when energy_reserve = 0)
shelter = raw * guard
repair health only while energy > repair_reserve
```

Search grid (3000 policies): `gain` in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0]; `reactive_gain` in [0.0, 0.75, 1.5, 3.0, 5.0]; `bias` in [-0.1, 0.0, 0.1, 0.25, 0.4]; `energy_reserve` in [0.0, 5.0, 15.0, 30.0, 60.0]; `repair_reserve` in [10.0, 30.0, 60.0]. The EX03 rule is gain=1, reactive_gain=1.5, bias=0, energy_reserve=0, repair_reserve=10, and it is in the grid, so tuning can always fall back to it.

`energy_reserve` lets an agent shelter less (and forage more) when its energy is low; `repair_reserve` stops paying for health repair below that energy level. These are the two energy levers aimed at the EX03 shock-versus-starvation trade-off.

## Tuning protocol

For each stress regime x noise level x condition, every grid policy was run on all training seeds. The winner has the most training survivors; ties go to more agent-time alive, then higher mean final energy, then grid order. Only the selected policy was evaluated on the test seeds. The world, grid, training seeds, objective and tie-break were committed before any test-seed evaluation of a tuned policy was run. The grid was widened once (from 1,152 to 3,000 policies) after a training-seed-only look showed many winners on the edges of the first grid; that look did not touch the test seeds.

Energy accounting is unchanged from EX03: every agent carries a ledger (income, metabolism, shelter, self-model, repair, shock energy loss, unpaid deficit at starvation), every run checks that it closes (max residual 9.00e-12 kJ across all test runs), and dead agents count as 0 kJ in mean final energy.

## Selected policies (primary self-model cost)

| Regime | Noise | Condition | gain | reactive_gain | bias | energy_reserve | repair_reserve | Train survival (tuned / fixed) | Test survival (tuned / fixed) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| calm | low | reactive | 0 | 0 | 0 | 0 | 10 | 1.000 / 1.000 | 1.000 / 1.000 |
| calm | low | calibrated | 0 | 0 | 0 | 0 | 10 | 1.000 / 1.000 | 1.000 / 1.000 |
| calm | low | overconfident | 0 | 0 | 0 | 0 | 10 | 1.000 / 1.000 | 1.000 / 1.000 |
| calm | high | reactive | 0 | 0 | 0 | 0 | 10 | 1.000 / 1.000 | 1.000 / 1.000 |
| calm | high | calibrated | 0 | 0 | 0 | 0 | 10 | 1.000 / 1.000 | 1.000 / 1.000 |
| calm | high | overconfident | 0 | 0 | 0 | 0 | 10 | 1.000 / 0.983 | 1.000 / 1.000 |
| repeated | low | reactive | 2 | 5 | 0.4 | 5 | 10 | 0.718 / 0.583 | 0.845 / 0.735 |
| repeated | low | calibrated | 3 | 0 | 0.4 | 15 | 30 | 0.988 / 0.527 | 0.963 / 0.700 |
| repeated | low | overconfident | 3 | 0 | 0.4 | 15 | 30 | 0.988 / 0.537 | 0.963 / 0.720 |
| repeated | high | reactive | 2 | 5 | 0.4 | 5 | 10 | 0.718 / 0.583 | 0.845 / 0.735 |
| repeated | high | calibrated | 3 | 5 | 0.4 | 5 | 30 | 0.657 / 0.512 | 0.760 / 0.685 |
| repeated | high | overconfident | 1 | 5 | 0.1 | 5 | 30 | 0.688 / 0.278 | 0.755 / 0.510 |
| lethal | low | reactive | 3 | 5 | 0 | 30 | 10 | 0.780 / 0.708 | 0.755 / 0.635 |
| lethal | low | calibrated | 4.5 | 5 | 0.25 | 5 | 30 | 0.897 / 0.750 | 0.998 / 0.938 |
| lethal | low | overconfident | 4.5 | 5 | 0.25 | 0 | 30 | 0.905 / 0.740 | 0.998 / 0.953 |
| lethal | high | reactive | 3 | 5 | 0 | 30 | 10 | 0.780 / 0.708 | 0.755 / 0.635 |
| lethal | high | calibrated | 4.5 | 5 | 0.25 | 5 | 30 | 0.767 / 0.693 | 0.870 / 0.665 |
| lethal | high | overconfident | 4.5 | 0 | 0.1 | 5 | 30 | 0.802 / 0.675 | 0.865 / 0.672 |
| extreme | low | reactive | 2 | 5 | 0.4 | 5 | 10 | 0.527 / 0.312 | 0.340 / 0.203 |
| extreme | low | calibrated | 4.5 | 1.5 | 0.4 | 5 | 60 | 0.830 / 0.465 | 0.870 / 0.225 |
| extreme | low | overconfident | 4.5 | 0.75 | 0.4 | 5 | 60 | 0.830 / 0.465 | 0.870 / 0.238 |
| extreme | high | reactive | 2 | 5 | 0.4 | 5 | 10 | 0.527 / 0.312 | 0.340 / 0.203 |
| extreme | high | calibrated | 2 | 5 | 0.4 | 5 | 30 | 0.490 / 0.182 | 0.347 / 0.140 |
| extreme | high | overconfident | 2 | 5 | 0.4 | 5 | 30 | 0.510 / 0.095 | 0.372 / 0.050 |

## Outcomes by slice (test seeds, means over 10 seeds)

| Regime | Noise | Arm | Survival | Alive fraction | Survivor health | Mean energy (kJ) | Mean shelter | Damage absorbed | Deaths: shock / starvation |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| calm | low | reactive / fixed | 1.000 | 1.000 | 0.997 | 347.9 | 0.095 | 9.27 | 0.0 / 0.0 |
| calm | low | reactive / tuned | 1.000 | 1.000 | 0.997 | 418.5 | 0.000 | 9.98 | 0.0 / 0.0 |
| calm | low | calibrated / fixed | 1.000 | 1.000 | 0.998 | 305.8 | 0.099 | 7.82 | 0.0 / 0.0 |
| calm | low | calibrated / tuned | 1.000 | 1.000 | 0.997 | 370.5 | 0.000 | 9.98 | 0.0 / 0.0 |
| calm | low | overconfident / fixed | 1.000 | 1.000 | 0.998 | 306.9 | 0.106 | 6.89 | 0.0 / 0.0 |
| calm | low | overconfident / tuned | 1.000 | 1.000 | 0.997 | 370.5 | 0.000 | 9.98 | 0.0 / 0.0 |
| calm | high | reactive / fixed | 1.000 | 1.000 | 0.997 | 347.9 | 0.095 | 9.27 | 0.0 / 0.0 |
| calm | high | reactive / tuned | 1.000 | 1.000 | 0.997 | 418.5 | 0.000 | 9.98 | 0.0 / 0.0 |
| calm | high | calibrated / fixed | 1.000 | 1.000 | 0.998 | 273.5 | 0.131 | 8.90 | 0.0 / 0.0 |
| calm | high | calibrated / tuned | 1.000 | 1.000 | 0.997 | 370.5 | 0.000 | 9.98 | 0.0 / 0.0 |
| calm | high | overconfident / fixed | 1.000 | 1.000 | 0.998 | 181.3 | 0.264 | 6.87 | 0.0 / 0.0 |
| calm | high | overconfident / tuned | 1.000 | 1.000 | 0.997 | 370.5 | 0.000 | 9.98 | 0.0 / 0.0 |
| repeated | low | reactive / fixed | 0.735 | 0.949 | 0.628 | 45.6 | 0.192 | 57.56 | 10.5 / 0.1 |
| repeated | low | reactive / tuned | 0.845 | 0.961 | 0.680 | 94.0 | 0.065 | 62.80 | 6.0 / 0.2 |
| repeated | low | calibrated / fixed | 0.700 | 0.883 | 0.807 | 90.4 | 0.182 | 32.38 | 0.0 / 12.0 |
| repeated | low | calibrated / tuned | 0.963 | 0.990 | 0.820 | 109.2 | 0.157 | 37.30 | 1.5 / 0.0 |
| repeated | low | overconfident / fixed | 0.720 | 0.884 | 0.815 | 93.4 | 0.180 | 32.13 | 0.0 / 11.2 |
| repeated | low | overconfident / tuned | 0.963 | 0.990 | 0.820 | 109.2 | 0.157 | 37.26 | 1.5 / 0.0 |
| repeated | high | reactive / fixed | 0.735 | 0.949 | 0.628 | 45.6 | 0.192 | 57.56 | 10.5 / 0.1 |
| repeated | high | reactive / tuned | 0.845 | 0.961 | 0.680 | 94.0 | 0.065 | 62.80 | 6.0 / 0.2 |
| repeated | high | calibrated / fixed | 0.685 | 0.936 | 0.568 | 24.8 | 0.236 | 50.19 | 10.3 / 2.3 |
| repeated | high | calibrated / tuned | 0.760 | 0.950 | 0.579 | 31.2 | 0.306 | 40.95 | 9.3 / 0.3 |
| repeated | high | overconfident / fixed | 0.510 | 0.810 | 0.667 | 19.2 | 0.325 | 32.11 | 1.1 / 18.5 |
| repeated | high | overconfident / tuned | 0.755 | 0.951 | 0.586 | 34.1 | 0.297 | 41.53 | 9.8 / 0.0 |
| lethal | low | reactive / fixed | 0.635 | 0.878 | 0.636 | 113.2 | 0.132 | 51.83 | 13.0 / 1.6 |
| lethal | low | reactive / tuned | 0.755 | 0.933 | 0.674 | 48.2 | 0.304 | 45.23 | 8.7 / 1.1 |
| lethal | low | calibrated / fixed | 0.938 | 0.981 | 0.879 | 177.7 | 0.124 | 28.28 | 0.7 / 1.8 |
| lethal | low | calibrated / tuned | 0.998 | 0.999 | 0.916 | 193.3 | 0.136 | 23.30 | 0.1 / 0.0 |
| lethal | low | overconfident / fixed | 0.953 | 0.983 | 0.905 | 191.5 | 0.120 | 25.63 | 0.2 / 1.7 |
| lethal | low | overconfident / tuned | 0.998 | 0.999 | 0.916 | 196.9 | 0.132 | 23.31 | 0.1 / 0.0 |
| lethal | high | reactive / fixed | 0.635 | 0.878 | 0.636 | 113.2 | 0.132 | 51.83 | 13.0 / 1.6 |
| lethal | high | reactive / tuned | 0.755 | 0.933 | 0.674 | 48.2 | 0.304 | 45.23 | 8.7 / 1.1 |
| lethal | high | calibrated / fixed | 0.665 | 0.895 | 0.646 | 85.9 | 0.173 | 46.80 | 8.8 / 4.6 |
| lethal | high | calibrated / tuned | 0.870 | 0.974 | 0.601 | 51.5 | 0.373 | 30.03 | 5.2 / 0.0 |
| lethal | high | overconfident / fixed | 0.672 | 0.891 | 0.793 | 69.8 | 0.280 | 31.92 | 2.8 / 10.3 |
| lethal | high | overconfident / tuned | 0.865 | 0.966 | 0.683 | 57.8 | 0.339 | 30.79 | 5.4 / 0.0 |
| extreme | low | reactive / fixed | 0.203 | 0.719 | 0.154 | 3.2 | 0.240 | 70.26 | 29.9 / 2.0 |
| extreme | low | reactive / tuned | 0.340 | 0.793 | 0.315 | 11.6 | 0.130 | 78.90 | 25.8 / 0.6 |
| extreme | low | calibrated / fixed | 0.225 | 0.680 | 0.587 | 13.0 | 0.258 | 36.87 | 0.1 / 30.9 |
| extreme | low | calibrated / tuned | 0.870 | 0.976 | 0.538 | 53.6 | 0.232 | 47.74 | 5.2 / 0.0 |
| extreme | low | overconfident / fixed | 0.238 | 0.692 | 0.614 | 16.0 | 0.254 | 35.85 | 0.0 / 30.5 |
| extreme | low | overconfident / tuned | 0.870 | 0.976 | 0.540 | 53.7 | 0.231 | 47.80 | 5.2 / 0.0 |
| extreme | high | reactive / fixed | 0.203 | 0.719 | 0.154 | 3.2 | 0.240 | 70.26 | 29.9 / 2.0 |
| extreme | high | reactive / tuned | 0.340 | 0.793 | 0.315 | 11.6 | 0.130 | 78.90 | 25.8 / 0.6 |
| extreme | high | calibrated / fixed | 0.140 | 0.680 | 0.127 | 1.3 | 0.284 | 55.86 | 16.9 / 17.5 |
| extreme | high | calibrated / tuned | 0.347 | 0.803 | 0.232 | 10.4 | 0.258 | 61.10 | 26.0 / 0.1 |
| extreme | high | overconfident / fixed | 0.050 | 0.561 | 0.170 | 0.7 | 0.355 | 34.05 | 1.2 / 36.8 |
| extreme | high | overconfident / tuned | 0.372 | 0.829 | 0.224 | 9.3 | 0.355 | 52.77 | 24.6 / 0.5 |

## Does tuning help each condition? (survival, tuned - fixed, mean [95% t interval])

| Regime | Noise | Reactive | Calibrated | Overconfident |
|---|---|---:|---:|---:|
| calm | low | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| calm | high | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| repeated | low | +0.110 [-0.022, +0.242] | +0.263 [+0.030, +0.495] | +0.242 [+0.025, +0.460] |
| repeated | high | +0.110 [-0.022, +0.242] | +0.075 [-0.006, +0.156] | +0.245 [+0.099, +0.391] |
| lethal | low | +0.120 [-0.024, +0.264] | +0.060 [+0.010, +0.110] | +0.045 [-0.003, +0.093] |
| lethal | high | +0.120 [-0.024, +0.264] | +0.205 [+0.053, +0.357] | +0.192 [+0.035, +0.350] |
| extreme | low | +0.138 [+0.037, +0.238] | +0.645 [+0.406, +0.884] | +0.632 [+0.400, +0.865] |
| extreme | high | +0.138 [+0.037, +0.238] | +0.207 [+0.064, +0.351] | +0.323 [+0.125, +0.520] |

## Does self-modeling beat reactive once everyone is tuned? (survival)

| Regime | Noise | Fixed: calibrated - reactive (EX03) | Tuned: calibrated - reactive | Tuned: overconfident - reactive | Tuned: calibrated - overconfident |
|---|---|---:|---:|---:|---:|
| calm | low | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| calm | high | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| repeated | low | -0.035 [-0.121, +0.051] | +0.117 [+0.005, +0.230] | +0.117 [+0.005, +0.230] | +0.000 [+0.000, +0.000] |
| repeated | high | -0.050 [-0.103, +0.003] | -0.085 [-0.176, +0.006] | -0.090 [-0.187, +0.007] | +0.005 [-0.009, +0.019] |
| lethal | low | +0.302 [+0.115, +0.490] | +0.242 [+0.031, +0.454] | +0.242 [+0.031, +0.454] | +0.000 [+0.000, +0.000] |
| lethal | high | +0.030 [-0.063, +0.123] | +0.115 [+0.045, +0.185] | +0.110 [+0.014, +0.206] | +0.005 [-0.041, +0.051] |
| extreme | low | +0.023 [-0.174, +0.219] | +0.530 [+0.305, +0.755] | +0.530 [+0.305, +0.755] | +0.000 [+0.000, +0.000] |
| extreme | high | -0.062 [-0.149, +0.024] | +0.007 [-0.097, +0.112] | +0.033 [-0.126, +0.191] | -0.025 [-0.111, +0.061] |

## Sensitivity to the self-model energy cost (robustness check)

Calibrated and overconfident policies were re-tuned on the training seeds at each cost and evaluated on the test seeds. Pooled survival differences, mean [95% t interval] over 10 seeds:

| Self-model cost (kJ/step) | Tuned calibrated - tuned reactive | Tuned overconfident - tuned reactive | Fixed calibrated - fixed reactive | Calibrated tuned - fixed |
|---:|---:|---:|---:|---:|
| 0 | +0.153 [+0.112, +0.195] | +0.170 [+0.129, +0.211] | +0.107 [+0.067, +0.147] | +0.138 [+0.081, +0.195] |
| 0.04 | +0.130 [+0.097, +0.164] | +0.146 [+0.107, +0.184] | +0.064 [+0.030, +0.098] | +0.158 [+0.108, +0.208] |
| 0.08 | +0.116 [+0.080, +0.152] | +0.118 [+0.074, +0.161] | +0.026 [-0.014, +0.066] | +0.182 [+0.135, +0.228] |

## Findings

- Tuning picked a policy different from the EX03 fixed rule in 24 of 24 condition-slices (grid of 3000 policies, 10 training seeds).
- Grid coverage: 24 of 24 selected policies sit on an edge of the search grid (lowest or highest gain, reactive_gain or bias; smallest non-zero or largest energy_reserve), so a wider search might find somewhat different rules.
- Selection optimism: mean training survival of the chosen policies is 0.808; the same policies reach 0.813 on the held-out test seeds.
- Reactive: tuned minus fixed rule, survival (pooled) +0.092 [+0.052, +0.132]; starvation deaths per run -0.45 [-1.01, +0.11]; shock deaths per run -3.23 [-5.17, -1.28]. Survival interval above zero in 2 of 8 slices, below zero in 0.
- Calibrated: tuned minus fixed rule, survival (pooled) +0.182 [+0.135, +0.228]; starvation deaths per run -8.59 [-10.30, -6.88]; shock deaths per run +1.31 [-0.11, +2.73]. Survival interval above zero in 5 of 8 slices, below zero in 0.
- Overconfident: tuned minus fixed rule, survival (pooled) +0.210 [+0.157, +0.263]; starvation deaths per run -13.56 [-16.71, -10.41]; shock deaths per run +5.16 [+2.72, +7.60]. Survival interval above zero in 5 of 8 slices, below zero in 0.
- Fixed rule (EX03 baseline), calibrated vs reactive, survival (pooled): +0.026 [-0.014, +0.066]. Interval above zero in 1 of 8 slices (`lethal/low`); below zero in 0; overlapping zero in 7.
- Tuned rules, calibrated vs reactive, survival (pooled): +0.116 [+0.080, +0.152]. Interval above zero in 4 of 8 slices (`repeated/low`, `lethal/low`, `lethal/high`, `extreme/low`); below zero in 0; overlapping zero in 4.
- Tuned rules, overconfident vs reactive, survival (pooled): +0.118 [+0.074, +0.161]. Interval above zero in 4 of 8 slices (`repeated/low`, `lethal/low`, `lethal/high`, `extreme/low`); below zero in 0; overlapping zero in 4.
- Tuned rules, calibrated vs overconfident, survival (pooled): -0.002 [-0.013, +0.009]. Interval above zero in 0 of 8 slices; below zero in 0; overlapping zero in 8.
- Tuned calibrated vs tuned reactive, shock damage absorbed (pooled): -16.68 [-18.88, -14.49]; interval below zero in 6 of 8 slices.
- Cause of death (mean per run across slices, shock / starvation): reactive/fixed 13.35 / 0.93; reactive/tuned 10.12 / 0.48; calibrated/fixed 4.60 / 8.64; calibrated/tuned 5.91 / 0.05; overconfident/fixed 0.66 / 13.62; overconfident/tuned 5.83 / 0.06.
- Across all conditions, tuning moved mean starvation deaths per run from 7.73 to 0.20 and shock deaths from 6.20 to 7.29.
- Self-model cost sensitivity (self-modelers re-tuned at each cost), pooled tuned calibrated - tuned reactive survival: 0 kJ/step +0.153 [+0.112, +0.195]; 0.04 kJ/step +0.130 [+0.097, +0.164]; 0.08 kJ/step +0.116 [+0.080, +0.152]. The interval's position relative to zero is the same at every tested cost.

## Limitations

- This is a stylized simulation with stipulated parameters, not an empirical, biological or clinical model. Results describe this implementation only.
- Tuning is a coarse grid search over one five-parameter rule family; a richer policy class or a different objective could change which condition does better.
- Each policy is tuned per regime and noise level, so agents are assumed to know which regime they are in (as in EX03, where the regime's hazard rates enter the action rule). This is favourable to every condition equally.
- Selection uses 10 training seeds; the train-versus-test survival gap is reported above as a check on selection optimism.
- Calibration is model-internal (fitted on a simulated rehearsal history from the same process), not validated against external data.
- Intervals are descriptive over a fixed set of 10 test seeds and are not significance tests; eight slices and several contrasts are reported without multiplicity correction.
- The self-model cost sensitivity check re-tunes the self-modelers at each cost; it is a robustness check, not the primary analysis.

## Study metadata

- study_id: EX04-adaptive-shelter-policy
- classification: UNDER_REVIEW
- test seeds: [11, 17, 23, 29, 35, 41, 47, 53, 59, 67]
- training seeds: [101, 103, 107, 109, 113, 127, 131, 137, 139, 149]
- preregistration: not preregistered; design frozen in git before the held-out evaluation (see EXPERIMENTS.md)
- data_availability: `results/exp04_adaptive_shelter_policy/raw_data.csv`, `paired_contrasts.csv`, `paired_effects.json`, `summary.json`, `selected_policies.json`, `sensitivity_self_model_cost.json`
- code_availability: `scripts/run_exp04_adaptive_shelter_policy.py` (imports the EX03 world from `scripts/run_exp03_noisy_lethal_shocks.py`)
- reproduction_instructions: `python scripts/run_exp04_adaptive_shelter_policy.py --out results/exp04_adaptive_shelter_policy --verify-repeat`

## Data and code references

- Runner: https://github.com/jordanheckler-HMM/HYMetaLab/blob/main/scripts/run_exp04_adaptive_shelter_policy.py
- Raw results: https://github.com/jordanheckler-HMM/HYMetaLab/tree/main/results/exp04_adaptive_shelter_policy
- Previous experiment (EX03): https://github.com/jordanheckler-HMM/HYMetaLab/tree/main/results/exp03_noisy_lethal_shocks
- Documentation: https://github.com/jordanheckler-HMM/HYMetaLab/blob/main/EXPERIMENTS.md

## Reproducibility

Fixed seeds, seeded NumPy generators per cell and stream, deterministic grid order and tie-breaks, canonical row ordering, complete-row-set, death-accounting and ledger-closure checks. The EX03 fixed-rule arm reproduces the committed EX03 results. verify_repeat = True (an independent second tuning + evaluation pass matched exactly, including every selected policy). The report text is scored by Guardian v4 as a document-quality check only; that score is not evidence for the findings.
