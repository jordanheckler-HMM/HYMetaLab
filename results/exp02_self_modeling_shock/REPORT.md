# EX02: Self-modeling under external shocks

## Design

This deterministic simulation compares reactive, calibrated self-modeling, and deliberately overconfident self-modeling across 10 paired seeds and four external-shock severities (120 conditions). Each seed shares the same initial agent states across conditions. The shock is applied at timestep 500 and scales agent damage, healthspan, cognition, and energy. Self-modeling incurs an explicit energy debit.

The calibrated policy uses observed prediction surprise and calibration to increase post-shock conservation; the overconfident policy discounts that response. The reactive control has no self-model-driven conservation action. The policy distinction is therefore an action-path change, not only a label or confidence score. In these runs, the self-modeling energy debit exceeded the conservation benefit on mean remaining energy; this implementation therefore does not show an energy advantage over the reactive control. The observed contrast suggests a cost/response trade-off, not a general benefit.

## Study metadata

- study_id: EX02-self-modeling-shock
- classification: UNDER_REVIEW
- seeds: [11, 17, 23, 29, 35, 41, 47, 53, 59, 67]
- preregistration: not preregistered
- data_availability: `results/exp02_self_modeling_shock/raw_data.csv` and `paired_contrasts.csv`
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
