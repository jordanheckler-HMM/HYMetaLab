# HYMetaLab experiments list

This is the current experiments list. It names studies, runners, and saved outputs that actually exist in this repository, and it uses the same tags as [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md).

The older version of this file listed 96 YAML experiments such as `basic_cci.yaml` and `semantic_emergence.yaml`. Those files are not in the repo. They have been removed from this list.

Tags:

- **real** — ran on the real core simulation, a real wave simulation, or real downloaded data
- **stand-in** — used a shim, a heuristic placeholder, or a dummy runner
- **synthetic** — used made-up, formula-generated, or random demo data
- **broken** — missing data, missing outputs, or a wiring problem
- **retired** — kept in the tree, labeled as a synthetic demo, and not used as a live engine

For the full 98-item inventory, including tools that are not experiments, see [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md) and [research_audit.json](research_audit.json).

---

## Start here: verified and real runs

### First verified repeatable experiment — real

- **Where:** [results/verified_step3/](results/verified_step3/), [scripts/run_verified_step3.py](scripts/run_verified_step3.py)
- **What it is:** A five-seed coordination and shock sweep on the modular agent-world simulation, scored with CCI math and Guardian v4.
- **Rerun:**

```bash
python scripts/run_verified_step3.py --seeds 11,17,23,29,35 --out results/verified_step3 --verify-repeat
```

### EX02 Self-Modeling Shock — real

- **Where:** [scripts/run_exp02_self_modeling_shock.py](scripts/run_exp02_self_modeling_shock.py), [results/exp02_self_modeling_shock/](results/exp02_self_modeling_shock/)
- **What it is:** A multi-seed, multi-severity external-shock experiment comparing a reactive baseline, confidence calibrated from held-out pre-shock prediction error, and an intentionally overconfident 1.0-confidence manipulation. The two self-modeling conditions share one action equation and differ only in confidence; calibration is internal to this simulation, not externally validated. Uses normalized state dimensions and explicit metabolic energy debit. Scored with Guardian v4.
- **Rerun:**

```bash
python scripts/run_exp02_self_modeling_shock.py --seeds 11,17,23,29,35,41,47,53,59,67 --severities 0.0,0.3,0.6,0.85 --out results/exp02_self_modeling_shock --verify-repeat
```

- **Rows**: 120 unique rows (10 seeds × 4 severities × 3 conditions)
- **Conditions**: reactive (confidence=0), calibrated (confidence = 1 − mean normalized one-step forecast error on the pre-shock holdout t=400..499), overconfident (confidence=1.0 regardless of held-out accuracy)
- **Action policy**: calibrated and overconfident conditions use the same equation; only confidence differs. No condition-specific response multiplier.
- **Calibration outputs**: row-level confidence, holdout error, target accuracy, and absolute calibration gap; condition means in `summary.json`
- **Paired effects**: `paired_effects.json` gives seed-paired mean differences and descriptive 95% t intervals across 10 seed-level means (no significance claim)
- **Shock**: external, timing t=500, severity 0.0–0.85
- **Primary endpoints**: mean healthspan (0–1) and mean remaining energy (kJ); survival rate and mean CCI are also reported as secondary endpoints
- **Metabolic energy debit**: explicit kJ cost scaling with model_confidence (0.05 × conf kJ/timestep)

### EX03 Noisy Lethal Shocks — real

Not to be confused with "EX03 dispersion" in the light series below.

- **Where:** [scripts/run_exp03_noisy_lethal_shocks.py](scripts/run_exp03_noisy_lethal_shocks.py), [results/exp03_noisy_lethal_shocks/](results/exp03_noisy_lethal_shocks/)
- **What it is:** A follow-up to EX02 in a noisy world where shocks are random, repeat and can kill. A hidden calm/storm hazard regime drives shocks. Each agent sees a private noisy warning signal and decides how much to shelter, where sheltering costs energy and income, so agents can die from shocks or from starvation. It compares reactive, calibrated and overconfident agents. All three share one action equation and differ only in how much weight (0 / holdout-fitted / 1.0) they give their self-model's forecast. Calibration is fitted on an independent simulated rehearsal history, which is internal to this simulation and not externally validated. Scored with Guardian v4 as a document-quality check only.
- **Rerun:**

```bash
python scripts/run_exp03_noisy_lethal_shocks.py --out results/exp03_noisy_lethal_shocks --verify-repeat
```

- **Rows**: 240 unique rows (10 seeds × 4 stress regimes × 2 noise levels × 3 conditions), 40 agents × 600 timesteps each
- **Stress regimes**: calm, repeated, lethal, extreme. Parameters were set by checking reactive-condition survival only, before any self-modeling comparison was run.
- **Noise levels**: low (the self-model's noise assumption is correct) and high (the self-model's noise assumption is wrong)
- **Primary endpoint**: survival rate. Secondary endpoints: alive fraction, survivor health, mean energy, shock damage absorbed, Brier score, and deaths by cause.
- **Energy ledger**: per-agent ledger (income, metabolism, shelter, self-model, repair, shock energy, unpaid deficit), checked to close in every run
- **Paired effects**: `paired_effects.json` / `paired_contrasts.csv` give seed-paired differences with descriptive 95% t intervals (10 seeds, no significance claims)
- **Robustness**: `sensitivity_self_model_cost.json` reruns the self-modeling conditions at self-model costs of 0, 0.04 and 0.08 kJ/step

### EX04 Adaptive Shelter Policy — real

- **Where:** [scripts/run_exp04_adaptive_shelter_policy.py](scripts/run_exp04_adaptive_shelter_policy.py), [results/exp04_adaptive_shelter_policy/](results/exp04_adaptive_shelter_policy/)
- **What it is:** A follow-up to EX03 on the same world (imported unchanged). In EX03 every condition used one fixed shelter rule. Here each condition (reactive, calibrated, overconfident) may tune a five-parameter shelter and energy rule (forecast gain, reaction to recent damage, a shelter offset, an energy reserve below which it shelters less, and an energy reserve below which it stops paying for repair). Tuning is a grid search scored only on 10 training seeds that are separate from the 10 EX03 test seeds. The selected rule and the EX03 fixed rule are then compared on the held-out test seeds. Scored with Guardian v4 as a document-quality check only.
- **Rerun:**

```bash
python scripts/run_exp04_adaptive_shelter_policy.py --out results/exp04_adaptive_shelter_policy --verify-repeat
```

- **Rows**: 480 unique test rows (10 seeds × 4 stress regimes × 2 noise levels × 3 conditions × 2 policy types: fixed, tuned), 40 agents × 600 timesteps each
- **Tuning**: 3,000-policy grid; objective = most training survivors, ties broken by agent-time alive, then mean final energy, then grid order. The design (world, grid, training seeds, objective) was committed in `f90dca53` before any tuned policy was run on a test seed. The grid was widened once, from 1,152 policies, after a training-seed-only look.
- **Check against EX03**: the fixed-rule arm reproduces the committed EX03 results (same survivors and deaths in every row)
- **Energy ledger**: same per-agent ledger as EX03, checked to close in every run; dead agents count as 0 kJ in mean final energy
- **Outputs**: `selected_policies.json`, `paired_effects.json` / `paired_contrasts.csv` (seed-paired differences with descriptive 95% t intervals, no significance claims), `sensitivity_self_model_cost.json` (self-modelers re-tuned at 0, 0.04 and 0.08 kJ/step)

### Core agent world — real

- **Where:** [01_CORE_SIMULATION/main.py](01_CORE_SIMULATION/main.py)
- **What it is:** A tick-based agent world. No committed `agents_tick.csv` from a saved run was found in this checkout.
- **Short run:**

```bash
python 01_CORE_SIMULATION/main.py --ticks 20 --agents 10 --seed 11 --no-analysis --log-dir /tmp/hymetalab_core_smoke
```

### Modular simulation package — real

- **Where:** [sim/experiments.py](sim/experiments.py), [sim/world.py](sim/world.py), [sim/run_study.py](sim/run_study.py)
- **What it is:** The simulation Stability Lab and AutoLab call. Launch the study wrapper as `python -m sim.run_study --config <modular-simulation.yaml>`. Direct `python sim/run_study.py` fails from the repository root.

### Extended simulation package — real

- **Where:** [sim_ext/extended_sweep.py](sim_ext/extended_sweep.py), [sim_ext/self_modeling.py](sim_ext/self_modeling.py)
- **What it is:** Real simulation code with its own AgentState/WorldState model. It is not the same engine as `01_CORE_SIMULATION/main.py`.

### Stability Lab sweeps — real

- **Where:** [reslab/](reslab/), [reslab/adapter.py](reslab/adapter.py), [configs/coord_sweep.yaml](configs/coord_sweep.yaml)
- **What it is:** Coordination, inequality, shock, and stability sweeps that call the real modular simulation.
- **Notes:** [reslab/README.md](reslab/README.md)
- **Full lab script:** `bash reslab/run.sh` (this is a longer sweep; the verified short run is the Step 3 command above)

### AutoLab bounded runs — real

- **Where:** [auto_lab.py](auto_lab.py), [lab_techs_runner.py](lab_techs_runner.py), [autolab/knowledge.json](autolab/knowledge.json)
- **What it is:** AutoLab Lite now runs the real simulation and scores the report with Guardian v4.
- **Run one cycle:**

```bash
python auto_lab.py 1
```

### EX01 light-speed wavefront timing — real

- **Where:** [ex01_wavefront_timing.py](ex01_wavefront_timing.py), [light_experiments_framework.py](light_experiments_framework.py), [HYMetaLab/light/EX01_LIGHT_SPEED/20251020/seed_17/summary.json](HYMetaLab/light/EX01_LIGHT_SPEED/20251020/seed_17/summary.json)
- **What it is:** A 1D wave simulation that records detector arrival times. Seed 17 reported `c_mean_ms` about 2.987e8 against `theoretical_c_ms` 2.998e8.
- **Run:**

```bash
python ex01_wavefront_timing.py
```

---

## Light series EX02–EX24

These folders and runners exist. Only EX01 is tagged real.

| Experiment | Tag | Code | Saved output |
|---|---|---|---|
| EX02 Snell's law | stand-in | [light_experiments_ex02_ex12.py](light_experiments_ex02_ex12.py) | [HYMetaLab/light/EX02_SNELL/](HYMetaLab/light/EX02_SNELL/) |
| EX03 dispersion | broken | [light_experiments_ex02_ex12.py](light_experiments_ex02_ex12.py) | [HYMetaLab/light/EX03_DISPERSION/20251020/seed_11/summary.json](HYMetaLab/light/EX03_DISPERSION/20251020/seed_11/summary.json) |
| EX04 Michelson-Morley | stand-in | [light_experiments_ex02_ex12.py](light_experiments_ex02_ex12.py) | [HYMetaLab/light/EX04_MICHELSON/](HYMetaLab/light/EX04_MICHELSON/) |
| EX05 Sagnac ring | stand-in | [light_experiments_ex02_ex12.py](light_experiments_ex02_ex12.py) | [HYMetaLab/light/EX05_SAGNAC/](HYMetaLab/light/EX05_SAGNAC/) |
| EX06 Fizeau drag | stand-in | [light_experiments_ex02_ex12.py](light_experiments_ex02_ex12.py) | [HYMetaLab/light/EX06_FIZEAU/](HYMetaLab/light/EX06_FIZEAU/) |
| EX07 light clock | stand-in | [light_experiments_ex02_ex12.py](light_experiments_ex02_ex12.py) | [HYMetaLab/light/EX07_LIGHT_CLOCK/](HYMetaLab/light/EX07_LIGHT_CLOCK/) |
| EX08 relativistic Doppler | stand-in | [light_experiments_ex02_ex12.py](light_experiments_ex02_ex12.py) | [HYMetaLab/light/EX08_DOPPLER/](HYMetaLab/light/EX08_DOPPLER/) |
| EX09 velocity addition | stand-in | [light_experiments_ex02_ex12.py](light_experiments_ex02_ex12.py) | [HYMetaLab/light/EX09_VEL_ADD/](HYMetaLab/light/EX09_VEL_ADD/) |
| EX10 graded-index lensing | stand-in | [light_experiments_ex02_ex12.py](light_experiments_ex02_ex12.py) | [HYMetaLab/light/EX10_LENSING/](HYMetaLab/light/EX10_LENSING/) |
| EX11 Shapiro delay | stand-in | [light_experiments_ex02_ex12.py](light_experiments_ex02_ex12.py) | [HYMetaLab/light/EX11_SHAPIRO/](HYMetaLab/light/EX11_SHAPIRO/) |
| EX12 bandwidth versus timing | stand-in | [light_experiments_ex02_ex12.py](light_experiments_ex02_ex12.py) | [HYMetaLab/light/EX12_BANDWIDTH/](HYMetaLab/light/EX12_BANDWIDTH/) |
| EX13 photoelectric effect | stand-in | [light_experiments_phase2.py](light_experiments_phase2.py) | [HYMetaLab/light_phase2/EX13_PHOTOELECTRIC/](HYMetaLab/light_phase2/EX13_PHOTOELECTRIC/) |
| EX14 Compton scattering | stand-in | [light_experiments_phase2.py](light_experiments_phase2.py) | [HYMetaLab/light_phase2/EX14_COMPTON/](HYMetaLab/light_phase2/EX14_COMPTON/) |
| EX15 2D gravitational lensing | stand-in | [light_experiments_phase2.py](light_experiments_phase2.py) | [HYMetaLab/light_phase2/EX15_LENSING2D/](HYMetaLab/light_phase2/EX15_LENSING2D/) |
| EX16 time delay in curved space | stand-in | [light_experiments_phase2.py](light_experiments_phase2.py) | [HYMetaLab/light_phase2/EX16_TIME_DELAY/](HYMetaLab/light_phase2/EX16_TIME_DELAY/) |
| EX17 double slit | stand-in | [light_experiments_phase2.py](light_experiments_phase2.py) | [HYMetaLab/light_phase2/EX17_DOUBLE_SLIT/](HYMetaLab/light_phase2/EX17_DOUBLE_SLIT/) |
| EX18 metrology | broken | [light_experiments_phase2.py](light_experiments_phase2.py) | [HYMetaLab/light_phase2/EX18_METROLOGY/](HYMetaLab/light_phase2/EX18_METROLOGY/) |
| EX19 entanglement analog | synthetic | [light_experiments_phase3.py](light_experiments_phase3.py) | [HYMetaLab/light_phase3/EX19_ENTANGLEMENT/](HYMetaLab/light_phase3/EX19_ENTANGLEMENT/) |
| EX20 observer density | synthetic | [light_experiments_phase3.py](light_experiments_phase3.py) | [HYMetaLab/light_phase3/EX20_OBSERVER_DENSITY/](HYMetaLab/light_phase3/EX20_OBSERVER_DENSITY/) |
| EX21 meaning resonance | synthetic | [light_experiments_phase3.py](light_experiments_phase3.py) | [HYMetaLab/light_phase3/EX21_MEANING_RESONANCE/](HYMetaLab/light_phase3/EX21_MEANING_RESONANCE/) |
| EX22 energy and information | synthetic | [light_experiments_phase3.py](light_experiments_phase3.py) | [HYMetaLab/light_phase3/EX22_ENERGY_INFO/](HYMetaLab/light_phase3/EX22_ENERGY_INFO/) |
| EX23 CCI telemetry calibration | synthetic | [light_experiments_phase3.py](light_experiments_phase3.py) | [HYMetaLab/light_phase3/EX23_CCI_CALIBRATION/](HYMetaLab/light_phase3/EX23_CCI_CALIBRATION/) |
| EX24 agent feedback | synthetic | [light_experiments_phase3.py](light_experiments_phase3.py) | [HYMetaLab/light_phase3/EX24_AGENT_FEEDBACK/](HYMetaLab/light_phase3/EX24_AGENT_FEEDBACK/) |

Light-series Guardian stamps in [validators/guardian.py](validators/guardian.py) are a stand-in. A pass there is not a Guardian v4 review.

---

## Phase 31–35 studies

| Study | Tag | Files |
|---|---|---|
| Phase 31 distributed neurocoherence | synthetic | [studies/phase31_distributed_neurocoherence.yml](studies/phase31_distributed_neurocoherence.yml), [adapters/phase31_adapter.py](adapters/phase31_adapter.py) |
| Phase 33 cooperative meaning | synthetic | [studies/phase33_coop_meaning.yml](studies/phase33_coop_meaning.yml), [adapters/phase33_coop_meaning.py](adapters/phase33_coop_meaning.py), [studies/PHASE33_STATUS.md](studies/PHASE33_STATUS.md) |
| Phase 33b and 33c follow-up sweeps | synthetic | [studies/phase33b_coop_meaning.yml](studies/phase33b_coop_meaning.yml), [studies/phase33c_coop_meaning.yml](studies/phase33c_coop_meaning.yml) |
| Saved Phase 33 publication table | synthetic | [results/archive/publication_pack_20251015_065829/data/phase33c/phase33_coop_meaning_results.csv](results/archive/publication_pack_20251015_065829/data/phase33c/phase33_coop_meaning_results.csv) |
| Phase 33-A meta-validation | synthetic | [experiments/phase33_meta_validation/study.yml](experiments/phase33_meta_validation/study.yml), [sim/adapters/phase33_meta_adapter.py](sim/adapters/phase33_meta_adapter.py) |
| Neuro CCI study | broken | [studies/neuro_cci.yml](studies/neuro_cci.yml), [adapters/neuro_cci_adapter.py](adapters/neuro_cci_adapter.py) |
| Phase 34 empirical calibration | broken | [studies/phase34_empirical_calibration.yml](studies/phase34_empirical_calibration.yml), [adapters/phase34_empirical_calibration.py](adapters/phase34_empirical_calibration.py) |
| Phase 35 cosmic bridge | synthetic | [studies/phase35_cosmic_bridge.yml](studies/phase35_cosmic_bridge.yml), [adapters/phase35_cosmic_bridge.py](adapters/phase35_cosmic_bridge.py) |
| Phase 35b cross-survey cosmic replication | broken | [studies/phase35b_cross_survey_replication.yml](studies/phase35b_cross_survey_replication.yml), [adapters/phase35b_cross_survey_replication.py](adapters/phase35b_cross_survey_replication.py) |
| Phase 35c cross-domain generalization | broken | [studies/phase35c_cross_domain_generalization.yml](studies/phase35c_cross_domain_generalization.yml), [adapters/phase35c_cross_domain_generalization.py](adapters/phase35c_cross_domain_generalization.py) |

---

## Trust, religion, observation, and AI studies

| Study | Tag | Files |
|---|---|---|
| Trust and survival study grid | stand-in | [studies/trust_survival/study.yml](studies/trust_survival/study.yml), [studies/trust_survival/adapter_trust.py](studies/trust_survival/adapter_trust.py) |
| Saved trust and survival outputs | broken | [studies/trust_survival/study.yml](studies/trust_survival/study.yml), [results/archive/](results/archive/) |
| Trust wave-propagation study | broken | [studies/trust_survival/adapter_trust_wave_propagation.py](studies/trust_survival/adapter_trust_wave_propagation.py) |
| FIS trust and hope stabilizers | synthetic | [studies/fis_trust_hope_stabilizers.yml](studies/fis_trust_hope_stabilizers.yml), [adapters/fis_trust_hope_stabilizers.py](adapters/fis_trust_hope_stabilizers.py) |
| FIS emotion CCI stabilizers | synthetic | [studies/fis_emotion_cci_stabilizers.yml](studies/fis_emotion_cci_stabilizers.yml), [adapters/fis_emotion_cci_stabilizers.py](adapters/fis_emotion_cci_stabilizers.py) |
| FIS AI safety toolkit study | synthetic | [studies/fis_ai_safety_toolkit.yml](studies/fis_ai_safety_toolkit.yml), [adapters/fis_ai_safety_toolkit.py](adapters/fis_ai_safety_toolkit.py) |
| Religion as a Collective Hope Mechanism | broken | [meaning_experiment.py](meaning_experiment.py), [experiments/meaning_experiment.py](experiments/meaning_experiment.py) |
| AI self-rating study path | broken | [ai_consciousness_deep_test.py](ai_consciousness_deep_test.py), [simulation_core.py](simulation_core.py) |
| Consciousness fingerprint outputs | synthetic | [consciousness_fingerprint.py](consciousness_fingerprint.py), [outputs_fingerprint/](outputs_fingerprint/), [outputs_crossseed/](outputs_crossseed/) |
| Agent confidence calibration runs | synthetic | [experiments/calibration_experiment.py](experiments/calibration_experiment.py), [outputs/calibration/](outputs/calibration/) |
| Baby-Universe Lab | synthetic | [baby_universe_lab.py](baby_universe_lab.py) |
| Phase 26F stability plateau | broken | [phase26f_stability_plateau_runner.py](phase26f_stability_plateau_runner.py), [results/archive/](results/archive/) |

---

## OpenLaws, open data, and survey tables

| Item | Tag | Files |
|---|---|---|
| OpenLaws CCI tracking study | stand-in | [openlaws_studies/cci_tracking_v1_0/study.yml](openlaws_studies/cci_tracking_v1_0/study.yml), [openlaws_studies/adapters/cci_tracking_adapter.py](openlaws_studies/adapters/cci_tracking_adapter.py) |
| Open Family mini-labs | stand-in | [open_family/](open_family/), [open_family/openlife_lab/studies/openlife_phase43.yml](open_family/openlife_lab/studies/openlife_phase43.yml) |
| Open-data integration reports | synthetic | [open_data/PHASE5_COMPLETION_REPORT.md](open_data/PHASE5_COMPLETION_REPORT.md), [open_data/synthesis_narrative.md](open_data/synthesis_narrative.md) |
| WVS / ESS / GSS / OECD standardized tables | synthetic | [open_data/standardized/](open_data/standardized/) |
| Open-data standardization script | synthetic | [etl_open.py](etl_open.py), [open_data/etl_processing_log.json](open_data/etl_processing_log.json) |
| Raw WVS, ESS, GSS, and OECD downloads | broken | [open_data/](open_data/), [data_sources/](data_sources/) |
| Real-world validation module | real | [real_world_validation/](real_world_validation/), [real_world_validation/fetchers.py](real_world_validation/fetchers.py) |
| Cached Our World in Data COVID file | real | `.cache/real_world/raw/owid/covid_data.csv` |
| Cached Stooq market file | real | `.cache/real_world/raw/stooq/market_^spx_d.csv` |
| Cached World Bank indicator files | broken | `.cache/real_world/raw/worldbank/gini_ITA.csv`, `.cache/real_world/raw/worldbank/gdp_growth_ITA.csv` |
| Observations pack | synthetic | [observations/](observations/), [observations/meta_info.json](observations/meta_info.json) |

The COVID and Stooq cache paths are real files in this checkout. They are listed here as paths, not as Markdown links, because some tools skip hidden folders.

---

## Retired or leftover runners

| Item | Tag | Files |
|---|---|---|
| Python stand-in simulation server | stand-in | [experiments/runner/python_shim.py](experiments/runner/python_shim.py) |
| Saved gateway experiment results | stand-in, archived | `shim_runs/` was removed from the working tree. See [ARCHIVE_NOTES.md](ARCHIVE_NOTES.md). |
| Experiment gateway | broken | [experiments/runner/plan.ts](experiments/runner/plan.ts), [experiments/runner/dispatch.ts](experiments/runner/dispatch.ts), [experiments/runner/collect.ts](experiments/runner/collect.ts) |
| Toy ultimate-simulation harness | synthetic | [01_CORE_SIMULATION/ultimate_simulation_optimized.py](01_CORE_SIMULATION/ultimate_simulation_optimized.py), [scripts/run_phase31b_sweep.py](scripts/run_phase31b_sweep.py) |
| Saved simulation snapshot from 11 October 2025 | synthetic | [simulation_20251011_213947/results.json](simulation_20251011_213947/results.json) |
| Lightweight simulation stubs | synthetic | [simulation_core.py](simulation_core.py) |
| Retired engine version generators | retired / synthetic | [engines/guardian/run_version.py](engines/guardian/run_version.py), [engines/truthlens/run_version.py](engines/truthlens/run_version.py), [engines/meaningforge/run_version.py](engines/meaningforge/run_version.py), [engines/originchain/run_version.py](engines/originchain/run_version.py), [engines/aletheia/run_version.py](engines/aletheia/run_version.py) |

The `experiments/` folder also contains many older Python experiment scripts, such as [experiments/belief_experiment.py](experiments/belief_experiment.py) and [experiments/survival_experiment.py](experiments/survival_experiment.py). Those files exist. They are not automatically tagged real. Check [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md) before treating a script as a verified result.

---

## Related docs

- [README.md](README.md)
- [RESEARCH_MAPPING.md](RESEARCH_MAPPING.md)
- [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md)
- [ARCHIVE_NOTES.md](ARCHIVE_NOTES.md)
- [API_GUIDE.md](API_GUIDE.md)
