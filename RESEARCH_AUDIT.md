# HYMetaLab research audit

This is a plain-English inventory of the saved studies, datasets, and tools in this repo.
It was checked against the code and the saved output files, not against the older status reports.

Checked from commit `17e3ce9065cfe06dba8f1dafaefdedac892ab8be` on `main`, before the clutter cleanup.
The machine-readable copy of the same list is `research_audit.json`.

## Step 3 update

Step 3 wired the real tools and ran the first repeatable multi-seed experiment.

Moved from **broken** or **stand-in** to **real**:

- Stability Lab (`reslab/`) now calls `sim.experiments.run_sim` through `reslab/adapter.py` and `configs/adapter_mapping.yaml`. The saved Step 3 sweep is in `results/verified_step3/`.
- AutoLab Lite now runs that same real simulation and scores the report with Guardian v4.

Still a stand-in, but no longer the AutoLab fallback:

- `tools/guardian_stub.py` is marked test-only. `tools/guardian_client.py` now scores real text with Guardian v4 when the local API is down.

Retired synthetic demos, still labeled **synthetic**:

- `engines/guardian/run_version.py`
- `engines/truthlens/run_version.py`
- `engines/meaningforge/run_version.py`
- `engines/originchain/run_version.py`
- `engines/aletheia/run_version.py`

Those five scripts still draw a seeded random number. They now say they are retired synthetic demos in the docstring, the command-line output, and the JSON (`"synthetic_demo": true`, `"retired": true`).

First verified experiment:

- Command: `python scripts/run_verified_step3.py --seeds 11,17,23,29,35 --out results/verified_step3 --verify-repeat`
- Seeds: 11, 17, 23, 29, 35. Each run used 24 agents and 40 ticks.
- At shock 0.40, mean survival was 1.000 at coordination 0.0, 0.792 at 0.3, 0.358 at 0.5, and 0.058 at 0.8.
- Guardian v4 scored the report 78.44/100.
- Running the same command again reproduced the same numbers.

## How to read the tags

- **real** — ran on the real core simulation, a real wave simulation, or real downloaded data. A real tool can still be a simple writing checker rather than a physics result.
- **stand-in** — used a shim, a heuristic placeholder, or a dummy runner.
- **synthetic** — used made-up, formula-generated, or random demo data.
- **broken** — a wiring problem, a missing download, or zeroed output. Do not trust it until it is fixed.

## Counts

- real: **17**
- stand-in: **27**
- synthetic: **36**
- broken: **18**
- total items: **98**

## Short version

The real pieces worth building on are the core agent simulation code, the CCI math library, the EX01 wave simulation, Guardian v4 as a document checker, MeaningForge and OriginChain as text tools, and the cached COVID and market files.

A large share of the named studies did not run on that core simulation. Phase 33, the trust studies, the FIS studies, and the saved gateway results used formulas, placeholders, or the stand-in server. The WVS, ESS, GSS, and OECD tables are generated demo rows. Several later studies cannot be trusted yet because their input data or saved outputs are missing.

The stand-in gateway files that used to live in `shim_runs/` were removed from the working tree in this cleanup. They are still in git history. See `ARCHIVE_NOTES.md`.


## Core world simulation

### Core agent world simulation

- **Status:** `real`
- **Where:** `01_CORE_SIMULATION/main.py`
- **What we actually found:** This is a real tick-based agent world. The file is a large Consciousness Proxy Simulation with a Simulation class, agents, food, and CSV logging. No committed agents_tick.csv or world_tick.csv from a saved run was found in this checkout.
- **Recommended next step:** Keep & build on

### Modular simulation package

- **Status:** `real`
- **Where:** `sim/experiments.py`, `sim/world.py`, `sim/run_study.py`
- **What we actually found:** sim/experiments.py builds World and Agent objects and runs ticks from study settings. This is working simulation code, separate from the stand-in HTTP shim.
- **Recommended next step:** Keep & build on

### Extended simulation package

- **Status:** `real`
- **Where:** `sim_ext/extended_sweep.py`, `sim_ext/self_modeling.py`
- **What we actually found:** sim_ext runs its own AgentState/WorldState model with modules such as energy and disease. It is real simulation code, but it is not the same engine as 01_CORE_SIMULATION/main.py. No bundled result tree from this package was found.
- **Recommended next step:** Keep & build on

### Bridge that can launch the real simulation

- **Status:** `real`
- **Where:** `adapters/real_sim_shim.py`
- **What we actually found:** This adapter starts a real simulation process (SIM_MAIN_PATH, default main.py) and reads JSON/CSV back. It is not connected to the experiment gateway that produced shim_runs/.
- **Recommended next step:** Fix wiring

### Fake simulation used for adapter tests

- **Status:** `stand-in`
- **Where:** `adapters/fake_sim_main.py`
- **What we actually found:** This writes a deterministic summary from command-line settings. It is a test double, not the world simulation.
- **Recommended next step:** Keep & build on

### Toy research harness labeled as an ultimate simulation

- **Status:** `synthetic`
- **Where:** `01_CORE_SIMULATION/ultimate_simulation_optimized.py`, `scripts/run_phase31b_sweep.py`
- **What we actually found:** The harness docstring calls these toy models. scripts/run_phase31b_sweep.py uses this file as its HARNESS. It is not the agent world in 01_CORE_SIMULATION/main.py.
- **Recommended next step:** Retire/archive

### Saved simulation snapshot from 11 October 2025

- **Status:** `synthetic`
- **Where:** `simulation_20251011_213947/results.json`, `simulation_20251011_213947/run_manifest.json`
- **What we actually found:** results.json holds consciousness, quantum, and biology blocks plus meta.version 0.1-research. That matches the toy harness, not a saved agent-world run.
- **Recommended next step:** Retire/archive

### Lightweight simulation stubs

- **Status:** `synthetic`
- **Where:** `simulation_core.py`
- **What we actually found:** The file says it contains intentionally simple stubs that produce plausible outputs. calibration_experiment.run returns made-up CCI values rather than agent-world logs.
- **Recommended next step:** Retire/archive


## CCI and coherence scoring

### CCI math library

- **Status:** `real`
- **Where:** `core/cci_math.py`, `tests/test_cci_math.py`
- **What we actually found:** compute_cci_stabilized combines calibration accuracy, coherence, emergence, and noise with guards against divide-by-zero. tests/test_cci_math.py exercises this library. This is scoring math, not a saved study result.
- **Recommended next step:** Keep & build on

### CCI helper that fills missing scores with defaults

- **Status:** `stand-in`
- **Where:** `core/cci_math.py`
- **What we actually found:** When coherence or emergence columns are missing, compute_cci_from_data falls back to default scores such as 0.7 and 0.8. Those defaults are placeholders, not measured values.
- **Recommended next step:** Rerun on real simulation

### Coherence sensors

- **Status:** `synthetic`
- **Where:** `coherence_sensors.py`
- **What we actually found:** simulated_local_call invents latency, health, and value numbers with a random generator. The comment says it is simulating polling.
- **Recommended next step:** Retire/archive

### Python stand-in simulation server

- **Status:** `stand-in`
- **Where:** `experiments/runner/python_shim.py`
- **What we actually found:** The file describes itself as a lightweight shim with a fake health check. On each run it writes a finished result immediately. survival_rate, collapse_risk, and the other scores come from hash(runId), not from agents.
- **Recommended next step:** Retire/archive

### Saved gateway experiment results

- **Status:** `stand-in`
- **Where:** `shim_runs/`
- **What we actually found:** Before cleanup this folder held 59,776 JSON files. Sample results such as collective_amplification_9_3.result.json finish in exactly one second and use the same metric names as python_shim.py. The files remain in git history at the pre-cleanup commit. See ARCHIVE_NOTES.md.
- **Recommended next step:** Retire/archive

### Experiment gateway that talks to simulation servers

- **Status:** `broken`
- **Where:** `experiments/runner/plan.ts`, `experiments/runner/dispatch.ts`, `experiments/runner/collect.ts`, `experiments/runner/README.md`
- **What we actually found:** The gateway expects live servers on ports 5201-5209 and collected output under data/gateway/. Those collected result files are not in this checkout, and the saved shim_runs corpus came from the stand-in server.
- **Recommended next step:** Fix wiring


## OpenLaws and case studies

### OpenLaws CCI tracking study

- **Status:** `stand-in`
- **Where:** `openlaws_studies/cci_tracking_v1_0/study.yml`, `openlaws_studies/adapters/cci_tracking_adapter.py`, `openlaws_studies/evals/metrics.py`
- **What we actually found:** openlaws_studies/evals/metrics.py tries to import real metric modules and, when they are missing, returns random scores in fixed bands such as 0.90-0.98. No discovery_results/cci_tracking/ output folder is in the repo.
- **Recommended next step:** Fix wiring

### Open Family mini-labs

- **Status:** `stand-in`
- **Where:** `open_family/`, `open_family/openlife_lab/studies/openlife_phase43.yml`
- **What we actually found:** Study files such as openlife_phase43.yml set data_source: SIMULATION_ONLY. The labs contain protocols and YAML, not saved run tables from the core simulation.
- **Recommended next step:** Rerun on real simulation

### Open-data integration reports

- **Status:** `synthetic`
- **Where:** `open_data/PHASE5_COMPLETION_REPORT.md`, `open_data/synthesis_narrative.md`, `open_data/origin_output.json`
- **What we actually found:** synthesis_narrative.md says all standardized datasets are generated for demonstration and are not real respondent data. The Phase 5 report still records TruthLens 1.000 and MeaningForge 1.000 from the checklist wrappers.
- **Recommended next step:** Fix wiring


## Real-world survey files

### World Values Survey standardized table

- **Status:** `synthetic`
- **Where:** `open_data/standardized/wvs_trust_wellbeing_wave7_standardized.csv`
- **What we actually found:** The file has 1,000 generated rows. record_id values run from wvs_trust_wellbeing_wave7_000000, timestamps advance one day at a time from 2020-01-01, and scores are smooth 0-1 numbers. etl_open.py builds this table with numpy random draws.
- **Recommended next step:** Retire/archive

### European Social Survey standardized table

- **Status:** `synthetic`
- **Where:** `open_data/standardized/ess_wellbeing_trust_round10_standardized.csv`
- **What we actually found:** Same 1,000-row generated schema as the WVS table. This is not a downloaded ESS Round 10 file.
- **Recommended next step:** Retire/archive

### General Social Survey standardized table

- **Status:** `synthetic`
- **Where:** `open_data/standardized/gss_trust_social_capital_2022_standardized.csv`
- **What we actually found:** Same 1,000-row generated schema. This is not a downloaded GSS 2022 file.
- **Recommended next step:** Retire/archive

### OECD standardized table

- **Status:** `synthetic`
- **Where:** `open_data/standardized/oecd_education_collaboration_2023_standardized.csv`
- **What we actually found:** Same 1,000-row generated schema, including random quality_flag values. This is not a downloaded OECD Education at a Glance file.
- **Recommended next step:** Retire/archive

### Cooperative-learning meta-analysis table

- **Status:** `synthetic`
- **Where:** `open_data/standardized/cooperative_learning_meta_2023_standardized.csv`
- **What we actually found:** Same generated 1,000-row pattern as the survey tables.
- **Recommended next step:** Retire/archive

### Open-data standardization script

- **Status:** `synthetic`
- **Where:** `etl_open.py`, `open_data/etl_processing_log.json`
- **What we actually found:** etl_open.py says it is doing simulated standardization and then creates 1,000 fake records with np.random.beta and np.random.choice. It does not download WVS, ESS, GSS, or OECD files.
- **Recommended next step:** Fix wiring

### Raw WVS, ESS, GSS, and OECD downloads

- **Status:** `broken`
- **Where:** `open_data/`, `data_sources/`, `.cache/`
- **What we actually found:** No raw survey download files are in the repo. Only the generated standardized CSVs are present.
- **Recommended next step:** Fix wiring

### Real-world validation module

- **Status:** `real`
- **Where:** `real_world_validation/`, `real_world_validation/fetchers.py`
- **What we actually found:** This module fetches outside series such as Our World in Data COVID, Stooq market prices, and World Bank indicators. It does not contain the WVS/ESS/GSS/OECD survey lane.
- **Recommended next step:** Keep & build on

### Cached Our World in Data COVID file

- **Status:** `real`
- **Where:** `.cache/real_world/raw/owid/covid_data.csv`
- **What we actually found:** The cached file is about 99 MB and starts with real country rows such as Afghanistan on 2020-01-05, with case and death columns.
- **Recommended next step:** Keep & build on

### Cached Stooq market file

- **Status:** `real`
- **Where:** `.cache/real_world/raw/stooq/market_^spx_d.csv`
- **What we actually found:** The cached file has Date, Open, High, Low, Close, Volume columns and rows beginning in 1789. This is downloaded market history, not generated demo rows.
- **Recommended next step:** Keep & build on

### Cached World Bank indicator files

- **Status:** `broken`
- **Where:** `.cache/real_world/raw/worldbank/gini_ITA.csv`, `.cache/real_world/raw/worldbank/gdp_growth_ITA.csv`
- **What we actually found:** Both cached files contain only the indicator metadata header. There are no country-year values to analyze.
- **Recommended next step:** Fix wiring

### Observations pack

- **Status:** `synthetic`
- **Where:** `observations/`, `observations/meta_info.json`
- **What we actually found:** meta_info.json says the oncology, epidemic, and fairness tables are synthetic data generated for Phase 4 testing and are not based on real-world observations.
- **Recommended next step:** Retire/archive


## Phase 31-35 studies

### Phase 33 cooperative meaning study

- **Status:** `synthetic`
- **Where:** `studies/phase33_coop_meaning.yml`, `adapters/phase33_coop_meaning.py`, `studies/PHASE33_STATUS.md`
- **What we actually found:** PHASE33_STATUS.md records about 2 seconds of execution on synthetic data. The adapter comment says TODO: Replace with actual simulation, then computes CCI from a formula plus np.random.normal.
- **Recommended next step:** Rerun on real simulation

### Phase 33b and 33c follow-up sweeps

- **Status:** `synthetic`
- **Where:** `studies/phase33b_coop_meaning.yml`, `studies/phase33c_coop_meaning.yml`, `adapters/phase33_coop_meaning.py`
- **What we actually found:** These configs reuse the same Phase 33 adapter, which still generates formula scores instead of calling the core simulation.
- **Recommended next step:** Rerun on real simulation

### Saved Phase 33 publication table

- **Status:** `synthetic`
- **Where:** `results/archive/publication_pack_20251015_065829/data/phase33c/phase33_coop_meaning_results.csv`
- **What we actually found:** The table has 288 data rows. CCI values sit in a tight band around 0.56, matching the formula adapter rather than a noisy agent-world run.
- **Recommended next step:** Retire/archive

### Phase 33 archive checksums

- **Status:** `broken`
- **Where:** `results/archive/`
- **What we actually found:** results/archive contains 218 .sha256.json sidecar files and 0 zip payloads. The checksum records point at an old local machine path, so the archived study bundles are not in this repo.
- **Recommended next step:** Retire/archive

### Phase 33-A meta-validation

- **Status:** `synthetic`
- **Where:** `experiments/phase33_meta_validation/study.yml`, `sim/adapters/phase33_meta_adapter.py`, `tmp_phase33_test/`
- **What we actually found:** The adapter uses a lightweight random CCI process. tmp_phase33_test saved a run of that stub, including implausibly large CxCI values, not a core-simulation campaign.
- **Recommended next step:** Rerun on real simulation

### Phase 31 distributed neurocoherence

- **Status:** `synthetic`
- **Where:** `studies/phase31_distributed_neurocoherence.yml`, `adapters/phase31_adapter.py`
- **What we actually found:** simulate_agents starts each agent at a random CCI near 0.5 and then applies coupling plus noise. The docstring calls this a surrogate multi-agent simulation.
- **Recommended next step:** Rerun on real simulation

### Neuro CCI study

- **Status:** `broken`
- **Where:** `studies/neuro_cci.yml`, `adapters/neuro_cci_adapter.py`
- **What we actually found:** The adapter looks for EEG tables under data/input/neuro/*.csv. That folder is missing, and no neuro CSV files were found in the repo, so a run would have no participant rows.
- **Recommended next step:** Fix wiring

### Phase 34 empirical calibration

- **Status:** `broken`
- **Where:** `studies/phase34_empirical_calibration.yml`, `adapters/phase34_empirical_calibration.py`
- **What we actually found:** The study expects empirical graphs under data/empirical/. That folder is missing. The adapter then creates synthetic 100-node graphs if the files are absent.
- **Recommended next step:** Fix wiring

### Phase 35 cosmic bridge

- **Status:** `synthetic`
- **Where:** `studies/phase35_cosmic_bridge.yml`, `adapters/phase35_cosmic_bridge.py`
- **What we actually found:** The adapter prints that a cosmic dataset was not found and then creates synthetic cosmic data. data/cosmic/ is not in the repo.
- **Recommended next step:** Fix wiring

### Phase 35b cross-survey cosmic replication

- **Status:** `broken`
- **Where:** `studies/phase35b_cross_survey_replication.yml`, `adapters/phase35b_cross_survey_replication.py`
- **What we actually found:** The adapter raises or skips when a dataset path such as data/cosmic/ is missing. Those cosmic survey catalogs are not in the repo, and no phase35b result folder is committed.
- **Recommended next step:** Fix wiring

### Phase 35c cross-domain generalization

- **Status:** `broken`
- **Where:** `studies/phase35c_cross_domain_generalization.yml`, `adapters/phase35c_cross_domain_generalization.py`
- **What we actually found:** This study also needs node tables that are not present under data/. No committed phase35c output folder was found.
- **Recommended next step:** Fix wiring


## Religion as a Collective Hope Mechanism

### Religion as a Collective Hope Mechanism

- **Status:** `broken`
- **Where:** `meaning_experiment.py`, `experiments/meaning_experiment.py`
- **What we actually found:** meaning_experiment.py is titled Religion as a Collective Hope Mechanism and writes discovery_results/religion_hope_mechanism_<stamp>/. That output folder is not in the repo. results/archive only has checksum sidecars for religion_hope_mechanism zips, and the zip files themselves are missing. The script itself is a self-contained random agent model, not a call into 01_CORE_SIMULATION/main.py.
- **Recommended next step:** Rerun on real simulation


## AI self-rating studies

### AI self-rating studies

- **Status:** `broken`
- **Where:** `ai_consciousness_deep_test.py`, `simulation_core.py`
- **What we actually found:** No file or folder is named as an AI self-rating study. The closest saved program is ai_consciousness_deep_test.py, which writes discovery_results/ai_consciousness_deep_<stamp>/. That folder is missing. The script calls simulation_core stubs and ignores the self_awareness argument because the stub does not accept it. state_diversity is a hand formula, int(units/50) times 1.2.
- **Recommended next step:** Rerun on real simulation

### Consciousness fingerprint outputs

- **Status:** `synthetic`
- **Where:** `consciousness_fingerprint.py`, `outputs_fingerprint/`, `outputs_crossseed/`
- **What we actually found:** consciousness_fingerprint.py builds repeating made-up patterns in synth_run. The saved fingerprint and cross-seed reports come from that generator, not from recorded agent traces.
- **Recommended next step:** Retire/archive

### Agent confidence calibration runs

- **Status:** `synthetic`
- **Where:** `experiments/calibration_experiment.py`, `outputs/calibration/`
- **What we actually found:** The experiment comment says it uses simple synthetic decisions: reported confidence is a true probability plus noise. Saved runs under outputs/calibration/ include decisions.jsonl and calibration_summary.json from that generator. This is the closest saved self-rating-style output, and it is still demo data.
- **Recommended next step:** Rerun on real simulation


## Light series EX01-EX24

### EX01 light-speed wavefront timing

- **Status:** `real`
- **Where:** `ex01_wavefront_timing.py`, `light_experiments_framework.py`, `HYMetaLab/light/EX01_LIGHT_SPEED/20251020/seed_17/summary.json`
- **What we actually found:** EX01 steps a 1D wave simulation and records detector arrival times. seed_17 summary.json reports c_mean_ms about 2.987e8 against theoretical_c_ms 2.998e8, a 0.35% deviation.
- **Recommended next step:** Keep & build on

### EX02 Snell's law

- **Status:** `stand-in`
- **Where:** `light_experiments_ex02_ex12.py`, `HYMetaLab/light/EX02_SNELL/`
- **What we actually found:** The runner steps the wave grid, then writes the textbook refraction angle from (n1/n2)*sin(theta). The saved angle is the formula, not a measured bend from the field.
- **Recommended next step:** Rerun on real simulation

### EX03 dispersion

- **Status:** `broken`
- **Where:** `light_experiments_ex02_ex12.py`, `HYMetaLab/light/EX03_DISPERSION/20251020/seed_11/summary.json`
- **What we actually found:** The Cauchy formula uses wavelength in meters inside A/lambda^2, so saved n_center is about 16,000,000,001 instead of about 1.5. summary.json records pass_dispersion_check: false.
- **Recommended next step:** Fix wiring

### EX04 Michelson-Morley null test

- **Status:** `stand-in`
- **Where:** `light_experiments_ex02_ex12.py`, `HYMetaLab/light/EX04_MICHELSON/`
- **What we actually found:** The code sets phase_shift = 0.0 and adds tiny random noise. There is no interferometer simulation.
- **Recommended next step:** Rerun on real simulation

### EX05 Sagnac ring

- **Status:** `stand-in`
- **Where:** `light_experiments_ex02_ex12.py`, `HYMetaLab/light/EX05_SAGNAC/`
- **What we actually found:** The saved result is the closed-form Sagnac phase formula, not a measured ring simulation.
- **Recommended next step:** Rerun on real simulation

### EX06 Fizeau drag

- **Status:** `stand-in`
- **Where:** `light_experiments_ex02_ex12.py`, `HYMetaLab/light/EX06_FIZEAU/`
- **What we actually found:** phase_shift is computed from the textbook formula only.
- **Recommended next step:** Rerun on real simulation

### EX07 light clock

- **Status:** `stand-in`
- **Where:** `light_experiments_ex02_ex12.py`, `HYMetaLab/light/EX07_LIGHT_CLOCK/`
- **What we actually found:** The result is the special-relativity gamma formula, not a simulated clock.
- **Recommended next step:** Rerun on real simulation

### EX08 relativistic Doppler

- **Status:** `stand-in`
- **Where:** `light_experiments_ex02_ex12.py`, `HYMetaLab/light/EX08_DOPPLER/`
- **What we actually found:** The frequency shift is written from the Doppler formula, and analyze() sets pass_doppler_test to True.
- **Recommended next step:** Rerun on real simulation

### EX09 velocity addition

- **Status:** `stand-in`
- **Where:** `light_experiments_ex02_ex12.py`, `HYMetaLab/light/EX09_VEL_ADD/`
- **What we actually found:** measured_c is set equal to self.config.c for every platform speed, so the deviation is zero by construction.
- **Recommended next step:** Rerun on real simulation

### EX10 graded-index lensing

- **Status:** `stand-in`
- **Where:** `light_experiments_ex02_ex12.py`, `HYMetaLab/light/EX10_LENSING/`
- **What we actually found:** The saved deflection is a simplified stand-in, deflection_angle = alpha * 0.1, not a traced wave or ray grid.
- **Recommended next step:** Rerun on real simulation

### EX11 Shapiro delay

- **Status:** `stand-in`
- **Where:** `light_experiments_ex02_ex12.py`, `HYMetaLab/light/EX11_SHAPIRO/`
- **What we actually found:** The delay is formula-based. Saved outputs exist under HYMetaLab/light/EX11_SHAPIRO/.
- **Recommended next step:** Rerun on real simulation

### EX12 bandwidth versus timing

- **Status:** `stand-in`
- **Where:** `light_experiments_ex02_ex12.py`, `HYMetaLab/light/EX12_BANDWIDTH/`
- **What we actually found:** The timing-bandwidth relation is written from a formula. Saved outputs exist under HYMetaLab/light/EX12_BANDWIDTH/.
- **Recommended next step:** Rerun on real simulation

### EX13 photoelectric effect

- **Status:** `stand-in`
- **Where:** `light_experiments_phase2.py`, `HYMetaLab/light_phase2/EX13_PHOTOELECTRIC/`
- **What we actually found:** The run uses Einstein's equation and a straight-line fit. The recovered constant matches because the same equation generated the points.
- **Recommended next step:** Rerun on real simulation

### EX14 Compton scattering

- **Status:** `stand-in`
- **Where:** `light_experiments_phase2.py`, `HYMetaLab/light_phase2/EX14_COMPTON/`
- **What we actually found:** Wavelength shift is the Compton formula only, not a scattering simulation.
- **Recommended next step:** Rerun on real simulation

### EX15 2D gravitational lensing

- **Status:** `stand-in`
- **Where:** `light_experiments_phase2.py`, `HYMetaLab/light_phase2/EX15_LENSING2D/`
- **What we actually found:** The code uses a small-angle approximation, not a ray-traced grid.
- **Recommended next step:** Rerun on real simulation

### EX16 time delay in curved space

- **Status:** `stand-in`
- **Where:** `light_experiments_phase2.py`, `HYMetaLab/light_phase2/EX16_TIME_DELAY/`
- **What we actually found:** This follows the same analytic profile as EX15.
- **Recommended next step:** Rerun on real simulation

### EX17 double slit

- **Status:** `stand-in`
- **Where:** `light_experiments_phase2.py`, `HYMetaLab/light_phase2/EX17_DOUBLE_SLIT/`
- **What we actually found:** Visibility is set to 1 minus detector probability. There is no wave interference grid.
- **Recommended next step:** Rerun on real simulation

### EX18 metrology

- **Status:** `broken`
- **Where:** `light_experiments_phase2.py`, `HYMetaLab/light_phase2/EX18_METROLOGY/`
- **What we actually found:** A saved seed summary records calibration_success_rate 0.5 and pass_metrology_test false. The Planck-constant path can fall back to a simulation default instead of a measured EX13 result.
- **Recommended next step:** Fix wiring

### EX19 entanglement analog

- **Status:** `synthetic`
- **Where:** `light_experiments_phase3.py`, `HYMetaLab/light_phase3/EX19_ENTANGLEMENT/`
- **What we actually found:** Each trial draws a random phase and then sets correlation to -cos(2*delta) plus or minus 5% noise.
- **Recommended next step:** Retire/archive

### EX20 observer density

- **Status:** `synthetic`
- **Where:** `light_experiments_phase3.py`, `HYMetaLab/light_phase3/EX20_OBSERVER_DENSITY/`
- **What we actually found:** Visibility follows a made-up exponential decay plus noise.
- **Recommended next step:** Retire/archive

### EX21 meaning resonance

- **Status:** `synthetic`
- **Where:** `light_experiments_phase3.py`, `HYMetaLab/light_phase3/EX21_MEANING_RESONANCE/`
- **What we actually found:** The run adds phase noise to a fixed bit pattern and a hardcoded consciousness bonus. Fewer saved summaries are present than for the neighboring experiments.
- **Recommended next step:** Retire/archive

### EX22 energy and information

- **Status:** `synthetic`
- **Where:** `light_experiments_phase3.py`, `HYMetaLab/light_phase3/EX22_ENERGY_INFO/`
- **What we actually found:** The experiment builds random fields and then computes entropy from those generated numbers.
- **Recommended next step:** Retire/archive

### EX23 CCI telemetry calibration

- **Status:** `synthetic`
- **Where:** `light_experiments_phase3.py`, `HYMetaLab/light_phase3/EX23_CCI_CALIBRATION/`
- **What we actually found:** The code says it runs synthetic calibration runs, then draws wave_coherence, noise, and emergence from np.random.random and invents Guardian-like scores from that CCI.
- **Recommended next step:** Retire/archive

### EX24 agent feedback

- **Status:** `synthetic`
- **Where:** `light_experiments_phase3.py`, `HYMetaLab/light_phase3/EX24_AGENT_FEEDBACK/`
- **What we actually found:** The loop uses a sinusoid plus random noise. The consciousness index is derived from those toy scores, not from the core agent world.
- **Recommended next step:** Retire/archive

### Light-series validation stamps

- **Status:** `stand-in`
- **Where:** `validators/guardian.py`, `validators/truthlens.py`, `validators/meaningforge.py`, `light_coordinator.py`
- **What we actually found:** validators/guardian.py sets primary_score to 1.0 minus harm_score from a runner-written input file. The light coordinators write those input files, so a Guardian pass on EX01 is not a Guardian v4 review.
- **Recommended next step:** Fix wiring


## Trust and survival studies

### Trust and survival study grid

- **Status:** `stand-in`
- **Where:** `studies/trust_survival/study.yml`, `studies/trust_survival/adapter_trust.py`
- **What we actually found:** adapter_trust.py says _fallback_sim_run is a heuristic placeholder, and sweep_and_collect calls only that fallback. The metrics are a small random walk, not the core simulation.
- **Recommended next step:** Fix wiring

### Saved trust and survival outputs

- **Status:** `broken`
- **Where:** `studies/trust_survival/study.yml`, `results/archive/`
- **What we actually found:** study.yml points exports at discovery_results/trust_survival_v1/data, which is missing. Archive checksums for trust_survival zips are present, but the zip files are not.
- **Recommended next step:** Rerun on real simulation

### Trust wave-propagation study

- **Status:** `broken`
- **Where:** `studies/trust_survival/adapter_trust_wave_propagation.py`
- **What we actually found:** run_study raises ImportError when simcore.runner helpers are missing. There is no simcore/ package in this repo.
- **Recommended next step:** Fix wiring

### FIS trust and hope stabilizers

- **Status:** `synthetic`
- **Where:** `studies/fis_trust_hope_stabilizers.yml`, `adapters/fis_trust_hope_stabilizers.py`, `results/archive/publication_pack_20251015_065829/data/fis_trust_hope/`
- **What we actually found:** The adapter sets CCI, hazard, and survival from baseline numbers plus epsilon and np.random.normal. The saved publication table has only 9 data rows.
- **Recommended next step:** Rerun on real simulation

### FIS emotion CCI stabilizers

- **Status:** `synthetic`
- **Where:** `studies/fis_emotion_cci_stabilizers.yml`, `adapters/fis_emotion_cci_stabilizers.py`
- **What we actually found:** Same pattern as the trust-and-hope adapter: formula baselines plus small random noise, with no call into the core simulation.
- **Recommended next step:** Rerun on real simulation

### FIS AI safety toolkit study

- **Status:** `synthetic`
- **Where:** `studies/fis_ai_safety_toolkit.yml`, `adapters/fis_ai_safety_toolkit.py`
- **What we actually found:** The adapter writes CCI, hazard, and survival from baseline formulas and np.random.normal.
- **Recommended next step:** Rerun on real simulation


## Stability lab

### Stability and Alignment Lab

- **Status:** `real`
- **Where:** `reslab/`, `reslab/adapter.py`, `reslab/sim_wrapper.py`, `configs/adapter_mapping.yaml`, `results/verified_step3/`
- **What we actually found:** After Step 3, configs/adapter_mapping.yaml points at reslab.sim_wrapper.run_consciousness_sim, which runs sim.experiments.run_sim and returns measured survival and coherence. The verified sweep in results/verified_step3/ used seeds 11, 17, 23, 29, and 35. At shock 0.40, mean survival fell from 1.000 at coordination 0.0 to 0.058 at coordination 0.8. The same command reproduced the same numbers. Older files under reslab/results/ are still the pre-fix zero tables.
- **Recommended next step:** Keep & build on

### Baby-Universe Lab

- **Status:** `synthetic`
- **Where:** `baby_universe_lab.py`
- **What we actually found:** The script says travel mechanisms use synthetic physics-aware proxies. It writes discovery_results/baby_universe_<stamp>/, and that folder is not in the repo.
- **Recommended next step:** Retire/archive

### Phase 26F stability plateau

- **Status:** `broken`
- **Where:** `phase26f_stability_plateau_runner.py`, `results/archive/`
- **What we actually found:** No discovery_results/phase26f_stability output folder is in the repo. Only archive checksum sidecars remain. The related validation runner can fall back to random CCI if the simulation entry point fails.
- **Recommended next step:** Rerun on real simulation


## AutoLab

### AutoLab Lite

- **Status:** `real`
- **Where:** `auto_lab.py`, `lab_techs_runner.py`, `AUTOLAB_README.md`, `autolab/knowledge.json`
- **What we actually found:** After Step 3, lab_techs_runner.py runs a bounded real simulation and writes a Markdown report with measured survival, coherence, and CCI. Guardian checks use Guardian v4 when the local API is down. autolab/knowledge.json still stores the older 2,360 dummy-loop runs; those saved rows are not results from the real simulation.
- **Recommended next step:** Keep & build on

### AutoLab feedback from the Guardian field index

- **Status:** `broken`
- **Where:** `autolab/feedback_loop.py`
- **What we actually found:** The feedback loop reads HYMetaLab_CMVDataset_v1/summaries/field_index.csv. That dataset folder is not in the repo, so the loop can only warn and skip.
- **Recommended next step:** Fix wiring

### AutoLab Studio and desktop UI

- **Status:** `real`
- **Where:** `apps/autolab_studio.py`, `apps/autolab_ui_core.py`, `apps/autolab_desktop/`, `tests/test_autolab_ui_core.py`
- **What we actually found:** These are working interface files for AutoLab, with a UI test in tests/test_autolab_ui_core.py. They are a control panel, not a saved scientific result.
- **Recommended next step:** Keep & build on


## Guardian, TruthLens, MeaningForge, OriginChain, and Aletheia

### Guardian v4 document checker

- **Status:** `real`
- **Where:** `qc/guardian_v4/guardian_v4.py`, `qc/guardian_v4/guardian_summary_v4.md`, `qc/guardian_v4/guardian_report_v4.json`
- **What we actually found:** Guardian v4 reads document text and scores objectivity, sentiment, transparency, and risk. The saved summary reports 6 documents, mean score 82.2/100, and a range from 77.7 to 87.0. Scores change with the text. This is a writing checker, not a physics validator.
- **Recommended next step:** Keep & build on

### Guardian stub used by pipelines

- **Status:** `stand-in`
- **Where:** `tools/guardian_stub.py`, `tools/guardian_client.py`
- **What we actually found:** The stub still turns a SHA256 of the payload into a coherence score between 0.7 and 1.0, and it is now marked test-only. After Step 3, tools/guardian_client.py scores real text with qc/guardian_v4/guardian_v4.py when the local Guardian API does not answer.
- **Recommended next step:** Keep & build on

### Guardian version-number generator

- **Status:** `synthetic`
- **Where:** `engines/guardian/run_version.py`
- **What we actually found:** The script still draws a random value between 0.7 and 0.95 from a seed. It does not read a document or a simulation. Step 3 labeled it as a retired synthetic demo in the docstring, command-line output, and JSON metadata.
- **Recommended next step:** Retire/archive

### TruthLens core stub

- **Status:** `stand-in`
- **Where:** `truthlens_impl.py`
- **What we actually found:** The file is titled Minimal Stub. compute_truth_index starts at 0.5 and adds small bonuses for brackets, citation words, and length.
- **Recommended next step:** Fix wiring

### TruthLens command-line tool

- **Status:** `broken`
- **Where:** `tools/truthlens_cli.py`, `truthlens_impl.py`
- **What we actually found:** The CLI constructs TruthLensCore(config_path=...). The stub class only accepts no arguments, so that call cannot succeed as written.
- **Recommended next step:** Fix wiring

### TruthLens causal and evidence helpers

- **Status:** `real`
- **Where:** `causal_parser.py`, `truthgraph_builder.py`, `tests/test_truthlens_v2_causal.py`
- **What we actually found:** These modules scan document text for causal phrases and claim links. The tests exercise that text analysis. They are heuristic readers, and the main CLI is not currently wired to a matching core.
- **Recommended next step:** Keep & build on

### TruthLens Phase 3 checklist

- **Status:** `stand-in`
- **Where:** `truthlens_wrapper.py`, `open_data/validation/truthlens_report.json`
- **What we actually found:** The Phase 3 path scores a preregistration YAML checklist. The saved open-data report is 1.0 on open_data/preregister.yml, not on survey responses.
- **Recommended next step:** Fix wiring

### TruthLens site validator

- **Status:** `synthetic`
- **Where:** `truthlens_validate.py`
- **What we actually found:** The script sets truthlens_score = 0.968 as a fixed number and does not read site pages.
- **Recommended next step:** Retire/archive

### MeaningForge core

- **Status:** `real`
- **Where:** `meaning_core.py`, `tests/test_meaningforge_v1.py`
- **What we actually found:** MeaningCore reads text and scores relevance, resonance, and transformative wording. The MeaningForge tests check that behavior. This is a writing heuristic, not a simulation result.
- **Recommended next step:** Keep & build on

### MeaningForge Phase 3 wrapper

- **Status:** `stand-in`
- **Where:** `meaningforge_wrapper.py`, `open_data/validation/meaningforge_report.json`
- **What we actually found:** conceptual_consistency and meaning_coherence are hardcoded True. The saved open-data report is a YAML checklist score, not a MeaningCore reading of study text.
- **Recommended next step:** Fix wiring

### MeaningForge command-line link

- **Status:** `broken`
- **Where:** `tools/meaningforge_cli.py`
- **What we actually found:** tools/meaningforge_cli.py is a symbolic link to meaningforge_wrapper.py, and that target is not in tools/. The link is broken.
- **Recommended next step:** Fix wiring

### OriginChain core

- **Status:** `real`
- **Where:** `originchain_core.py`, `tools/origin_cli.py`, `tests/test_originchain_v1.py`
- **What we actually found:** OriginChainCore reads a file and scores complexity, novelty, and interconnectedness from the text. The OriginChain tests cover this path.
- **Recommended next step:** Keep & build on

### OriginChain merge script

- **Status:** `real`
- **Where:** `originchain.py`, `open_data/origin_output.json`
- **What we actually found:** originchain.py loads saved validation JSON files and merges them. It does not rescore the underlying studies. The merged file is only as trustworthy as the inputs it combines.
- **Recommended next step:** Keep & build on

### OriginChain record documents

- **Status:** `synthetic`
- **Where:** `OriginChain_Record_RealityLoop.md`, `OriginChain_Record_RealityLoop_QGtheta_iota.md`
- **What we actually found:** These notes record fixed pass numbers, including the hardcoded TruthLens site score, rather than a fresh tool run.
- **Recommended next step:** Retire/archive

### Aletheia coherence calculator

- **Status:** `synthetic`
- **Where:** `aletheia_core.py`, `coherence_equation.yml`
- **What we actually found:** The docstring says it computes Psi C from mock component scores. seeded_component_scores draws four random values. It does not read Guardian, TruthLens, MeaningForge, or OriginChain outputs.
- **Recommended next step:** Fix wiring

### Aletheia dashboard sync

- **Status:** `synthetic`
- **Where:** `aletheia_sync.py`
- **What we actually found:** The dashboard entry hardcodes guardian_score 87.2 and validation scores of 1.000 for TruthLens and MeaningForge.
- **Recommended next step:** Fix wiring

### Engine version generators for TruthLens, MeaningForge, OriginChain, and Aletheia

- **Status:** `synthetic`
- **Where:** `engines/truthlens/run_version.py`, `engines/meaningforge/run_version.py`, `engines/originchain/run_version.py`, `engines/aletheia/run_version.py`
- **What we actually found:** These scripts still write a seeded random value into outputs/. They do not run the named tools. Step 3 labeled them as retired synthetic demos in the docstring, command-line output, and JSON metadata.
- **Recommended next step:** Retire/archive

## What this audit did not do

This pass did not rerun the simulations, download the missing surveys, or repair the broken tools.
It records what is in the repo today, so the next round of work can start from the real pieces.
