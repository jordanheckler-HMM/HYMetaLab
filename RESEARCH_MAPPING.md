# HYMetaLab research map

This map connects the lab's research themes to files that actually exist in the repository. Each item uses the same tags as [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md): **real**, **stand-in**, **synthetic**, or **broken**.

The older version of this file mapped published CCI, meaning, and time papers onto line numbers in a root `main.py` and onto YAML experiments that are not in this repo. Those papers, line maps, and YAML files were template text. This rewrite replaces them.

HYMetaLab explores coherence, meaning, trust, observation, openness, religion, light, and AI systems. The useful next step is to build on the real pieces and to rerun or retire the rest.

Companion pages:

- [README.md](README.md) — what works today
- [EXPERIMENTS.md](EXPERIMENTS.md) — experiments list
- [research_audit.json](research_audit.json) — machine-readable audit

---

## Coherence and CCI

| Item | Tag | Where |
|---|---|---|
| CCI math library | real | [core/cci_math.py](core/cci_math.py), [tests/test_cci_math.py](tests/test_cci_math.py) |
| CCI helper that fills missing scores with defaults | stand-in | [core/cci_math.py](core/cci_math.py) |
| Coherence sensors | synthetic | [coherence_sensors.py](coherence_sensors.py) |
| First verified coordination/shock sweep | real | [results/verified_step3/](results/verified_step3/), [scripts/run_verified_step3.py](scripts/run_verified_step3.py) |
| Stability Lab | real | [reslab/](reslab/), [reslab/sim_wrapper.py](reslab/sim_wrapper.py) |

`compute_cci_stabilized` is scoring math. It is not, by itself, a saved study result. In the verified Step 3 run, CCI stayed near zero because the measured inputs were small. That is a recorded result, not a claim that the agents had high CCI.

---

## Meaning

| Item | Tag | Where |
|---|---|---|
| MeaningForge core | real | [meaning_core.py](meaning_core.py), [tests/test_meaningforge_v1.py](tests/test_meaningforge_v1.py) |
| MeaningForge Phase 3 wrapper | stand-in | [meaningforge_wrapper.py](meaningforge_wrapper.py), [open_data/validation/meaningforge_report.json](open_data/validation/meaningforge_report.json) |
| MeaningForge command-line link | broken | `tools/meaningforge_cli.py` is a broken symbolic link |
| Phase 33 cooperative meaning study | synthetic | [studies/phase33_coop_meaning.yml](studies/phase33_coop_meaning.yml), [adapters/phase33_coop_meaning.py](adapters/phase33_coop_meaning.py) |
| EX21 meaning resonance | synthetic | [light_experiments_phase3.py](light_experiments_phase3.py), [HYMetaLab/light_phase3/EX21_MEANING_RESONANCE/](HYMetaLab/light_phase3/EX21_MEANING_RESONANCE/) |

MeaningForge reads text. It does not run the agent world.

---

## Trust and survival

| Item | Tag | Where |
|---|---|---|
| Trust and survival study grid | stand-in | [studies/trust_survival/study.yml](studies/trust_survival/study.yml), [studies/trust_survival/adapter_trust.py](studies/trust_survival/adapter_trust.py) |
| Saved trust and survival outputs | broken | [results/archive/](results/archive/) |
| Trust wave-propagation study | broken | [studies/trust_survival/adapter_trust_wave_propagation.py](studies/trust_survival/adapter_trust_wave_propagation.py) |
| FIS trust and hope stabilizers | synthetic | [studies/fis_trust_hope_stabilizers.yml](studies/fis_trust_hope_stabilizers.yml), [adapters/fis_trust_hope_stabilizers.py](adapters/fis_trust_hope_stabilizers.py) |
| FIS emotion CCI stabilizers | synthetic | [studies/fis_emotion_cci_stabilizers.yml](studies/fis_emotion_cci_stabilizers.yml), [adapters/fis_emotion_cci_stabilizers.py](adapters/fis_emotion_cci_stabilizers.py) |

The verified Step 3 sweep is the current real survival result: at shock 0.40, higher coordination went with lower survival in that bounded setting. See [results/verified_step3/REPORT.md](results/verified_step3/REPORT.md).

---

## Observation and light

| Item | Tag | Where |
|---|---|---|
| EX01 light-speed wavefront timing | real | [ex01_wavefront_timing.py](ex01_wavefront_timing.py), [HYMetaLab/light/EX01_LIGHT_SPEED/20251020/seed_17/summary.json](HYMetaLab/light/EX01_LIGHT_SPEED/20251020/seed_17/summary.json) |
| EX02–EX12 formula or stand-in light studies | stand-in, except EX03 which is broken | [light_experiments_ex02_ex12.py](light_experiments_ex02_ex12.py), [HYMetaLab/light/](HYMetaLab/light/) |
| EX13–EX17 phase-2 light studies | stand-in | [light_experiments_phase2.py](light_experiments_phase2.py), [HYMetaLab/light_phase2/](HYMetaLab/light_phase2/) |
| EX18 metrology | broken | [HYMetaLab/light_phase2/EX18_METROLOGY/](HYMetaLab/light_phase2/EX18_METROLOGY/) |
| EX19–EX24 phase-3 light studies | synthetic | [light_experiments_phase3.py](light_experiments_phase3.py), [HYMetaLab/light_phase3/](HYMetaLab/light_phase3/) |
| EX20 observer density | synthetic | [HYMetaLab/light_phase3/EX20_OBSERVER_DENSITY/](HYMetaLab/light_phase3/EX20_OBSERVER_DENSITY/) |
| Light-series validation stamps | stand-in | [validators/guardian.py](validators/guardian.py), [light_coordinator.py](light_coordinator.py) |
| Observations pack | synthetic | [observations/](observations/), [observations/meta_info.json](observations/meta_info.json) |

EX01 is the light result worth building on. The later light folders are kept so the audit trail stays intact.

---

## Openness and open data

| Item | Tag | Where |
|---|---|---|
| OpenLaws CCI tracking study | stand-in | [openlaws_studies/cci_tracking_v1_0/study.yml](openlaws_studies/cci_tracking_v1_0/study.yml) |
| Open Family mini-labs | stand-in | [open_family/](open_family/) |
| Open-data integration reports | synthetic | [open_data/PHASE5_COMPLETION_REPORT.md](open_data/PHASE5_COMPLETION_REPORT.md), [open_data/synthesis_narrative.md](open_data/synthesis_narrative.md) |
| Generated WVS, ESS, GSS, and OECD tables | synthetic | [open_data/standardized/](open_data/standardized/) |
| Open-data standardization script | synthetic | [etl_open.py](etl_open.py) |
| Raw survey downloads | broken | [open_data/](open_data/), [data_sources/](data_sources/) |
| Real-world validation module | real | [real_world_validation/](real_world_validation/) |
| Cached COVID and market files | real | `.cache/real_world/raw/owid/covid_data.csv`, `.cache/real_world/raw/stooq/market_^spx_d.csv` |
| Cached World Bank files | broken | `.cache/real_world/raw/worldbank/` |

The generated survey tables are not downloaded respondent data. The COVID and market caches are real downloads.

---

## Religion

| Item | Tag | Where |
|---|---|---|
| Religion as a Collective Hope Mechanism | broken | [meaning_experiment.py](meaning_experiment.py), [experiments/meaning_experiment.py](experiments/meaning_experiment.py) |
| Core agent world, which includes religion-related simulation features | real | [01_CORE_SIMULATION/main.py](01_CORE_SIMULATION/main.py) |

The named religion study script exists, but its saved output folder is missing. The script is a self-contained random agent model. It does not call `01_CORE_SIMULATION/main.py`.

---

## AI systems and self-rating

| Item | Tag | Where |
|---|---|---|
| AI self-rating study path | broken | [ai_consciousness_deep_test.py](ai_consciousness_deep_test.py), [simulation_core.py](simulation_core.py) |
| Consciousness fingerprint outputs | synthetic | [consciousness_fingerprint.py](consciousness_fingerprint.py), [outputs_fingerprint/](outputs_fingerprint/) |
| Agent confidence calibration runs | synthetic | [experiments/calibration_experiment.py](experiments/calibration_experiment.py), [outputs/calibration/](outputs/calibration/) |
| FIS AI safety toolkit study | synthetic | [studies/fis_ai_safety_toolkit.yml](studies/fis_ai_safety_toolkit.yml), [adapters/fis_ai_safety_toolkit.py](adapters/fis_ai_safety_toolkit.py) |
| AutoLab Lite | real | [auto_lab.py](auto_lab.py), [lab_techs_runner.py](lab_techs_runner.py) |
| AutoLab Studio and desktop UI | real | [apps/autolab_studio.py](apps/autolab_studio.py), [apps/autolab_desktop/](apps/autolab_desktop/) |
| AutoLab feedback from the Guardian field index | broken | [autolab/feedback_loop.py](autolab/feedback_loop.py) |

AutoLab is a real runner around the modular simulation. It is not a saved scientific discovery by itself.

---

## Core simulation and lab tools

| Item | Tag | Where |
|---|---|---|
| Core agent world simulation | real | [01_CORE_SIMULATION/main.py](01_CORE_SIMULATION/main.py) |
| Modular simulation package | real | [sim/experiments.py](sim/experiments.py), [sim/world.py](sim/world.py), [sim/run_study.py](sim/run_study.py) |
| Extended simulation package | real | [sim_ext/extended_sweep.py](sim_ext/extended_sweep.py), [sim_ext/self_modeling.py](sim_ext/self_modeling.py) |
| Bridge that can launch the real simulation | real | [adapters/real_sim_shim.py](adapters/real_sim_shim.py) |
| Fake simulation used for adapter tests | stand-in | [adapters/fake_sim_main.py](adapters/fake_sim_main.py) |
| Guardian v4 document checker | real | [qc/guardian_v4/guardian_v4.py](qc/guardian_v4/guardian_v4.py) |
| Guardian stub used by pipelines | stand-in, test-only | [tools/guardian_stub.py](tools/guardian_stub.py) |
| OriginChain core | real | [originchain_core.py](originchain_core.py), [tools/origin_cli.py](tools/origin_cli.py) |
| OriginChain merge script | real | [originchain.py](originchain.py) |
| TruthLens causal and evidence helpers | real | [causal_parser.py](causal_parser.py), [truthgraph_builder.py](truthgraph_builder.py) |
| TruthLens core stub | stand-in | [truthlens_impl.py](truthlens_impl.py) |
| TruthLens command-line tool | broken | [tools/truthlens_cli.py](tools/truthlens_cli.py) |
| Aletheia coherence calculator | synthetic | [aletheia_core.py](aletheia_core.py) |
| Retired engine version generators | synthetic | [engines/](engines/) |

Guardian v4, MeaningForge, and OriginChain are writing tools. They help check reports. They do not replace a simulation run.

---

## How to use this map

1. Pick a theme above.
2. Prefer items tagged **real**.
3. If an item is **stand-in**, **synthetic**, or **broken**, read the matching section in [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md) before using its numbers.
4. To reproduce the first verified experiment, run:

```bash
python scripts/run_verified_step3.py --seeds 11,17,23,29,35 --out results/verified_step3 --verify-repeat
```

The stand-in gateway outputs that used to live in `shim_runs/` are still in git history. See [ARCHIVE_NOTES.md](ARCHIVE_NOTES.md).
