# HYMetaLab

study_id: hymetalab_readme
classification: UNDER_REVIEW
seeds: [11, 17, 23, 29, 35]
data_availability: results/verified_step3/
code_availability: github.com/jordanheckler-HMM/HYMetaLab
reproduction_instructions: python scripts/run_verified_step3.py --seeds 11,17,23,29,35 --out results/verified_step3 --verify-repeat

HYMetaLab is an open research lab. It explores coherence, meaning, trust, observation, openness, religion, light, and AI systems, then feeds verified lessons back into local models and tools.

This README describes what appears to be in the repository today. Older pages that listed 96 YAML experiments, a `src/` package, and published CCI papers did not match the files on disk. Those leftover template pages have been rewritten. The notes below may change if the code or saved results change.

If you want the full inventory, including stand-ins and broken items, start with [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md). The machine-readable copy is [research_audit.json](research_audit.json).

---

## What is working and verified right now

These pieces were checked against the code and, where noted, against a saved run. The tags indicate what the audit found; they do not prove a scientific claim.

| Piece | Where it lives | What it actually does |
|---|---|---|
| Core world simulation | [01_CORE_SIMULATION/main.py](01_CORE_SIMULATION/main.py) | A real tick-based agent world with agents, food, and CSV logs. |
| Modular simulation package | [sim/](sim/) | Builds World and Agent objects and runs ticks from study settings. Stability Lab and AutoLab use this package. |
| CCI math | [core/cci_math.py](core/cci_math.py) | Combines calibration, coherence, emergence, and noise into a CCI score, with guards against divide-by-zero. |
| EX01 light-speed wave simulation | [ex01_wavefront_timing.py](ex01_wavefront_timing.py) | Steps a 1D wave simulation and records detector arrival times. Saved seed 17 result: [HYMetaLab/light/EX01_LIGHT_SPEED/20251020/seed_17/summary.json](HYMetaLab/light/EX01_LIGHT_SPEED/20251020/seed_17/summary.json). |
| Stability Lab | [reslab/](reslab/) | Runs coordination, inequality, shock, and stability sweeps through the real modular simulation. |
| AutoLab + Guardian v4 | [auto_lab.py](auto_lab.py), [lab_techs_runner.py](lab_techs_runner.py), [qc/guardian_v4/guardian_v4.py](qc/guardian_v4/guardian_v4.py) | AutoLab runs a bounded real simulation. Guardian v4 scores the report text. |
| MeaningForge | [meaning_core.py](meaning_core.py) | Reads text and scores relevance, resonance, and transformative wording. This is a writing checker, not a physics result. |
| OriginChain | [originchain_core.py](originchain_core.py), [tools/origin_cli.py](tools/origin_cli.py) | Reads a file and scores complexity, novelty, and interconnectedness from the text. |
| First verified repeatable experiment | [results/verified_step3/](results/verified_step3/) | Five-seed coordination and shock sweep on the real simulation, scored with CCI math and Guardian v4. |

Guardian v4 is a document checker. It scores objectivity, sentiment, transparency, and risk in writing. A Guardian pass is not a physics proof.

The five scripts in [engines/](engines/) are retired synthetic demos. They still draw a seeded random number. They do not run Guardian, TruthLens, MeaningForge, OriginChain, or Aletheia.

---

## First verified repeatable experiment

The saved run is in [results/verified_step3/](results/verified_step3/). Read the plain-English note in [results/verified_step3/REPORT.md](results/verified_step3/REPORT.md).

- Seeds: 11, 17, 23, 29, 35
- Each run: 24 agents and 40 ticks
- At shock 0.40, mean survival was 1.000 at coordination 0.0, 0.792 at 0.3, 0.358 at 0.5, and 0.058 at 0.8
- Guardian v4 scored the report 78.44/100
- Running the same command again reproduced the same numbers
- These numbers may change if the seeds or model settings change

## EX02 Self-Modeling Shock

- **Where:** [scripts/run_exp02_self_modeling_shock.py](scripts/run_exp02_self_modeling_shock.py), [results/exp02_self_modeling_shock/](results/exp02_self_modeling_shock/)
- **What it is:** A multi-seed, multi-severity external-shock experiment comparing a reactive baseline, a self-modeling confidence parameter derived from held-out pre-shock forecast errors, and an intentional confidence=1.0 overconfidence manipulation. Calibrated and overconfident conditions share one action equation; only confidence varies. Internal model calibration is not external empirical validation. The runner uses normalized state dimensions and an explicit metabolic energy debit. Scored with Guardian v4 as document-quality review only.
- **Seeds**: 11, 17, 23, 29, 35, 41, 47, 53, 59, 67
- **Severities**: 0.0, 0.3, 0.6, 0.85
- **Conditions**: reactive, calibrated (holdout-derived confidence), overconfident (confidence=1.0)
- **Calibration / paired effects**: per-condition metrics in `summary.json`; paired seed-level effects with descriptive 95% t intervals in `paired_effects.json` (10 seeds, no significance claims)
- **Rows**: 120 unique rows (10 seeds × 4 severities × 3 conditions)
- **Shock**: external, timing t=500
- **Primary endpoints**: mean healthspan (0–1) and mean remaining energy (kJ); survival rate and mean CCI are secondary
- **Metabolic energy debit**: explicit kJ cost scaling with model_confidence (0.05 × conf kJ/timestep, not work_cost=0)
- **Rerun**: `python scripts/run_exp02_self_modeling_shock.py --seeds 11,17,23,29,35,41,47,53,59,67 --severities 0.0,0.3,0.6,0.85 --out results/exp02_self_modeling_shock --verify-repeat`
- **Guardian v4**: Report quality check only; scores the REPORT.md for ethical alignment

## EX03 Noisy Lethal Shocks

- **Where:** [scripts/run_exp03_noisy_lethal_shocks.py](scripts/run_exp03_noisy_lethal_shocks.py), [results/exp03_noisy_lethal_shocks/](results/exp03_noisy_lethal_shocks/). Read [REPORT.md](results/exp03_noisy_lethal_shocks/REPORT.md) for the plain-English results.
- **What it is:** The follow-up to EX02. Shocks are random, repeat and can kill. Each agent gets a noisy warning signal and decides how much to shelter, and sheltering costs energy. It compares reactive, calibrated and overconfident agents, which share one action equation and differ only in how much they trust their own forecast. Calibration is internal to this simulation and not externally validated.
- **Rows**: 240 (10 seeds × 4 stress regimes × 2 noise levels × 3 conditions)
- **Primary endpoint**: survival rate. Deaths are split into shock and starvation, and every run checks that the energy ledger closes.
- **Robustness**: results are rerun at three self-model energy costs, because the survival result depends on that cost
- **Rerun**: `python scripts/run_exp03_noisy_lethal_shocks.py --out results/exp03_noisy_lethal_shocks --verify-repeat`

## EX04 Adaptive Shelter Policy

- **Where:** [scripts/run_exp04_adaptive_shelter_policy.py](scripts/run_exp04_adaptive_shelter_policy.py), [results/exp04_adaptive_shelter_policy/](results/exp04_adaptive_shelter_policy/). Read [REPORT.md](results/exp04_adaptive_shelter_policy/REPORT.md) for the plain-English results.
- **What it is:** The follow-up to EX03, on the same world. Instead of one fixed shelter rule, each kind of agent tunes its shelter and energy rule on practice worlds, and is then tested on the EX03 worlds it never saw. It asks whether self-modeling turns into a real survival edge once every agent gets to tune its rule.
- **Rows**: 480 (10 test seeds × 4 stress regimes × 2 noise levels × 3 conditions × fixed or tuned rule)
- **Fairness check**: the fixed-rule arm reproduces EX03 exactly, and tuning only ever saw separate training seeds
- **Rerun**: `python scripts/run_exp04_adaptive_shelter_policy.py --out results/exp04_adaptive_shelter_policy --verify-repeat`

Exact one-line rerun command:

```bash
python scripts/run_verified_step3.py --seeds 11,17,23,29,35 --out results/verified_step3 --verify-repeat
```

If your machine only has `python3`, use that name instead of `python`.

---

## How to read the rest of the repo

[RESEARCH_AUDIT.md](RESEARCH_AUDIT.md) tags every inventoried item as:

- **real** — ran on the real core simulation, a real wave simulation, or real downloaded data. A real tool can still be a simple writing checker.
- **stand-in** — used a shim, a heuristic placeholder, or a dummy runner.
- **synthetic** — used made-up, formula-generated, or random demo data.
- **broken** — a wiring problem, a missing download, or zeroed output.

[ARCHIVE_NOTES.md](ARCHIVE_NOTES.md) explains how `shim_runs/` and `*.bak` files were removed from the working tree and kept in git history. Nothing in that cleanup was deleted for good.

Two companion maps:

- [EXPERIMENTS.md](EXPERIMENTS.md) — the experiments and studies that actually exist, with the same real / stand-in / synthetic / broken tags
- [RESEARCH_MAPPING.md](RESEARCH_MAPPING.md) — a research map from lab themes to real files

---

## Quick start

You need Python 3.10 or newer. From the repository root:

```bash
python -m pip install -r requirements.txt
```

### Run the tests

```bash
python -m pytest -q
```

### Check the CCI math

```bash
python -c "from core.cci_math import compute_cci_stabilized; print(compute_cci_stabilized(0.82, 0.74, 0.61, 0.08)[0])"
```

### Run a short core-world simulation

```bash
python 01_CORE_SIMULATION/main.py --ticks 20 --agents 10 --seed 11 --no-analysis --log-dir /tmp/hymetalab_core_smoke
```

### Score a document with Guardian v4

```bash
python qc/guardian_v4/guardian_v4.py --validate --file README.md
```

Guardian v4 writes its latest report under `qc/guardian_v4/` when you ask for `--report`. A score of 70/100 or higher is a pass. This README is written to include study metadata so the checker can see seeds, data availability, and reproduction instructions.

### Run MeaningForge and OriginChain on their built-in checks

```bash
python meaning_core.py test
python tools/origin_cli.py test
```

To score one file with OriginChain:

```bash
python tools/origin_cli.py analyze README.md --output /tmp/originchain_readme.json
```

### Run AutoLab for one cycle

```bash
python auto_lab.py 1
```

That cycle uses [lab_techs_runner.py](lab_techs_runner.py), which runs the real modular simulation and scores the report with Guardian v4. You can also run the lab tech runner by itself:

```bash
python lab_techs_runner.py --hypothesis "baseline: demo-run"
```

### Rerun the verified five-seed experiment

```bash
python scripts/run_verified_step3.py --seeds 11,17,23,29,35 --out results/verified_step3 --verify-repeat
```

### Run the EX01 wave simulation

```bash
python ex01_wavefront_timing.py
```

That command runs the saved EX01 parameter sweep and writes a combined summary under `HYMetaLab/light/EX01_LIGHT_SPEED/`.

More AutoLab notes are in [AUTOLAB_README.md](AUTOLAB_README.md). Stability Lab notes are in [reslab/README.md](reslab/README.md). A short command list is in [QUICKSTART.md](QUICKSTART.md). A practical authoring guide is in [API_GUIDE.md](API_GUIDE.md).

---

## What this lab is not claiming

Many named studies in this repository did not run on the core simulation. Phase 33, the trust studies, the FIS studies, and most of the light series after EX01 used formulas, placeholders, or generated demo rows. Several later studies are missing input data or saved outputs.

Do not treat a folder name, a status report, or a high checklist score as proof that a study ran. Check the tag in [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md) first.

The cached COVID and market files under `.cache/real_world/` are real downloads. The WVS, ESS, GSS, and OECD tables in `open_data/standardized/` are generated demo rows, not downloaded survey files.

---

## Project layout that matters

```
HYMetaLab/
├── 01_CORE_SIMULATION/main.py   # Core agent world
├── sim/                         # Modular simulation used by Stability Lab and AutoLab
├── core/cci_math.py             # CCI scoring math
├── ex01_wavefront_timing.py     # Real EX01 wave simulation
├── reslab/                      # Stability Lab
├── auto_lab.py                  # AutoLab Lite
├── lab_techs_runner.py          # One bounded real simulation + Guardian v4
├── qc/guardian_v4/              # Guardian v4 document checker
├── meaning_core.py              # MeaningForge text checker
├── originchain_core.py          # OriginChain text checker
├── scripts/run_verified_step3.py
├── results/verified_step3/      # First verified repeatable experiment
├── RESEARCH_AUDIT.md
├── ARCHIVE_NOTES.md
├── EXPERIMENTS.md
└── RESEARCH_MAPPING.md
```

The repository also contains a large amount of older study code, reports, and generated outputs. Those files are kept for auditability. Their status is in the research audit.

---

## License

MIT License. See [LICENSE](LICENSE).

## Contact

GitHub: [https://github.com/jordanheckler-HMM/HYMetaLab](https://github.com/jordanheckler-HMM/HYMetaLab)
