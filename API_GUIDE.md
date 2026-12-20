# HYMetaLab practical guide

This guide shows how to run the pieces that actually exist. The older API guide described a `src/` package, YAML experiment folders, and `python -m src.simulation_runner`. Those paths are not in this repository.

For the honest inventory, use [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md). For the experiments list, use [EXPERIMENTS.md](EXPERIMENTS.md).

---

## Run the verified experiment

```bash
python scripts/run_verified_step3.py --seeds 11,17,23,29,35 --out results/verified_step3 --verify-repeat
```

This uses:

- `reslab.adapter.run_sim`
- `sim.experiments.run_sim`
- `core.cci_math.compute_cci_stabilized`
- Guardian v4 through `tools.guardian_client.score_with_guardian_v4`

Saved outputs stay in `results/verified_step3/`.

---

## Run the core agent world

```bash
python 01_CORE_SIMULATION/main.py --ticks 20 --agents 10 --seed 11 --no-analysis --log-dir /tmp/hymetalab_core_smoke
```

`01_CORE_SIMULATION/main.py` is the large Consciousness Proxy Simulation. It is real simulation code. A short run is enough to confirm it starts.

---

## Run the modular simulation from Python

Stability Lab and AutoLab call `sim.experiments.run_sim`. A study config can also be launched with:

```bash
python -m sim.run_experiments --config configs/coord_sweep.yaml --no-zip
```

`configs/coord_sweep.yaml` includes `configs/base.yaml`, which uses 400 agents, 300 ticks, and 64 replicates. That is a long run. For a short verified check, use the Step 3 script instead.

`sim/run_study.py` is a wrapper around the same runner:

```bash
python sim/run_study.py --study coord_sweep --config configs/coord_sweep.yaml --no-zip
```

---

## Score text

Guardian v4 checks a document:

```bash
python qc/guardian_v4/guardian_v4.py --validate --file README.md
```

MeaningForge and OriginChain check writing, not physics:

```bash
python meaning_core.py test
python tools/origin_cli.py test
python tools/origin_cli.py analyze README.md --output /tmp/originchain_readme.json
```

`tools/meaningforge_cli.py` is a broken symbolic link. Use `meaning_core.py` instead.

---

## Run AutoLab

```bash
python auto_lab.py 1
python lab_techs_runner.py --hypothesis "baseline: demo-run"
```

See [AUTOLAB_README.md](AUTOLAB_README.md).

---

## Safety notes

- Check the audit tag before trusting a saved number.
- Guardian v4 scores report text. It does not prove a simulation result.
- The five scripts in `engines/` are retired synthetic demos.
- Do not restore `shim_runs/` unless you are inspecting git history. See [ARCHIVE_NOTES.md](ARCHIVE_NOTES.md).

If your machine only has `python3`, use that name instead of `python`.
