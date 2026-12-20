# HYMetaLab quick start

This page lists commands that match the current repository. For the full picture, read [README.md](README.md).

You need Python 3.10 or newer. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

If your machine only has `python3`, use that name instead of `python`.

## Useful first commands

```bash
python scripts/run_verified_step3.py --seeds 11,17,23,29,35 --out results/verified_step3 --verify-repeat
python qc/guardian_v4/guardian_v4.py --validate --file README.md
python auto_lab.py 1
python lab_techs_runner.py --hypothesis "baseline: demo-run"
python 01_CORE_SIMULATION/main.py --ticks 20 --agents 10 --seed 11 --no-analysis --log-dir /tmp/hymetalab_core_smoke
python meaning_core.py test
python tools/origin_cli.py test
```

## Where to read next

- [README.md](README.md) — what is working now
- [EXPERIMENTS.md](EXPERIMENTS.md) — experiments list with audit tags
- [RESEARCH_MAPPING.md](RESEARCH_MAPPING.md) — research map
- [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md) — real / stand-in / synthetic / broken inventory
- [AUTOLAB_README.md](AUTOLAB_README.md) — AutoLab notes
- [reslab/README.md](reslab/README.md) — Stability Lab notes
- [ARCHIVE_NOTES.md](ARCHIVE_NOTES.md) — how `shim_runs/` and `*.bak` were archived

The older quick-start notes about a Sentinel desktop launcher, a Guardian stub fallback, and `pytest` showing 4 passed tests did not match the current lab. AutoLab and the lab tech runner now use the real simulation and Guardian v4.
