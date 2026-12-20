# AutoLab Lite

AutoLab Lite is the local hypothesis loop in this repository.

It:

- picks a short text hypothesis
- asks Guardian to check the plan
- runs one bounded slice of the real modular simulation through `lab_techs_runner.py`
- scores the measured report with Guardian v4
- stores a tiny success/fail history in `autolab/knowledge.json`

No external service is required. You can stop a run with Ctrl+C.

The older AutoLab path that returned `dummy_ok` has been replaced. The test-only hash stub in `tools/guardian_stub.py` is no longer the AutoLab fallback. When the local Guardian API is down, `tools/guardian_client.py` scores the real report text with `qc/guardian_v4/guardian_v4.py`.

---

## Quick start

From the repository root:

```bash
python auto_lab.py
python auto_lab.py 5
python lab_techs_runner.py --hypothesis "baseline: demo-run"
```

If your machine only has `python3`, use that name instead of `python`.

---

## How a cycle works

1. AutoLab chooses a hypothesis with a simple UCB rule: keep using ideas that have been working, and still try less-tested ones.
2. Guardian v4 scores the plan text. The current pass line is 70/100, which matches Guardian v4's own threshold.
3. `lab_techs_runner.py` runs `sim.experiments.run_sim` with 24 agents and 40 ticks. The seed comes from the hypothesis text, so the same hypothesis repeats the same bounded run.
4. Guardian v4 scores the measured report.
5. AutoLab updates `autolab/knowledge.json`.

The feedback loop in `autolab/feedback_loop.py` still looks for `HYMetaLab_CMVDataset_v1/summaries/field_index.csv`. That dataset folder is not in this repo, so the loop can only warn and continue.

---

## What AutoLab is not

AutoLab is a runner. A successful cycle means the bounded simulation finished and Guardian v4 accepted the report text. It does not mean a research claim has been proven.

See [README.md](README.md), [RESEARCH_AUDIT.md](RESEARCH_AUDIT.md), and [results/verified_step3/REPORT.md](results/verified_step3/REPORT.md) for the first verified multi-seed experiment.
