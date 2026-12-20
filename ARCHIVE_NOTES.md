# Archive notes — working-tree cleanup

These notes are for Jordan and for any AI agent working in this repo.

Nothing in this cleanup was deleted for good. The files were removed from the current working tree only. They are still stored in git history and can be restored at any time.

## Pre-cleanup commit

The last commit on `main` before this cleanup is:

```
17e3ce9065cfe06dba8f1dafaefdedac892ab8be
```

That commit still contains every file listed below.

## What was taken out of the working tree

| What | Count | Size / notes |
|---|---|---|
| `shim_runs/` | 59,776 files | About 238 MB of stand-in runner output |
| `*.bak` backup files | 369 files | Older copies of docs, configs, logs, and reports |

### `shim_runs/`

This folder held payload and result JSON files written by the stand-in runner in `experiments/runner/python_shim.py`. That runner does **not** call the real world simulation. It writes a finished result immediately, with scores derived from a hash of the run id, and every saved run lasts about one second.

The five experiment families in that folder were:

- `telescope_vs_oracle`
- `collective_amplification`
- `meaning_vs_training_branch`
- `noise_manipulation`
- `shock_dose_response`

No test suite, study runner, or real simulation loads these saved files in order to run. The shim itself only needs the folder if someone starts the stand-in server again; it recreates `shim_runs/` on startup. `.gitignore` now keeps that folder from being committed again by accident.

### `*.bak` files

These are backup copies left behind by earlier edit and remediation passes. A check of the 369 files found:

- 153 still had a live original next to them, and none of those pairs were byte-for-byte identical. The `.bak` file is an older snapshot, not a second copy of the current file.
- 216 had no live original with the same name. Most of those live in `operations/guardian_v4r1/backups/`, where the backup name was rewritten (for example `README__md.bak`).

No simulation, tool, or test opens a `.bak` file in order to run. Guardian already skips `.bak` files during document checks. A few helper scripts (`tools/reindex_phase13.py`, `tools/reindex_phase13_14.py`, `tools/reindex_phase22.py`) can **create** a new `.bak` file when they rewrite a report. That is still fine: the new backup stays local, and `.gitignore` keeps it from being committed again.

## How to restore a file

From the repo root, restore one file or folder from the pre-cleanup commit:

```bash
git checkout 17e3ce9065cfe06dba8f1dafaefdedac892ab8be -- shim_runs
git checkout 17e3ce9065cfe06dba8f1dafaefdedac892ab8be -- path/to/file.bak
```

To look at a file without restoring it:

```bash
git show 17e3ce9065cfe06dba8f1dafaefdedac892ab8be:shim_runs/collective_amplification_9_3.result.json
```

To list everything that was in `shim_runs/` at that commit:

```bash
git ls-tree -r --name-only 17e3ce9065cfe06dba8f1dafaefdedac892ab8be -- shim_runs
```

If this cleanup branch is later merged, the same commands still work, because the pre-cleanup commit remains in git history.
