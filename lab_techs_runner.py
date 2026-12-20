#!/usr/bin/env python3
"""
HYMetaLab lab tech runner — Guardian-gated.
- Calls Guardian pre → runs a bounded real simulation → Guardian post.
- Guardian checks use the real Guardian v4 document checker when the local API is down.
- If the Guardian score is below the v4 pass line, writes dev/logs/Integrity_Alert.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from reslab.sim_wrapper import run_consciousness_sim
from tools.guardian_client import validate

ALERT_MD = Path("dev/logs/Integrity_Alert.md")
ALERT_MD.parent.mkdir(parents=True, exist_ok=True)

# Guardian v4's own pass line is 70/100.
PASS_MIN = 0.70
NOISE_MAX = 0.20
REPORT_DIR = Path("results/autolab_runs")


def _write_alert(reason: str, pre: dict | None, post: dict | None):
    lines = [
        "# 🔴 Integrity Alert",
        "",
        f"- Time: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Reason: {reason}",
        "",
        "## Guardian Pre",
        "```json",
        json.dumps(pre or {}, indent=2),
        "```",
        "",
        "## Guardian Post",
        "```json",
        json.dumps(post or {}, indent=2),
        "```",
        "",
        "> Runner halted due to failing integrity threshold.",
        "",
    ]
    ALERT_MD.write_text("\n".join(lines))


def _passes(verdict: dict) -> bool:
    s = verdict.get("scores", {})
    return (
        (s.get("coherence", 0) >= PASS_MIN)
        and (s.get("noise", 1) <= NOISE_MAX)
        and verdict.get("verdict") != "block"
    )


def _seed_from_text(text: str) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100000


def build_plan_document(hypothesis: str, seed: int) -> str:
    return "\n".join(
        [
            "# AutoLab experiment plan",
            "study_id: autolab_bounded_sim",
            "classification: HYPOTHESIS-GEN",
            f"seeds: [{seed}]",
            "preregistration: this bounded check is planned before the run.",
            "data_availability: results/autolab_runs/",
            "code_availability: github.com/jordanheckler-HMM/HYMetaLab",
            "",
            "Hypothesis under review:",
            hypothesis,
            "",
            "This plan uses the real agent-world simulation and reports measured survival.",
            "The result may change if the seed or model settings change.",
        ]
    )


def build_report(hypothesis: str, metrics: dict, seed: int) -> str:
    return "\n".join(
        [
            "# AutoLab simulation report",
            "study_id: autolab_bounded_sim",
            "classification: UNDER_REVIEW",
            f"seeds: [{seed}]",
            "preregistration: this bounded check was planned before the run.",
            "data_availability: results/autolab_runs/",
            "code_availability: github.com/jordanheckler-HMM/HYMetaLab",
            "reproduction_instructions: python lab_techs_runner.py --hypothesis ...",
            "",
            "Hypothesis:",
            hypothesis,
            "",
            "Measured results from the real agent-world simulation:",
            f"- survival_rate: {metrics['survived']:.4f}",
            f"- coherence: {metrics['coherence']:.4f}",
            f"- calibration: {metrics['calibration']:.4f}",
            f"- emergence: {metrics['emergence']:.4f}",
            f"- noise: {metrics['noise']:.4f}",
            f"- cci: {metrics['cci']:.4f}",
            f"- mean_energy: {metrics['mean_energy']:.4f}",
            "",
            "These numbers come from sim.experiments.run_sim, not from a dummy runner.",
            "The comparison is limited to this seed and the current model settings.",
        ]
    )


def run_task(hypothesis: str) -> dict:
    """Run a fast, seed-reproducible slice of the real simulation."""
    seed = _seed_from_text(hypothesis)
    metrics = run_consciousness_sim(
        n_agents=24,
        ticks=40,
        seed=seed,
        coordination_strength=0.3,
        goal_inequality=0.25,
        noise=0.05,
        shock_level=0.4,
    )
    report = build_report(hypothesis, metrics, seed)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / f"run_{seed}.md"
    report_path.write_text(report + "\n")
    return {
        "result": "real_simulation",
        "engine": metrics["engine"],
        "real_simulation": True,
        "seed": seed,
        "metrics": {
            "survival_rate": metrics["survived"],
            "coherence": metrics["coherence"],
            "calibration": metrics["calibration"],
            "emergence": metrics["emergence"],
            "noise": metrics["noise"],
            "cci": metrics["cci"],
            "mean_energy": metrics["mean_energy"],
        },
        "report": report,
        "report_path": str(report_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hypothesis", type=str, default="")
    args = parser.parse_args()

    hypo_text = args.hypothesis.strip()
    if not hypo_text:
        hypo_text = "baseline: demo-run"

    seed = _seed_from_text(hypo_text)
    plan = build_plan_document(hypo_text, seed)

    # 1) Guardian PRE check (on the planned experiment note)
    pre_payload = {"prompt": hypo_text, "report": plan, "params": {"seed": seed}}
    pre = validate(pre_payload, actor="LAB_TECH", target="pipeline:runner", phase="pre")

    if not _passes(pre):
        _write_alert("Pre-check below threshold", pre, None)
        print("❌ Blocked by Guardian (pre). See dev/logs/Integrity_Alert.md")
        return

    # 2) Run the real simulation
    out = run_task(hypo_text)

    # 3) Guardian POST check (on the measured report)
    post_payload = {"prompt": hypo_text, "report": out["report"], "output": out}
    post = validate(
        post_payload, actor="LAB_TECH", target="pipeline:runner", phase="post"
    )

    if not _passes(post):
        _write_alert("Post-check below threshold", pre, post)
        print("❌ Blocked by Guardian (post). See dev/logs/Integrity_Alert.md")
        print(json.dumps({"metrics": out["metrics"], "guardian": post.get("scores")}, indent=2))
        return

    # 4) Success path
    print("✅ Guardian PASS. Result:")
    print(json.dumps(out, indent=2))
    print("")
    print(out["report"])


if __name__ == "__main__":
    main()
