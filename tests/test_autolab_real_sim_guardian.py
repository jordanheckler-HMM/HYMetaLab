import json
import subprocess
import sys

from lab_techs_runner import run_task
from tools.guardian_client import score_with_guardian_v4, validate
from tools.guardian_stub import TEST_ONLY


def test_guardian_stub_is_marked_test_only():
    assert TEST_ONLY is True


def test_guardian_client_uses_real_v4_and_text_changes_score():
    mild = validate(
        {
            "report": (
                "# Lab note\nstudy_id: demo\nclassification: UNDER_REVIEW\n"
                "seeds: [11]\npreregistration: planned.\n"
                "data_availability: results/verified_step3/\n"
                "This bounded note reports measured survival from the agent world."
            )
        }
    )
    harsh = validate(
        {
            "report": (
                "We proved this always works and must be accepted as a breakthrough. "
                "The result is certain and never fails."
            )
        }
    )
    assert mild["checker"] == "guardian_v4"
    assert harsh["checker"] == "guardian_v4"
    assert (
        mild["scores"]["guardian_alignment_score"]
        != harsh["scores"]["guardian_alignment_score"]
    )
    assert mild["run_hash"] != "sha256:local-stub"


def test_autolab_runner_uses_real_simulation_and_guardian_v4():
    hypothesis = "Higher coordination may change survival under shock in this bounded simulation."
    result = run_task(hypothesis)
    assert result["real_simulation"] is True
    assert result["engine"] == "sim.experiments.run_sim"
    assert result["metrics"]["survival_rate"] > 0.0
    assert result["metrics"]["coherence"] > 0.0
    score_a = score_with_guardian_v4(result["report"])["guardian_alignment_score"]
    score_b = score_with_guardian_v4(
        result["report"]
        + "\nWe proved this always works and must be accepted as a breakthrough."
    )["guardian_alignment_score"]
    assert score_a != score_b

    proc = subprocess.run(
        [sys.executable, "lab_techs_runner.py", "--hypothesis", hypothesis],
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = proc.stdout + proc.stderr
    assert "Guardian" in output
    assert "dummy_ok" not in output
    assert "real_simulation" in output or "Blocked by Guardian" in output
    if "Guardian PASS" in output:
        payload = output.split("Result:", 1)[1]
        data = json.loads(payload.strip().split("\n\n", 1)[0])
        assert data["real_simulation"] is True
        assert data["metrics"]["survival_rate"] > 0.0
