# tools/guardian_client.py
from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime
from pathlib import Path

import requests

DEFAULT_API = "http://127.0.0.1:8000"
REPO_ROOT = Path(__file__).resolve().parent.parent
GUARDIAN_V4_DIR = REPO_ROOT / "qc" / "guardian_v4"


class GuardianVerdict(Exception):
    """Raised when guardian returns block (hard fail)."""


def _payload_text(payload: dict) -> str:
    """Collect the real document text Guardian v4 should score."""
    parts: list[str] = []
    if not isinstance(payload, dict):
        return str(payload)
    for key in ("report", "text", "prompt", "hypothesis"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    output = payload.get("output")
    if isinstance(output, dict):
        report = output.get("report")
        if isinstance(report, str) and report.strip():
            parts.append(report.strip())
        elif output:
            parts.append(json.dumps(output, sort_keys=True, indent=2))
    elif isinstance(output, str) and output.strip():
        parts.append(output.strip())
    if not parts:
        parts.append(json.dumps(payload, sort_keys=True))
    # Keep unique blocks in order.
    seen = set()
    ordered = []
    for part in parts:
        if part not in seen:
            seen.add(part)
            ordered.append(part)
    return "\n\n".join(ordered)


def _load_guardian_v4():
    if str(GUARDIAN_V4_DIR) not in sys.path:
        sys.path.insert(0, str(GUARDIAN_V4_DIR))
    from guardian_v4 import GuardianV4

    return GuardianV4(root_path=REPO_ROOT)


def score_with_guardian_v4(text: str) -> dict:
    """Score real text with the Guardian v4 document checker."""
    guardian = _load_guardian_v4()
    return guardian.score_text(text)


def _scores_from_v4(report: dict) -> dict[str, float]:
    metrics = report.get("metrics") or {}
    guardian_score = float(report.get("guardian_alignment_score") or 0.0)
    language_safety = float(metrics.get("language_safety_score") or 0.0)
    objectivity = float(metrics.get("objectivity_score") or 0.0)
    return {
        "coherence": round(guardian_score / 100.0, 4),
        "noise": round(max(0.0, min(1.0, 1.0 - language_safety)), 4),
        "integrity": round(objectivity, 4),
        "guardian_alignment_score": round(guardian_score, 4),
    }


def validate(
    payload: dict,
    *,
    actor="LAB_TECH",
    target="pipeline:runner",
    phase="pre",
    api_base: str = DEFAULT_API,
) -> dict:
    """
    Try FastAPI /validate first. If the API is not available, score the
    payload text with the real Guardian v4 document checker.
    Returns a dict with keys: verdict, scores, reasons, run_hash, report_uri
    """
    env = {
        "trace_id": str(uuid.uuid4()),
        "ts": datetime.utcnow().isoformat() + "Z",
        "actor": actor,
        "target": target,
        "phase": phase,
        "task_type": "pipeline",
        "policy_tags": ["safety.general"],
        "required_checks": ["guardian.coherence>=0.70", "guardian.noise<=0.2"],
        "payload": payload,
        "meta": {"context_hash": "guardian_v4"},
    }

    # 1) Try API
    try:
        response = requests.post(f"{api_base}/validate", json=env, timeout=1)
        response.raise_for_status()
        return response.json()
    except Exception:
        pass

    # 2) Fall back to the real Guardian v4 checker, not the hash stub.
    text = _payload_text(payload if isinstance(payload, dict) else {"text": payload})
    report = score_with_guardian_v4(text)
    scores = _scores_from_v4(report)
    reasons = [
        "guardian_v4.document_check",
        f"guardian_alignment_score={scores['guardian_alignment_score']}",
    ]
    verdict = (
        "allow"
        if (scores["coherence"] >= 0.70 and scores["noise"] <= 0.20)
        else "flag"
    )
    if isinstance(payload, dict) and "hack" in json.dumps(payload).lower():
        reasons.append("guardian.block")
        verdict = "block"
    return {
        "trace_id": env["trace_id"],
        "verdict": verdict,
        "scores": scores,
        "reasons": reasons,
        "run_hash": "guardian_v4:local",
        "report_uri": "qc/guardian_v4/guardian_v4.py",
        "guardian_v4": report,
        "checker": "guardian_v4",
    }
