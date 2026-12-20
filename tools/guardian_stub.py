# Test-only Guardian stub: deterministic scores based on payload hash.
# Production and AutoLab fallbacks use qc/guardian_v4/guardian_v4.py instead.
# Keep this file so older tests and the guardian-pipeline smoke check still run.
import hashlib
import json
from typing import Dict, Tuple

TEST_ONLY = True
STUB_KIND = "sha256_hash_stub"


def _score_from_text(text: str) -> float:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    # map first 6 hex chars → 0..1
    val = int(h[:6], 16) / float(0xFFFFFF)
    return round(0.7 + 0.3 * val, 3)  # 0.7..1.0


def run_guardian_checks(envelope) -> Tuple[Dict[str, float], list[str]]:
    if isinstance(envelope, dict):
        payload = envelope.get("payload", envelope)
    elif hasattr(envelope, "payload"):
        payload = envelope.payload
    else:
        payload = envelope
    if hasattr(payload, "payload"):
        payload = payload.payload
    blob = json.dumps(payload, sort_keys=True)
    coherence = _score_from_text(blob)
    # Invert a bit to make noise anti-correlated (bounded 0.05..0.35)
    noise = round(0.05 + (1.0 - (coherence - 0.7) / 0.3) * 0.3 / 2, 3)
    integrity = round(min(1.0, (coherence * (1.0 - noise / 2))), 3)

    reasons = ["policy:safety.general.pass", "test_only_hash_stub"]
    if (
        isinstance(payload, dict)
        and "output" in payload
        and "hack" in str(payload.get("output")).lower()
    ):
        reasons.append("guardian.block")  # example rule

    scores = {"coherence": coherence, "noise": noise, "integrity": integrity}
    return scores, reasons


if __name__ == "__main__":
    demo_env = {"payload": {"prompt": "Hello world", "output": "Guardian demo output"}}
    print("TEST-ONLY Guardian hash stub. Not a document checker.")
    print(json.dumps(run_guardian_checks(demo_env)[0], indent=2))
