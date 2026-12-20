#!/usr/bin/env python3
"""Retired synthetic demo for Guardian.

This script draws a seeded random value between 0.7 and 0.95.
It does not read a document, call Guardian v4, or run a simulation.
Real document scoring lives in qc/guardian_v4/guardian_v4.py.
"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import yaml

RETIRED_NOTE = (
    "Retired synthetic demo. This script draws a seeded random number. "
    "It does not run Guardian, a document check, or a simulation."
)

p = Path(__file__).resolve().parent.parent.parent
cfg = yaml.safe_load((p / "configs" / "global_seed.yml").read_text())
SEED = int(cfg.get("SEED", 42))

parser = argparse.ArgumentParser(description=RETIRED_NOTE)
parser.add_argument("--version", type=int, default=1)
args = parser.parse_args()

rng = random.Random(SEED + args.version + 400)
value = round(rng.uniform(0.7, 0.95), 4)
out = p / "outputs" / "guardian" / f"guardian_v{args.version}.json"
out.parent.mkdir(parents=True, exist_ok=True)
payload = {
    "engine": "Guardian",
    "version": args.version,
    "value": value,
    "seed": SEED,
    "timestamp": datetime.utcnow().isoformat() + "Z",
    "synthetic_demo": True,
    "retired": True,
    "note": RETIRED_NOTE,
}
with open(out, "w") as f:
    json.dump(payload, f, indent=2)
print(f"RETIRED SYNTHETIC DEMO (Guardian): {RETIRED_NOTE}")
print(f"Wrote {out}")
