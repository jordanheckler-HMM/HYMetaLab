#!/usr/bin/env python3
"""Retired synthetic demo for OriginChain.

This script draws a seeded random value between 0.65 and 0.95.
It does not run OriginChain or read study files.
"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import yaml

RETIRED_NOTE = (
    "Retired synthetic demo. This script draws a seeded random number. "
    "It does not run OriginChain or read study files."
)

p = Path(__file__).resolve().parent.parent.parent
cfg = yaml.safe_load((p / "configs" / "global_seed.yml").read_text())
SEED = int(cfg.get("SEED", 42))

parser = argparse.ArgumentParser(description=RETIRED_NOTE)
parser.add_argument("--version", type=int, default=1)
args = parser.parse_args()

rng = random.Random(SEED + args.version + 200)
value = round(rng.uniform(0.65, 0.95), 4)
out = p / "outputs" / "originchain" / f"originchain_v{args.version}.json"
out.parent.mkdir(parents=True, exist_ok=True)
payload = {
    "engine": "OriginChain",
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
print(f"RETIRED SYNTHETIC DEMO (OriginChain): {RETIRED_NOTE}")
print(f"Wrote {out}")
