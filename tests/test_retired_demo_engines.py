import json
import subprocess
import sys
from pathlib import Path

ENGINES = [
    (
        "engines/guardian/run_version.py",
        "Guardian",
        "outputs/guardian/guardian_v1.json",
    ),
    (
        "engines/truthlens/run_version.py",
        "TruthLens",
        "outputs/truthlens/truthlens_v1.json",
    ),
    (
        "engines/meaningforge/run_version.py",
        "MeaningForge",
        "outputs/meaningforge/meaningforge_v1.json",
    ),
    (
        "engines/originchain/run_version.py",
        "OriginChain",
        "outputs/originchain/originchain_v1.json",
    ),
    (
        "engines/aletheia/run_version.py",
        "Aletheia",
        "outputs/aletheia/aletheia_v1.json",
    ),
]


def test_retired_demo_engines_are_labeled(tmp_path, monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    for script, engine, output in ENGINES:
        result = subprocess.run(
            [sys.executable, script, "--version", "1"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "RETIRED SYNTHETIC DEMO" in result.stdout
        payload = json.loads(Path(output).read_text())
        assert payload["engine"] == engine
        assert payload["synthetic_demo"] is True
        assert payload["retired"] is True
        assert "value" in payload
