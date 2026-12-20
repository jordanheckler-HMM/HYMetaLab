"""Check that key lab docs point at real files and have no leftover template text."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY_DOCS = [
    ROOT / "README.md",
    ROOT / "EXPERIMENTS.md",
    ROOT / "RESEARCH_MAPPING.md",
]
TEMPLATE_PLACEHOLDER = "Briefly state datasets, parameters, seeds, and procedures"
LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)]+)\)")


def _local_targets(doc: Path) -> list[str]:
    targets = []
    for _label, href in LINK_RE.findall(doc.read_text(encoding="utf-8")):
        href = href.strip()
        if not href or href.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target = href.split("#", 1)[0]
        if target:
            targets.append(target)
    return targets


def test_key_docs_exist():
    for doc in KEY_DOCS:
        assert doc.is_file(), f"missing key doc: {doc.name}"


def test_key_docs_have_no_template_placeholder():
    for doc in KEY_DOCS:
        text = doc.read_text(encoding="utf-8")
        assert (
            TEMPLATE_PLACEHOLDER not in text
        ), f"template placeholder remains in {doc.name}"
        assert "]()" not in text, f"empty markdown link remains in {doc.name}"


def test_key_doc_relative_links_exist():
    missing = []
    for doc in KEY_DOCS:
        for target in _local_targets(doc):
            path = (doc.parent / target).resolve()
            if not path.exists():
                missing.append(f"{doc.name} -> {target}")
    assert missing == [], "dead relative links:\n" + "\n".join(missing)
