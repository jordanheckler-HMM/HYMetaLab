#!/usr/bin/env python3
"""
TruthLens Core Implementation - Minimal Stub
Provides basic text quality scoring for testing purposes
"""

from __future__ import annotations

import re


class TruthLensCore:
    """
    Minimal TruthLens implementation for test compatibility
    Returns deterministic scores based on text features
    """

    def __init__(self, config_path=None):
        self.config_path = config_path
        self.weight_claim_clarity = 0.33
        self.weight_citation_presence = 0.33
        self.weight_causal_tokens = 0.34

    def compute_truth_index(self, text: str) -> dict:
        """
        Compute truth index for given text
        Returns deterministic score based on text features
        """
        if not isinstance(text, str):
            raise TypeError("Input must be a string")

        if not text or len(text.strip()) == 0:
            return {
                "truth_index": 0.0,
                "word_count": 0,
                "has_citations": False,
                "components": {
                    "claim_clarity": 0.0,
                    "citation_presence": 0.0,
                    "causal_tokens": 0.0,
                },
                "error": "Empty text",
            }

        word_count = len(text.split())
        citation_count = self._citation_count(text)
        causal_count = self._causal_count(text)

        claim_clarity = self._claim_clarity(text, word_count)
        citation_presence = min(1.0, citation_count / 2.0)
        causal_tokens = min(1.0, causal_count / 2.0)

        score = (
            self.weight_claim_clarity * claim_clarity
            + self.weight_citation_presence * citation_presence
            + self.weight_causal_tokens * causal_tokens
        )
        score = max(0.0, min(1.0, score))

        return {
            "truth_index": score,
            "word_count": word_count,
            "has_citations": citation_count > 0,
            "components": {
                "claim_clarity": claim_clarity,
                "citation_presence": citation_presence,
                "causal_tokens": causal_tokens,
            },
        }

    def _citation_count(self, text: str) -> int:
        count = 0
        count += len(re.findall(r"\[[^\]]+\]", text))
        count += len(re.findall(r"\([^)]*\d{4}[^)]*\)", text))
        lowered = text.lower()
        if "doi.org/" in lowered or "doi:" in lowered:
            count += 1
        if "http://" in lowered or "https://" in lowered:
            count += 1
        if "et al" in lowered:
            count += 1
        return count

    def _causal_count(self, text: str) -> int:
        causal_words = [
            "because",
            "therefore",
            "thus",
            "consequently",
            "leads to",
            "causes",
        ]
        lowered = text.lower()
        return sum(1 for word in causal_words if word in lowered)

    def _claim_clarity(self, text: str, word_count: int) -> float:
        score = 0.35
        if 8 <= word_count <= 250:
            score += 0.25
        if re.search(r"\d", text):
            score += 0.2
        if any(token in text.lower() for token in ["mean", "ci", "p<", "n="]):
            score += 0.2
        hedge_words = ["might", "possibly", "perhaps", "maybe", "unclear"]
        hedge_count = sum(1 for word in hedge_words if word in text.lower())
        if hedge_count:
            score -= min(0.3, 0.1 * hedge_count)
        return max(0.0, min(1.0, score))
