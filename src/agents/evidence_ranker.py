"""
Evidence Ranker: evidence ranking module for HoverScore calculation
"""
import logging
from typing import List, Dict, Tuple
import os
import sys

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from llm_client import get_llm_client
import config

logger = logging.getLogger(__name__)


class EvidenceRanker:
    """
    Evidence Ranker is responsible for globally ranking all retrieved evidence
    for HoverScore calculation
    """

    def __init__(self):
        self.llm_client = get_llm_client()

    def run(self, claim: str, all_evidence: List[Dict]) -> List[Dict]:
        """
        Rank evidence by relevance

        Args:
            claim: original overall claim
            all_evidence: aggregated evidence retrieved for all sub-claims

        Returns:
            ranked evidence list in format [
                {
                    "doc_id": str,
                    "text": str,
                    "score": float,
                    "rank": int
                },
                ...
            ]
        """
        if not all_evidence:
            return []

        # Strategy 1: Rank by BM25 original score (saves tokens)
        # If all evidence has a score, sort directly by score
        if all(ev.get('score') is not None for ev in all_evidence):
            sorted_evidence = sorted(all_evidence, key=lambda x: x.get('score', 0.0), reverse=True)

            # Add rank
            for i, ev in enumerate(sorted_evidence):
                ev['rank'] = i + 1

            logger.info(f"Ranked {len(sorted_evidence)} evidence by BM25 score")
            return sorted_evidence

        # Strategy 2: If no score, or more fine-grained ranking is needed, call LLM (optional)
        # For now, to save tokens, we don't implement LLM ranking and return original order
        logger.warning("Some evidence missing BM25 score, using original order")
        for i, ev in enumerate(all_evidence):
            ev['rank'] = i + 1

        return all_evidence

    def rank_with_llm(self, claim: str, evidence: List[Dict], top_k: int = 20) -> List[Dict]:
        """
        Use LLM to re-rank evidence (optional, higher token consumption)

        Args:
            claim: original overall claim
            evidence: evidence list
            top_k: keep top k evidence

        Returns:
            re-ranked evidence list
        """
        if len(evidence) <= top_k:
            # Evidence count is small, keep all
            return evidence

        # Build prompt (simplified version provided here)
        evidence_texts = []
        for i, ev in enumerate(evidence):
            evidence_texts.append(f"[{i+1}] {ev.get('text', '')[:200]}")  # truncate long text

        evidence_str = "\n".join(evidence_texts[:50])  # limit count to avoid over-length

        prompt = f"""Rank the following evidence by relevance to the claim. Output a comma-separated list of evidence IDs in descending order of relevance.

Claim: {claim}

Evidence:
{evidence_str}

Ranked IDs (e.g., "3,7,1,5,..."):"""

        try:
            response = self.llm_client.call_llm(
                messages=[{"role": "user", "content": prompt}],
                agent_name="EvidenceRanker",
                max_tokens=config.RANKER_MAX_TOKENS,
                temperature=0.0
            )

            # Parse ranking result
            ranked_ids = [int(x.strip()) for x in response.strip().split(',') if x.strip().isdigit()]

            # Reorganize evidence
            ranked_evidence = []
            for eid in ranked_ids[:top_k]:
                if 0 < eid <= len(evidence):
                    ev = evidence[eid - 1]
                    ev['rank'] = len(ranked_evidence) + 1
                    ranked_evidence.append(ev)

            # Supplement evidence not ranked
            ranked_ids_set = set(ranked_ids)
            for i, ev in enumerate(evidence):
                if i + 1 not in ranked_ids_set and len(ranked_evidence) < top_k:
                    ev['rank'] = len(ranked_evidence) + 1
                    ranked_evidence.append(ev)

            logger.info(f"Re-ranked {len(ranked_evidence)} evidence using LLM")
            return ranked_evidence

        except Exception as e:
            logger.error(f"LLM ranking failed: {e}, falling back to original order")
            for i, ev in enumerate(evidence[:top_k]):
                ev['rank'] = i + 1
            return evidence[:top_k]
