"""
Contextualizer rewriter: rewrites placeholders in sub-claims based on historical knowledge base

Core strategy:
  - Output placeholders (symbols in subclaim['symbols']) → rewrite as declarative placeholder expressions (not questions)
  - Input placeholders (consume symbols from preceding sub-claims) → LLM intelligently selects and rewrites from candidate values
"""
import json
import logging
import re
from typing import Dict, List, Optional, Set, Tuple
import os
import sys

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from llm_client import get_llm_client
from knowledge_base import KnowledgeBase
import config

logger = logging.getLogger(__name__)

# Match [X], [D1], [director D1], [composer A], etc. placeholders
# group(1) = descriptor (may be None), group(2) = symbol
_PLACEHOLDER_RE = re.compile(r'\[(?:([^\]]*?)\s+)?([A-Z][A-Z0-9]*)\]')


class Contextualizer:
    """
    Contextualizer rewrites sub-claims with symbolic placeholders into concrete verifiable claims
    based on the historical knowledge base.

    Key distinction:
      - Output placeholders → retain as type-hinted placeholder expressions (e.g., "a director D1"), avoid question form
      - Input placeholders → LLM intelligently selects the best entity from knowledge base candidates
    """

    def __init__(self):
        self.llm_client = get_llm_client()

    @staticmethod
    def _find_placeholders(text: str) -> List[str]:
        """Extract all placeholder symbols from text (e.g., ['H', 'D1'])"""
        return [m.group(2) for m in _PLACEHOLDER_RE.finditer(text)]

    @staticmethod
    def _rewrite_output_placeholders(text: str, output_symbols: Set[str]) -> str:
        """
        Rewrite output placeholders (symbols that the sub-claim itself needs to discover/solve)
        into declarative placeholder expressions.

        [person H]       → "a person H"
        [director D1]    → "a director D1"
        [H]              → "an entity H"

        This preserves the "entity to-be-resolved" retrieval intent while avoiding
        question form noise in verification.
        """
        def _replace_output(m):
            desc = (m.group(1) or '').strip()
            sym  = m.group(2)
            if sym not in output_symbols:
                return m.group(0)
            if desc:
                article = 'an' if desc[:1].lower() in {'a', 'e', 'i', 'o', 'u'} else 'a'
                return f"{article} {desc} {sym}"
            return f"an entity {sym}"

        cleaned = _PLACEHOLDER_RE.sub(_replace_output, text)
        cleaned = re.sub(r'\s{2,}', ' ', cleaned).strip()
        return cleaned

    def run(self, subclaim: Dict, knowledge_base: KnowledgeBase) -> Dict:
        """
        Rewrite a sub-claim.

        Flow:
          1. Separate output placeholders from input placeholders
          2. Output placeholders → rewrite as declarative placeholder expressions (avoid question form)
          3. Input placeholders:
             a. Exactly 1 candidate value → replace directly (no LLM needed)
             b. Multiple candidate values / 0 candidates → collect and pass to LLM for intelligent selection
          4. Call LLM once to complete all candidate selections requiring intelligence + polish
             (keep as declarative statement)

        Args:
            subclaim: {"id": "C1", "text": "...", "symbols": ["H"]}
            knowledge_base: historical knowledge base

        Returns:
            Dict: {
                "text": rewritten text,
                "usage": {
                    "prompt_tokens": int,
                    "completion_tokens": int,
                    "total_tokens": int
                }
            }
        """
        text = subclaim['text']
        output_symbols = set(subclaim.get('symbols', []))
        all_symbols = self._find_placeholders(text)

        usage = {
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0
        }

        # No placeholders → return as-is
        if not all_symbols:
            logger.info(f"No placeholders in text, returning as-is: {text[:60]}")
            return {"text": text, "usage": usage}

        # === Step 1: Separate input / output placeholders ===
        input_symbols = [s for s in all_symbols if s not in output_symbols]

        # === Step 2: Rewrite output placeholders to question form ===
        rewritten = self._rewrite_output_placeholders(text, output_symbols)

        # === Step 3: Process input placeholders ===
        # Priority protocol:
        #   1) Prioritize explicit candidate values from symbol_map
        #   2) Only fall back to knowledge base triples when symbol_map has no candidates
        needs_llm: List[Tuple[str, str, List[str]]] = []   # (symbol, desc, candidates)
        unresolved_inputs: List[str] = []
        for sym in input_symbols:
            entry = knowledge_base.get_symbol(sym)
            if entry is None:
                # Symbol not in symbol_map: record as unresolved input, will use KB fallback later
                logger.warning(f"Symbol [{sym}] not found in symbol_map, defer to KB fallback")
                unresolved_inputs.append(sym)
                continue

            candidates = entry.get("values", [])
            desc = entry.get("desc", "")

            if len(candidates) == 1:
                # Unique candidate → replace directly (high confidence, no LLM needed)
                val = candidates[0]
                for m in list(_PLACEHOLDER_RE.finditer(rewritten)):
                    if m.group(2) == sym:
                        rewritten = rewritten.replace(m.group(0), val, 1)
                logger.info(f"Direct replace from symbol_map: [{desc} {sym}] -> {val}")
            elif len(candidates) > 1:
                # Multiple candidates → LLM needs to select from symbol_map candidates
                needs_llm.append((sym, desc, candidates))
            else:
                # Symbol exists but candidates empty: fall back to KB fallback
                logger.warning(f"Symbol [{sym}] has empty candidates in symbol_map, defer to KB fallback")
                unresolved_inputs.append(sym)

        # Clean up extra whitespace
        rewritten = re.sub(r'\s{2,}', ' ', rewritten).strip()

        # === Step 4: If there are symbols needing LLM selection, call LLM ===
        remaining_placeholders = self._find_placeholders(rewritten)
        if not remaining_placeholders:
            # All symbols resolved
            logger.info(f"Contextualizer: '{text[:50]}' -> '{rewritten[:50]}'")
            return {"text": rewritten, "usage": usage}

        if needs_llm:
            prompt = self._build_selection_prompt(rewritten, needs_llm, knowledge_base, output_symbols)
        elif unresolved_inputs:
            # Only fall back to knowledge base inference when input symbols cannot get explicit candidates from symbol_map
            prompt = self._build_fallback_prompt(rewritten, knowledge_base, unresolved_inputs, output_symbols)
        else:
            # Remaining placeholders are likely output symbols, no need to further instantiate
            logger.info("Only output/unresolved placeholders remain; keep protected rewrite without fallback")
            return {"text": rewritten, "usage": usage}

        llm_response = self.llm_client.call_llm(
            messages=[{"role": "user", "content": prompt}],
            agent_name="Contextualizer",
            max_tokens=config.CONTEXTUALIZER_MAX_TOKENS,
            temperature=0.0
        )

        result = llm_response['content'].strip()
        usage = llm_response['usage']

        if result.startswith('"') and result.endswith('"'):
            result = result[1:-1]

        # Post-hoc protection: output symbols of current sub-claim should not be replaced with concrete entities
        # If output symbol tokens completely disappear from result, they may have been instantiated incorrectly,
        # fall back to local rewritten version
        missing_output_symbols = []
        for sym in output_symbols:
            if re.search(rf'\b{re.escape(sym)}\b', result) is None:
                missing_output_symbols.append(sym)
        if missing_output_symbols:
            logger.warning(
                f"Output symbols instantiated unexpectedly {missing_output_symbols}; "
                f"fallback to protected rewrite for subclaim {subclaim.get('id', 'unknown')}"
            )
            result = rewritten

        # Validation
        final_remaining = self._find_placeholders(result)
        if final_remaining:
            logger.warning(f"Contextualizer left unresolved: {final_remaining} in: {result[:60]}")

        logger.info(f"Contextualizer (LLM): '{text[:50]}' -> '{result[:50]}'")
        return {"text": result, "usage": usage}

    def _build_selection_prompt(
        self,
        subclaim_text: str,
        needs_llm: List[Tuple[str, str, List[str]]],
        knowledge_base: KnowledgeBase,
        output_symbols: Set[str]
    ) -> str:
        """
        Build LLM intelligent selection prompt.
        Let LLM choose the best candidate value from multiple options and rewrite the sub-claim.
        """
        # Build candidate value information
        symbol_info_lines = []
        for sym, desc, candidates in needs_llm:
            label = f"[{desc} {sym}]" if desc else f"[{sym}]"
            vals = ", ".join(f'"{v}"' for v in candidates)
            symbol_info_lines.append(f"  {label} — candidates: [{vals}]")
        symbol_info = "\n".join(symbol_info_lines)

        kb_text = knowledge_base.to_prompt_string()

        prompt = f"""You are a claim rewriter. Your task is to replace symbolic placeholders in a sub-claim with the most appropriate concrete values.

SUB-CLAIM: "{subclaim_text}"

SYMBOLS TO RESOLVE (each has multiple candidate values — pick the best one based on context):
{symbol_info}

KNOWLEDGE BASE (for reference):
{kb_text}

RULES:
1. For each symbol, choose the single best candidate value that makes the sub-claim factually coherent and verifiable.
2. Consider the context: which entity logically fits the role described by the placeholder's descriptor (e.g., a "director" should be a person who directs films).
3. Replace only INPUT symbols (those with candidate values) in the sub-claim.
4. DO NOT replace or instantiate OUTPUT symbols in this sub-claim: {', '.join(sorted(output_symbols)) if output_symbols else '(none)'}.
5. Keep OUTPUT symbols as symbolic variables (e.g., "a director D1", "an entity X").
6. Keep the output as a declarative, verifiable claim sentence (NOT a question).
7. Do not use question words such as who/what/which/when/where/why/how.
8. Output ONLY the rewritten claim. No explanation, no quotes around it.

Rewritten Claim:"""

        return prompt

    def _build_fallback_prompt(
        self,
        subclaim_text: str,
        knowledge_base: KnowledgeBase,
        placeholders: List[str],
        output_symbols: Set[str]
    ) -> str:
        """
        Fallback prompt: when residual placeholders are not in needs_llm (e.g., unknown symbols),
        let LLM try to resolve them from the entire knowledge base.
        """
        kb_text = knowledge_base.to_prompt_string()

        prompt = f"""You are a claim rewriter. Replace the symbolic placeholders in the sub-claim with concrete values from the knowledge base.

TASK: The sub-claim contains placeholders {', '.join(f'[{p}]' for p in placeholders)} that must be replaced with real entities/values.

RULES:
1. Look at each placeholder and find the corresponding entity in the knowledge base.
2. The knowledge base contains triples from previous sub-claims. Match placeholders to the OBJECT or SUBJECT of relevant triples.
3. Replace only resolvable INPUT placeholders; do not instantiate output symbols in this sub-claim: {', '.join(sorted(output_symbols)) if output_symbols else '(none)'}.
4. For unresolved or output symbols, keep symbolic variable form (e.g., "a person P1", "an entity X").
5. Keep the output as a declarative claim sentence (NOT a question).
6. Do not use question words such as who/what/which/when/where/why/how.
7. Output ONLY the rewritten claim. No explanation, no quotes around it.

Knowledge Base:
{kb_text}

Sub-claim: "{subclaim_text}"
Placeholders to resolve: {', '.join(f'[{p}]' for p in placeholders)}

Rewritten Claim:"""

        return prompt
