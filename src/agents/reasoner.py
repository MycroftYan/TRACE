"""
Reasoner: Performs reasoning and judgment based on logical graphs and evidence
"""
import json
import logging
from typing import Dict, List
import os
import sys

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from llm_client import get_llm_client, estimate_sections, estimate_tokens
from knowledge_base import KnowledgeBase
import config

logger = logging.getLogger(__name__)


class Reasoner:
    """
    Reasoner is responsible for determining the truth value of sub-claims based on evidence and logical graphs, and extracting new knowledge
    """
    
    def __init__(self):
        self.llm_client = get_llm_client()
        
    def run(
        self,
        subclaim: str,
        logic_graph: str,
        evidence: List[Dict],
        knowledge_base: KnowledgeBase,
        output_symbols: List[str] = None,
        graph_edges: List[Dict] = None,
        reasoner_profile: str = "evidence"
    ) -> Dict:
        """
        Perform reasoning and determine the verdict for a sub-claim

        Args:
            subclaim: Sub-claim text
            logic_graph: Logical graph in Mermaid format (may be empty during ablation experiments)
            evidence: List of evidence items
            knowledge_base: Historical knowledge base

        Returns:
            {
                "knowledge": [
                    {"subject": "...", "relation": "...", "object": "...", "confidence": "..."},
                    ...
                ],
                "reasoning": "...",  # Reasoning process
                "verdict": "SUPPORTED" | "NOT_SUPPORTED"
            }
        """
        prompt = self._build_prompt(
            subclaim,
            logic_graph,
            evidence,
            knowledge_base,
            output_symbols or [],
            graph_edges or [],
            reasoner_profile
        )
        
        # Try up to 2 times (retry on JSON format errors)
        total_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
        for attempt in range(2):
            llm_response = self.llm_client.call_llm(
                messages=[{"role": "user", "content": prompt}],
                agent_name="Reasoner",
                max_tokens=config.REASONER_MAX_TOKENS,
                temperature=0.0,
                json_mode=True
            )
            
            usage = llm_response['usage']
            total_usage['prompt_tokens'] += usage['prompt_tokens']
            total_usage['completion_tokens'] += usage['completion_tokens']
            total_usage['total_tokens'] += usage['total_tokens']

            result = self._parse_response(llm_response['content'])
            if result is not None:
                result['usage'] = total_usage
                logger.info(f"Reasoner verdict: {result['verdict']} for subclaim: {subclaim[:50]}...")
                return result
            
            logger.warning(f"Reasoner JSON parse failed (attempt {attempt+1}), retrying...")

        # Both attempts failed, default to SUPPORTED
        logger.error(f"Reasoner parse failed after 2 attempts, defaulting to SUPPORTED")
        return {
            'verdict': 'SUPPORTED',
            'knowledge': [],
            'reasoning': 'JSON parse failed after 2 attempts',
            'usage': total_usage
        }
    
    def _build_prompt(
        self,
        subclaim: str,
        logic_graph: str,
        evidence: List[Dict],
        knowledge_base: KnowledgeBase,
        output_symbols: List[str],
        graph_edges: List[Dict],
        reasoner_profile: str
    ) -> str:
        """
        Build the reasoning prompt
        """
        # Concatenate evidence
        evidence_texts = []
        for i, ev in enumerate(evidence):
            evidence_texts.append(f"[E{i+1}] {ev.get('text', '')}")
        evidence_str = "\n".join(evidence_texts) if evidence_texts else "(No evidence provided)"

        # Knowledge base
        kb_str = knowledge_base.to_prompt_string()

        # Logical graph
        if logic_graph:
            graph_section = f"\nLogical Graph:\n```mermaid\n{logic_graph}\n```\n"
        else:
            graph_section = "\n(No logical graph provided)\n"

        # Structured edge provenance (from Grapher parsing)
        if graph_edges:
            edge_lines = []
            for e in graph_edges:
                rel = e.get('relation', '')
                src_t = e.get('source_type', 'unknown')
                ids = e.get('evidence_ids', []) or []
                ids_str = ",".join(ids) if ids else "-"
                edge_lines.append(f"- {e.get('from','?')} -> {e.get('to','?')} | rel={rel} | source_type={src_t} | evidence_ids={ids_str}")
            graph_edges_section = "\nGraph Edges with Provenance:\n" + "\n".join(edge_lines) + "\n"
        else:
            graph_edges_section = "\n(Graph edge provenance unavailable)\n"

        if getattr(config, 'DEBUG_TOKEN_STATS', False):
            token_breakdown = estimate_sections({
                "subclaim": subclaim,
                "evidence": evidence_str,
                "logic_graph": logic_graph or "",
                "graph_edges": graph_edges_section,
                "knowledge_base": kb_str,
                "output_symbols": ", ".join(output_symbols or []),
            }, model=config.LLM_MODEL)
            total_est = sum(token_breakdown.values())
            if total_est:
                ratio = {k: f"{v}/{total_est} ({(v/total_est)*100:.1f}%)" for k, v in token_breakdown.items()}
            else:
                ratio = {k: "0/0 (0.0%)" for k in token_breakdown}
            logger.info(
                "[TokenStats][Reasoner][PromptBreakdown] total_est=%s details=%s",
                total_est,
                ratio
            )
            logger.info(
                "[TokenStats][Reasoner][GraphEdgesSummary] lines=%s",
                len(graph_edges_section.splitlines())
            )
        
        evidence_prompt = """You are a fact-checking reasoner. Your task is to determine whether a sub-claim is SUPPORTED or NOT_SUPPORTED based on the provided evidence, logical graph, and historical knowledge.

Instructions:
1. Carefully analyze the sub-claim, evidence, logical graph, and historical knowledge.
2. Determine if the evidence supports the sub-claim.
3. IMPORTANT judgment principle:
   - If evidence directly confirms the claim, verdict is SUPPORTED.
   - If evidence directly contradicts the claim, verdict is NOT_SUPPORTED.
   - If evidence is insufficient or ambiguous, do not conclude NOT_SUPPORTED unless there is direct contradictory evidence.
4. Extract at most 3-5 KEY knowledge triples that are directly relevant to the claim and explicitly grounded in evidence when possible.
5. You MUST resolve output symbols for this sub-claim: {output_symbols}
   - For each symbol, provide candidate answers inferred from evidence/graph/knowledge.
   - Single answer: candidates list with one value.
   - Multiple plausible answers: include all plausible values in candidates list.
   - If unresolved: use empty candidates list.
6. Output in JSON format with keys:
   - "knowledge": list of at most 5 triples, each with {{"subject": "...", "relation": "...", "object": "...", "confidence": "high|medium|low"}}
   - "symbol_resolutions": list, each with {{"symbol": "...", "candidates": ["..."]}}
   - "reasoning": 1-2 sentence explanation (keep it brief)
   - "verdict": "SUPPORTED" or "NOT_SUPPORTED"

Example:
Sub-claim: "Christopher Nolan directed Interstellar"
Evidence:
[E1] Interstellar is a 2014 science fiction film directed by Christopher Nolan.
[E2] The film stars Matthew McConaughey, Anne Hathaway, and Jessica Chastain.

Historical Knowledge:
(Knowledge base is empty)

Output:
```json
{{
  "knowledge": [
    {{"subject": "Interstellar", "relation": "directed_by", "object": "Christopher Nolan", "confidence": "high"}},
    {{"subject": "Interstellar", "relation": "release_year", "object": "2014", "confidence": "high"}},
    {{"subject": "Interstellar", "relation": "stars", "object": "Matthew McConaughey", "confidence": "high"}}
  ],
  "symbol_resolutions": [
    {{"symbol": "D1", "candidates": ["Christopher Nolan"]}}
  ],
  "reasoning": "Evidence E1 directly states that Christopher Nolan directed Interstellar. This is a clear and explicit confirmation.",
  "verdict": "SUPPORTED"
}}
```

Now analyze the following:

Sub-claim: "{subclaim}"

Evidence:
{evidence}
{graph_section}
{graph_edges_section}
Historical Knowledge:
{kb}

Output:"""

        brief_prompt = """You are a fact-checking reasoner for BRIEF claims.

Context:
- This claim has been classified as BRIEF, meaning it should be answerable with widely known internal knowledge.
- External evidence may be empty in this path; this is expected.

Judgment policy for BRIEF:
1. Decide whether the sub-claim is SUPPORTED or NOT_SUPPORTED using common, high-confidence world knowledge.
2. Use NOT_SUPPORTED only when the claim clearly conflicts with well-established facts.
3. If the claim is plausible and there is no clear contradiction in available context, prefer SUPPORTED.
4. Be strict on hard qualifiers: negation polarity, numbers, dates/time granularity, and comparative direction.
5. If a required detail is highly specific and not confidently known, prefer SUPPORTED unless there is explicit contradiction.

Knowledge extraction:
- Extract at most 3 concise triples that directly justify your decision.
- Keep triples high-confidence and factual; avoid speculative details.

Symbol resolution:
- Resolve output symbols for this sub-claim: {output_symbols}
- For each symbol, return likely candidates.
- If unresolved, return empty candidates list.

Output JSON with keys:
- "knowledge": list of at most 3 triples, each with {{"subject": "...", "relation": "...", "object": "...", "confidence": "high|medium|low"}}
- "symbol_resolutions": list, each with {{"symbol": "...", "candidates": ["..."]}}
- "reasoning": 1-2 sentence explanation (brief and decisive)
- "verdict": "SUPPORTED" or "NOT_SUPPORTED"

Now analyze the following:

Sub-claim: "{subclaim}"

Evidence:
{evidence}
{graph_section}
{graph_edges_section}
Historical Knowledge:
{kb}

Output:"""

        prompt_template = brief_prompt if reasoner_profile == "brief" else evidence_prompt

        formatted_prompt = prompt_template.format(
            subclaim=subclaim,
            evidence=evidence_str,
            graph_section=graph_section,
            graph_edges_section=graph_edges_section,
            kb=kb_str,
            output_symbols=output_symbols
        )

        if getattr(config, 'DEBUG_TOKEN_STATS', False):
            prompt_est = estimate_tokens(formatted_prompt, model=config.LLM_MODEL)
            logger.info("[TokenStats][Reasoner][PromptTotalEstimate] total=%s", prompt_est)

        return formatted_prompt
    
    def _parse_response(self, raw_content: str):
        """
        Parse LLM response content. Returns dict on success, None on JSON parse failure (triggers retry).
        """
        try:
            raw = raw_content.strip()

            # Extract JSON block
            if "```json" in raw:
                start = raw.find("```json") + 7
                end = raw.find("```", start)
                raw = raw[start:end].strip()
            elif "```" in raw:
                start = raw.find("```") + 3
                end = raw.find("```", start)
                raw = raw[start:end].strip()

            result = json.loads(raw)

            if 'verdict' not in result:
                logger.warning("Missing 'verdict' field, defaulting to SUPPORTED")
                result['verdict'] = 'SUPPORTED'

            verdict = result['verdict'].upper()
            if verdict not in ['SUPPORTED', 'NOT_SUPPORTED']:
                logger.warning(f"Invalid verdict: {verdict}, defaulting to SUPPORTED")
                verdict = 'SUPPORTED'

            symbol_resolutions = result.get('symbol_resolutions', [])
            if not isinstance(symbol_resolutions, list):
                symbol_resolutions = []

            normalized_symbol_resolutions = []
            for item in symbol_resolutions:
                if not isinstance(item, dict):
                    continue
                sym = str(item.get('symbol', '')).strip()
                cands = item.get('candidates', [])
                if not isinstance(cands, list):
                    cands = [str(cands)] if cands else []
                cands = [str(c).strip() for c in cands if str(c).strip()]
                if sym:
                    normalized_symbol_resolutions.append({'symbol': sym, 'candidates': cands})

            return {
                'verdict': verdict,
                'knowledge': result.get('knowledge', []),
                'symbol_resolutions': normalized_symbol_resolutions,
                'reasoning': result.get('reasoning', '')
            }

        except (json.JSONDecodeError, Exception) as e:
            logger.error(f"Failed to parse Reasoner response: {e}. Content: {raw_content[:200]}")
            return None
