"""
Grapher: NER + LLM graph construction
"""
import json
import logging
import threading
import re
from typing import List, Dict
import os
import sys

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from llm_client import get_llm_client, estimate_sections, estimate_tokens
from knowledge_base import KnowledgeBase
import config

logger = logging.getLogger(__name__)


class Grapher:
    """
    Grapher is responsible for extracting entities and relationships from evidence to build a logical graph.
    Strategy: Use spaCy NER for initial entity extraction, LLM for relationship judgment and supplementation
    """

    # Class-level variables for singleton pattern spaCy model loading, ensure multi-threaded shared memory
    _nlp_model = None
    _nlp_lock = threading.Lock()

    def __init__(self, use_spacy=True):
        self.llm_client = get_llm_client()
        self.nlp = None
        if use_spacy:
            self._load_nlp_model()
        else:
            logger.info("Using LLM-only mode for entity extraction (spaCy disabled)")

    def _load_nlp_model(self):
        """
        Thread-safely load spaCy model (singleton pattern)
        """
        if Grapher._nlp_model is not None:
            self.nlp = Grapher._nlp_model
            return

        with Grapher._nlp_lock:
            # Double-check locking
            if Grapher._nlp_model is not None:
                self.nlp = Grapher._nlp_model
                return

            try:
                import spacy
            except Exception:
                spacy = None
                logger.warning("spaCy import failed. Will use LLM-only mode.")

            if spacy is not None:
                # Load config-specified model first, otherwise try in preset order
                models_to_try = []
                if hasattr(config, 'SPACY_MODEL'):
                    models_to_try.append(config.SPACY_MODEL)
                models_to_try.extend(["en_core_web_trf", "en_core_web_sm"])

                # Deduplicate
                models_to_try = list(dict.fromkeys(models_to_try))

                for model in models_to_try:
                    try:
                        logger.info(f"Attempting to load spaCy model: {model}...")
                        Grapher._nlp_model = spacy.load(model)
                        self.nlp = Grapher._nlp_model
                        logger.info(f"Successfully loaded spaCy model: {model}")
                        break
                    except Exception as e:
                        logger.warning(f"Failed to load {model}: {e}")

                if self.nlp is None:
                    logger.warning("All spaCy models failed. Will use LLM-only mode.")

    def run(
        self,
        claim: str,
        subclaim: str,
        evidence: List[Dict],
        knowledge_base: KnowledgeBase
    ) -> Dict:
        """
        Build logical graph.

        Returns:
            Dict: {
                "mermaid": Readable text representation of edge list (for reuse in Reasoner prompt),
                "edges": List[Dict],
                "usage": Dict
            }
        """
        if not config.USE_LOGIC_GRAPH:
            logger.info("Logic graph disabled (ablation mode)")
            return {"mermaid": "", "edges": [], "usage": {}}

        # Step 1: Extract entities using spaCy
        entities = self._extract_entities_with_spacy(evidence)

        # Step 2: LLM outputs JSON edge list
        graph_res = self._build_graph_with_llm(
            claim, subclaim, evidence, entities, knowledge_base
        )

        graph_edges = graph_res['edges']
        logic_graph = self._edges_to_text(graph_edges)
        logger.info(f"Grapher built logic graph with {len(graph_edges)} edges")

        return {
            "mermaid": logic_graph,
            "edges": graph_edges,
            "usage": graph_res['usage']
        }

    def _extract_entities_with_spacy(self, evidence: List[Dict]) -> List[Dict]:
        """
        Extract entities using spaCy NER.

        Returns:
            Entity list, format [{"text": "...", "label": "PERSON|ORG|..."}]
        """
        if self.nlp is None:
            return []

        entities = []
        seen = set()

        for ev in evidence:
            text = ev.get('text', '')
            if not text:
                continue

            try:
                doc = self.nlp(text)
                for ent in doc.ents:
                    key = (ent.text.lower(), ent.label_)
                    if key not in seen:
                        entities.append({
                            'text': ent.text,
                            'label': ent.label_
                        })
                        seen.add(key)
            except Exception as e:
                logger.error(f"spaCy NER failed: {e}")

        logger.info(f"Extracted {len(entities)} entities with spaCy")
        return entities

    def _build_graph_with_llm(
        self,
        claim: str,
        subclaim: str,
        evidence: List[Dict],
        entities: List[Dict],
        knowledge_base: KnowledgeBase
    ) -> Dict:
        """
        Use LLM to build logical graph in JSON format.
        """
        prompt = self._build_prompt(claim, subclaim, evidence, entities, knowledge_base)

        llm_response = self.llm_client.call_llm(
            messages=[{"role": "user", "content": prompt}],
            agent_name="Grapher",
            max_tokens=config.GRAPHER_MAX_TOKENS,
            temperature=0.0,
            json_mode=True
        )

        edges = self._parse_json_response(llm_response['content'])

        return {
            "edges": edges,
            "usage": llm_response['usage']
        }

    def _build_prompt(
        self,
        claim: str,
        subclaim: str,
        evidence: List[Dict],
        entities: List[Dict],
        knowledge_base: KnowledgeBase
    ) -> str:
        """
        Build prompt.
        """
        evidence_texts = []
        for i, ev in enumerate(evidence):
            evidence_texts.append(f"[E{i+1}] {ev.get('text', '')}")
        evidence_str = "\n".join(evidence_texts)

        if entities:
            entity_list = ", ".join([f"{e['text']} ({e['label']})" for e in entities[:20]])
        else:
            entity_list = "(No entities extracted)"

        kb_str = knowledge_base.to_prompt_string()

        if getattr(config, 'DEBUG_TOKEN_STATS', False):
            token_breakdown = estimate_sections({
                "claim": claim,
                "subclaim": subclaim,
                "evidence": evidence_str,
                "entities": entity_list,
                "knowledge_base": kb_str,
            }, model=config.LLM_MODEL)
            total_est = sum(token_breakdown.values())
            if total_est:
                ratio = {k: f"{v}/{total_est} ({(v/total_est)*100:.1f}%)" for k, v in token_breakdown.items()}
            else:
                ratio = {k: "0/0 (0.0%)" for k in token_breakdown}
            logger.info(
                "[TokenStats][Grapher][PromptBreakdown] total_est=%s details=%s",
                total_est,
                ratio
            )

        prompt = """You are a logical graph builder. Your task is to extract entities and relationships from the evidence, relevant to verifying a sub-claim, and return them as a JSON edge list.

Instructions:
1. Read the sub-claim, evidence, and extracted entities carefully.
2. Identify key entities and their relationships relevant to the sub-claim.
3. For each relationship, specify provenance:
   - "source_type": "evidence" if directly stated in evidence; "inferred" if derived/implied
   - "evidence_ids": list of evidence IDs (e.g. ["E1","E2"]) supporting the edge; empty list if inferred
4. Do NOT invent numeric/date facts unless explicitly present in evidence.
5. Use concise entity names and relationship descriptions.
6. Output ONLY valid JSON in this exact schema:

{{
  "edges": [
    {{
      "from": "<source entity name>",
      "to": "<target entity name>",
      "relation": "<relationship>",
      "source_type": "evidence" | "inferred",
      "evidence_ids": ["E1", "E2"]
    }}
  ]
}}

Example:

Original Claim: "Barack Obama's alma mater has more Nobel Prize laureates than the university where Angela Merkel earned her doctorate."
Sub-claim: "Barack Obama attended [university U1] as his alma mater"
Evidence:
[E1] Barack Obama attended Columbia University and Harvard Law School.
[E2] He graduated from Columbia University in 1983 with a degree in political science.

Entities: Barack Obama (PERSON), Columbia University (ORG), Harvard Law School (ORG)

Output:
{{
  "edges": [
    {{"from": "Barack Obama", "to": "Columbia University", "relation": "attended", "source_type": "evidence", "evidence_ids": ["E1"]}},
    {{"from": "Barack Obama", "to": "Harvard Law School", "relation": "attended", "source_type": "evidence", "evidence_ids": ["E1"]}},
    {{"from": "Barack Obama", "to": "1983", "relation": "graduated_year", "source_type": "evidence", "evidence_ids": ["E2"]}},
    {{"from": "Columbia University", "to": "alma mater confirmed", "relation": "is_alma_mater", "source_type": "inferred", "evidence_ids": []}}
  ]
}}

Now construct the logical graph for the following:

Original Claim: "{claim}"
Sub-claim: "{subclaim}"

Evidence:
{evidence}

Extracted Entities: {entities}

Historical Knowledge Base:
{kb}

Output (JSON only):"""

        formatted_prompt = prompt.format(
            claim=claim,
            subclaim=subclaim,
            evidence=evidence_str,
            entities=entity_list,
            kb=kb_str
        )

        if getattr(config, 'DEBUG_TOKEN_STATS', False):
            prompt_est = estimate_tokens(formatted_prompt, model=config.LLM_MODEL)
            logger.info("[TokenStats][Grapher][PromptTotalEstimate] total=%s", prompt_est)

        return formatted_prompt

    def _parse_json_response(self, response: str) -> List[Dict]:
        """
        Parse JSON output from LLM, return edges list.
        Each edge format: {from, to, relation, source_type, evidence_ids}
        """
        try:
            raw = response.strip()
            # Handle cases still wrapped in ```json
            if raw.startswith("```"):
                start = raw.find("\n") + 1
                end = raw.rfind("```")
                raw = raw[start:end].strip()

            data = json.loads(raw)
            edges = data.get("edges", [])
            if not isinstance(edges, list):
                raise ValueError("'edges' is not a list")

            result = []
            for e in edges:
                result.append({
                    "from": str(e.get("from", "")),
                    "to": str(e.get("to", "")),
                    "relation": str(e.get("relation", "")),
                    "source_type": str(e.get("source_type", "unknown")),
                    "evidence_ids": list(e.get("evidence_ids", []))
                })
            return result

        except Exception as ex:
            logger.warning(f"Failed to parse Grapher JSON response: {ex}. Response: {response[:200]}")
            return []

    def _edges_to_text(self, edges: List[Dict]) -> str:
        """
        Convert edges to readable text for use in Reasoner prompt's graph_section.
        Format: from --[relation]--> to (src: E1,E2 | inferred)
        """
        if not edges:
            return ""
        lines = []
        for e in edges:
            src_ids = ",".join(e.get("evidence_ids", [])) if e.get("evidence_ids") else "INF"
            lines.append(
                f"{e.get('from','?')} --[{e.get('relation','?')}]--> {e.get('to','?')} (src: {src_ids})"
            )
        return "\n".join(lines)
