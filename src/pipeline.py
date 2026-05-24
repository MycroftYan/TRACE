"""
Pipeline orchestration for main processing flow
"""
import logging
import re
from typing import Dict, List, Any, Set
import os
import sys

# Add src directory to path
sys.path.insert(0, os.path.dirname(__file__))

from agents import (
    Governor,
    Structurer,
    Contextualizer,
    Retriever,
    Grapher,
    Reasoner,
    EvidenceRanker
)
from knowledge_base import KnowledgeBase
import config

logger = logging.getLogger(__name__)


class Pipeline:
    """
    Fact-checking main pipeline
    Supports both open-book and gold modes
    """

    def __init__(self, mode: str = "open", dataset: str = "HOVER"):
        """
        Initialize Pipeline

        Args:
            mode: "open" or "gold"
            dataset: "HOVER" or "FEVEROUS"
        """
        self.mode = mode
        self.dataset = dataset

        # Initialize all agents
        self.governor = Governor() if mode == "open" else None
        self.structurer = Structurer()
        self.contextualizer = Contextualizer()
        self.retriever = Retriever() if mode == "open" else None
        self.grapher = Grapher()
        self.reasoner = Reasoner()
        self.evidence_ranker = EvidenceRanker()

        # Knowledge base for symbol grounding
        self.knowledge_base = KnowledgeBase()

        logger.info(f"Pipeline initialized in {mode} mode for {dataset} dataset")

    def process_claim(self, claim_data: Dict) -> Dict:
        """
        Process a single claim
        """
        claim = claim_data.get('claim', '')
        uid = claim_data.get('uid', 'unknown')

        logger.info(f"Processing claim {uid}: {claim[:100]}...")

        # Clear knowledge base before processing each claim
        self.knowledge_base.clear()

        # Initialize result
        result = {
            'uid': uid,
            'claim': claim,
            'gold_label': claim_data.get('label', ''),
            'mode': self.mode,
            'dataset': self.dataset,
            'num_hops': claim_data.get('num_hops', None),
            'supporting_facts': claim_data.get('supporting_facts', []),
            'token_usage': {
                'total_tokens': 0,
                'prompt_tokens': 0,
                'completion_tokens': 0,
                'by_agent': {}
            }
        }

        def _update_usage(usage_dict, agent_name=None):
            if not usage_dict:
                return
            result['token_usage']['total_tokens'] += usage_dict.get('total_tokens', 0)
            result['token_usage']['prompt_tokens'] += usage_dict.get('prompt_tokens', 0)
            result['token_usage']['completion_tokens'] += usage_dict.get('completion_tokens', 0)
            if agent_name:
                if agent_name not in result['token_usage']['by_agent']:
                    result['token_usage']['by_agent'][agent_name] = {
                        'total_tokens': 0, 'prompt_tokens': 0, 'completion_tokens': 0
                    }
                result['token_usage']['by_agent'][agent_name]['total_tokens'] += usage_dict.get('total_tokens', 0)
                result['token_usage']['by_agent'][agent_name]['prompt_tokens'] += usage_dict.get('prompt_tokens', 0)
                result['token_usage']['by_agent'][agent_name]['completion_tokens'] += usage_dict.get('completion_tokens', 0)

        try:
            if self.mode == "gold":
                dag_mode = getattr(config, 'DAG_MODE', 'dag')
                if dag_mode == 'none':
                    processed_res = self._process_no_decomp_gold(claim, claim_data)
                elif dag_mode == 'flat':
                    processed_res = self._process_flat_decomp_gold(claim, claim_data)
                else:
                    processed_res = self._process_complex_gold(claim, claim_data)
            else:
                processed_res = self._process_open_book(claim)

            # 1. Accumulate usage from top-level agents
            _update_usage(processed_res.get('governor_usage'), 'Governor')
            _update_usage(processed_res.get('structurer_usage'), 'Structurer')
            _update_usage(processed_res.get('retriever_usage'), 'Retriever')
            _update_usage(processed_res.get('grapher_usage'), 'Grapher')
            _update_usage(processed_res.get('reasoner_usage'), 'Reasoner')

            # 2. Accumulate usage from subclaim dimension
            if 'subclaim_results' in processed_res:
                for sr in processed_res['subclaim_results']:
                    _update_usage(sr.get('contextualizer_usage'), 'Contextualizer')
                    _update_usage(sr.get('retriever_usage'), 'Retriever')
                    _update_usage(sr.get('grapher_usage'), 'Grapher')
                    _update_usage(sr.get('reasoner_usage'), 'Reasoner')

            # 3. Merge other fields
            skip_keys = {'token_usage',
                         'governor_usage', 'structurer_usage', 'retriever_usage',
                         'grapher_usage', 'reasoner_usage'}
            for k, v in processed_res.items():
                if k not in skip_keys:
                    result[k] = v

            # 4. Re-rank evidence (only needed for open mode, for HoverScore etc.)
            all_ev = result.get('all_evidence') or result.get('evidence') or result.get('gold_evidence')
            if all_ev:
                if self.mode == "open":
                    result['all_evidence'] = self.evidence_ranker.run(claim, all_ev)
                else:
                    # gold mode preserves original order, avoiding unrelated ranking steps
                    result['all_evidence'] = all_ev

        except Exception as e:
            logger.error(f"Error processing claim {uid}: {e}", exc_info=True)
            result['error'] = str(e)
            if 'predicted_label' not in result:
                result['predicted_label'] = 'supports'

        return result

    def _process_open_book(self, claim: str) -> Dict:
        """
        Open-book mode processing pipeline
        """
        # Step 1: Governor determines complexity
        gov_result = self.governor.run(claim)
        complexity = gov_result['complexity']
        evidence_num = gov_result['evidence_num']

        result = {
            'complexity': complexity,
            'governor_reasoning': gov_result.get('reasoning', ''),
            'governor_usage': gov_result.get('usage')
        }

        dag_mode = getattr(config, 'DAG_MODE', 'dag')

        # Ablation: force complex routing (Governor still called to record its tokens)
        if getattr(config, 'FORCE_COMPLEX_ROUTING', False):
            complexity = 'complex'
            evidence_num = config.COMPLEX_EVIDENCE_NUM
            dag_mode = 'dag'  # Ensure full DAG pipeline, skip flat/none branches
            result['complexity'] = 'complex'  # Sync output label

        if complexity == 'brief':
            # Brief: direct Reasoner judgment (no evidence), not affected by DAG_MODE
            reason_result = self.reasoner.run(
                subclaim=claim,
                logic_graph="",
                evidence=[],
                knowledge_base=self.knowledge_base,
                reasoner_profile="brief"
            )

            result['verdict'] = reason_result['verdict']
            result['reasoning'] = reason_result['reasoning']
            result['predicted_label'] = 'supports' if reason_result['verdict'] == 'SUPPORTED' else 'refutes'
            result['reasoner_usage'] = reason_result.get('usage')

        elif dag_mode == 'none':
            # No decomposition: claim directly to Retriever→Grapher→Reasoner
            result.update(self._process_no_decomp(claim, evidence_num))

        elif dag_mode == 'flat':
            # Independent decomposition: subclaims have no symbols/dependencies, each retrieves and reasons independently
            result.update(self._process_flat_decomp(claim))

        elif complexity == 'medium':
            # Medium (complex-lite): lightweight decomposition (up to 2 subclaims), no Grapher
            medium_res = self._process_medium_lite(claim, evidence_num)
            result.update(medium_res)

        else:  # complex
            # Complex: full pipeline (decomposition + multi-hop reasoning)
            complex_res = self._process_complex(claim)
            result.update(complex_res)

        return result

    @staticmethod
    def _validate_and_fix_dependencies(struct_result: Dict) -> Dict:
        """
        Safety validation: automatically complete missing dependencies and fix incorrect directions
        based on symbol production/consumption relationships.

        Rule: If subclaim A's text references symbol X (as input, i.e., X is not in A.symbols),
              and subclaim B's symbols includes X (B is X's producer),
              then B must be processed before A -> dependency [A, B].
        """
        subclaims = struct_result.get('subclaims', [])
        deps = [tuple(d) for d in struct_result.get('dependencies', [])]
        dep_set = set(deps)

        # Build symbol -> producer_id mapping
        ph_re = re.compile(r'\[(?:[^\]]*?\s+)?([A-Z][A-Z0-9]*)\]')
        sym_producer: Dict[str, str] = {}
        for sc in subclaims:
            for sym in sc.get('symbols', []):
                sym_producer[sym] = sc['id']

        # Scan each subclaim's text for input placeholders
        added = 0
        for sc in subclaims:
            output_syms = set(sc.get('symbols', []))
            text_syms = [m.group(1) for m in ph_re.finditer(sc.get('text', ''))]
            for sym in text_syms:
                if sym in output_syms:
                    continue  # This is produced by itself, not an input dependency
                producer = sym_producer.get(sym)
                if producer and producer != sc['id']:
                    needed = (sc['id'], producer)  # [consumer, producer]
                    if needed not in dep_set:
                        # Check for reverse direction error
                        reverse = (producer, sc['id'])
                        if reverse in dep_set:
                            dep_set.discard(reverse)
                            logger.warning(f"Dependency fix: reversed {reverse[0]}->{reverse[1]}"
                                           f" to {needed[0]} depends on {needed[1]} (symbol {sym})")
                        else:
                            logger.info(f"Dependency fix: added {sc['id']} depends on {producer} (symbol {sym})")
                        dep_set.add(needed)
                        added += 1

        if added:
            logger.info(f"Dependency validation: fixed/added {added} edges")
        struct_result['dependencies'] = [list(d) for d in dep_set]
        return struct_result

    def _get_reasoner_evidence(self, evidence: List[Dict]) -> List[Dict]:
        """
        Decide which evidence form to pass to Reasoner.
        When USE_LOGIC_GRAPH=False, logic graph is empty, must force pass raw evidence;
        otherwise decide based on COMPLEX_REASONER_USE_EVIDENCE.
        """
        use_logic_graph = getattr(config, 'USE_LOGIC_GRAPH', True)
        use_evidence_cfg = getattr(config, 'COMPLEX_REASONER_USE_EVIDENCE', True)
        if use_evidence_cfg or not use_logic_graph:
            return evidence
        return [{
            "doc_id": "compressed",
            "text": getattr(
                config,
                'COMPLEX_REASONER_EVIDENCE_PLACEHOLDER',
                "Evidence has been compressed into the logical graph and graph edges above; use them as the evidence source."
            )
        }]

    def _get_gold_evidence_texts(self, claim_data: Dict) -> List[Dict]:
        """Extract gold evidence list from claim_data, raise ValueError if none found."""
        gold_evidence_texts = claim_data.get('gold_evidence_texts', [])
        if not gold_evidence_texts:
            raw_evidence_text = (claim_data.get('evidence') or '').strip()
            if raw_evidence_text:
                lines = [ln.strip() for ln in raw_evidence_text.split('\n') if ln.strip()]
                gold_evidence_texts = [
                    {"doc_id": f"gold_{i+1}", "text": ln}
                    for i, ln in enumerate(lines)
                ]
        if not gold_evidence_texts:
            uid = claim_data.get('uid', claim_data.get('id', 'unknown'))
            raise ValueError(
                f"Gold mode requires real gold evidence text, but none found for uid={uid}. "
                "Expected one of: gold_evidence_texts / evidence"
            )
        return gold_evidence_texts

    def _truncate_evidence(self, evidence: List[Dict]) -> List[Dict]:
        """Truncate evidence text length according to config to avoid overly long prompts."""
        max_len = getattr(config, 'EVIDENCE_TRUNCATE_LEN', None)
        if not max_len:
            return evidence

        truncated = []
        for ev in evidence:
            if not isinstance(ev, dict):
                truncated.append(ev)
                continue
            text = ev.get('text')
            if isinstance(text, str) and len(text) > max_len:
                new_ev = dict(ev)
                new_ev['text'] = text[:max_len]
                truncated.append(new_ev)
            else:
                truncated.append(ev)
        return truncated

    def _process_no_decomp(self, claim: str, evidence_num: int) -> Dict:
        """
        DAG_MODE='none': no decomposition, claim directly to Retriever→Grapher→Reasoner.
        """
        retriever_res = self.retriever.run(claim, evidence_num, direct_query=True)
        evidence = self._truncate_evidence(retriever_res.get('evidence', []))

        grapher_res = self.grapher.run(claim, claim, evidence, self.knowledge_base)
        logic_graph = grapher_res.get('mermaid', '')
        graph_edges = grapher_res.get('edges', [])

        reason_result = self.reasoner.run(
            subclaim=claim,
            logic_graph=logic_graph,
            evidence=self._get_reasoner_evidence(evidence),
            knowledge_base=self.knowledge_base,
            graph_edges=graph_edges
        )

        predicted_label = 'supports' if reason_result['verdict'] == 'SUPPORTED' else 'refutes'
        return {
            'evidence': evidence,
            'all_evidence': evidence,
            'logic_graph': logic_graph,
            'verdict': reason_result['verdict'],
            'reasoning': reason_result.get('reasoning', ''),
            'predicted_label': predicted_label,
            'retriever_usage': retriever_res.get('usage'),
            'grapher_usage': grapher_res.get('usage'),
            'reasoner_usage': reason_result.get('usage'),
        }

    def _process_flat_decomp(self, claim: str) -> Dict:
        """
        DAG_MODE='flat': Structurer decomposes (no symbols/dependencies) -> each subclaim
        independently goes through Retriever→Grapher→Reasoner. Subclaims are completely
        isolated, no knowledge base sharing.
        """
        struct_res = self.structurer.run(claim, flat=True)
        subclaims = struct_res.get('subclaims', [])

        subclaim_results = []
        for sc in subclaims:
            sc_text = sc.get('text', '')

            retriever_res = self.retriever.run(sc_text, config.COMPLEX_EVIDENCE_NUM, direct_query=True)
            evidence = self._truncate_evidence(retriever_res.get('evidence', []))

            # Each subclaim uses isolated empty knowledge base to ensure complete isolation
            isolated_kb = KnowledgeBase()
            grapher_res = self.grapher.run(claim, sc_text, evidence, isolated_kb)
            logic_graph = grapher_res.get('mermaid', '')
            graph_edges = grapher_res.get('edges', [])

            reason_result = self.reasoner.run(
                subclaim=sc_text,
                logic_graph=logic_graph,
                evidence=self._get_reasoner_evidence(evidence),
                knowledge_base=isolated_kb,
                graph_edges=graph_edges
            )

            sc_verdict = reason_result.get('verdict', 'SUPPORTED')
            subclaim_results.append({
                'subclaim_id': sc.get('id', ''),
                'original_text': sc_text,
                'rewritten_text': sc_text,
                'evidence': evidence,
                'logic_graph': logic_graph,
                'graph_edges': graph_edges,
                'verdict': sc_verdict,
                'reasoning': reason_result.get('reasoning', ''),
                'role': 'verdict_critical',
                'retriever_usage': retriever_res.get('usage'),
                'grapher_usage': grapher_res.get('usage'),
                'reasoner_usage': reason_result.get('usage'),
            })

            if sc_verdict == 'NOT_SUPPORTED':
                logger.info(f"Flat subclaim {sc.get('id', '')}: NOT_SUPPORTED, claim judged as refutes")
                break

        all_evidence = [e for sr in subclaim_results for e in sr.get('evidence', [])]
        predicted_label = self._aggregate_complex_verdict(subclaim_results)
        return {
            'subclaims': subclaims,
            'dependencies': [],
            'topological_order': [sc.get('id', '') for sc in subclaims],
            'subclaim_results': subclaim_results,
            'all_evidence': all_evidence,
            'evidence': all_evidence,
            'predicted_label': predicted_label,
            'structurer_usage': struct_res.get('usage'),
        }

    def _process_medium_lite(self, claim: str, evidence_num: int) -> Dict:
        """
        Medium complex-lite path:
        - Use Structurer for minimal decomposition (at most 2 subclaims)
        - Each subclaim retrieves separately (3~5), Reasoner judges directly based on evidence (no Grapher)
        - Share same knowledge_base, allowing symbol/intermediate values to pass between subclaims
        """
        struct_res = self.structurer.run(claim)
        struct_result = self._validate_and_fix_dependencies(struct_res.copy())

        subclaims = struct_result.get('subclaims', [])
        dependencies = struct_result.get('dependencies', [])

        # Lightweight: keep at most 2 subclaims
        if len(subclaims) > 2:
            keep_ids = {sc['id'] for sc in subclaims[:2]}
            subclaims = subclaims[:2]
            dependencies = [d for d in dependencies if len(d) >= 2 and d[0] in keep_ids and d[1] in keep_ids]

        lite_struct = {
            'subclaims': subclaims,
            'dependencies': dependencies
        }
        topological_order = self.structurer._build_dag(lite_struct)

        subclaim_results = []
        per_sub_evidence_num = min(config.MEDIUM_EVIDENCE_NUM, evidence_num)

        for sc_id in topological_order:
            sc = next((s for s in subclaims if s['id'] == sc_id), None)
            if sc is None:
                continue

            # Use Contextualizer to make subclaim independently retrievable, inject historical symbol values
            ctx_res = self.contextualizer.run(sc, self.knowledge_base)
            rewritten_sc = ctx_res.get('text', sc.get('text', ''))

            retriever_res = self.retriever.run(rewritten_sc, per_sub_evidence_num)
            evidence = retriever_res.get('evidence', [])
            evidence = self._truncate_evidence(evidence)

            reason_result = self.reasoner.run(
                subclaim=rewritten_sc,
                logic_graph="",  # medium-lite does not use grapher
                evidence=evidence,
                knowledge_base=self.knowledge_base,
                output_symbols=sc.get('symbols', [])
            )

            # Update knowledge base (ensure medium can also pass intermediate knowledge)
            for triple in reason_result.get('knowledge', []):
                self.knowledge_base.add(
                    subject=triple.get('subject', ''),
                    relation=triple.get('relation', ''),
                    obj=triple.get('object', ''),
                    source_subclaim=sc_id,
                    confidence=triple.get('confidence', 'medium')
                )

            resolved_symbols = self._apply_symbol_resolutions(sc, reason_result.get('symbol_resolutions', []), sc_id)
            self._log_missing_symbol_resolutions(sc, reason_result.get('symbol_resolutions', []), sc_id)
            self._collect_symbol_candidates(
                sc,
                reason_result.get('knowledge', []),
                sc_id,
                unresolved_only=(set(sc.get('symbols', [])) - resolved_symbols)
            )

            sc_role = self._classify_subclaim_role(sc)
            sc_verdict = reason_result.get('verdict', 'SUPPORTED')
            subclaim_results.append({
                'subclaim_id': sc_id,
                'original_text': sc.get('text', ''),
                'rewritten_text': rewritten_sc,
                'evidence': evidence,
                'logic_graph': '',
                'verdict': sc_verdict,
                'reasoning': reason_result.get('reasoning', ''),
                'role': sc_role,
                'symbol_resolutions': reason_result.get('symbol_resolutions', []),
                'symbol_map_snapshot': self.knowledge_base.get_all_symbols(),
                'extracted_knowledge': reason_result.get('knowledge', []),
                'contextualizer_usage': ctx_res.get('usage'),
                'retriever_usage': retriever_res.get('usage'),
                'reasoner_usage': reason_result.get('usage')
            })

            # Early stop: if any critical subclaim is NOT_SUPPORTED -> directly judge refutes and stop further verification
            if getattr(config, 'COMPLEX_EARLY_STOP_ON_REFUTE', False) and sc_role == 'verdict_critical' and sc_verdict == 'NOT_SUPPORTED':
                logger.info(f"Early stop triggered by {sc_id}: verdict_critical NOT_SUPPORTED (medium-lite)")
                break

        all_evidence = [e for sr in subclaim_results for e in sr.get('evidence', [])]

        # Medium-lite final decision: follow complex aggregation rule
        predicted_label = self._aggregate_complex_verdict(subclaim_results)
        final_verdict = 'SUPPORTED' if predicted_label == 'supports' else 'NOT_SUPPORTED'
        final_reasoning = ' | '.join(
            [f"{sr['subclaim_id']}:{sr.get('reasoning','')}" for sr in subclaim_results if sr.get('reasoning')]
        )[:1500]

        return {
            'subclaims': subclaims,
            'dependencies': dependencies,
            'topological_order': topological_order,
            'subclaim_results': subclaim_results,
            'all_evidence': all_evidence,
            'evidence': all_evidence,
            'logic_graph': '',
            'verdict': final_verdict,
            'reasoning': final_reasoning,
            'predicted_label': predicted_label,
            'structurer_usage': struct_res.get('usage')
        }

    def _process_complex(self, claim: str) -> Dict:
        """
        Complex path: decomposition + DAG + multi-hop reasoning
        """
        # Step 1: Structurer decomposition
        struct_res = self.structurer.run(claim)
        struct_result = struct_res.copy()

        # Step 1.5: Safety validate dependencies
        struct_result = self._validate_and_fix_dependencies(struct_result)
        # Rebuild topological order after validation
        topological_order = self.structurer._build_dag(struct_result)
        struct_result['topological_order'] = topological_order

        subclaims = struct_result['subclaims']
        topological_order = struct_result['topological_order']

        result = {
            'subclaims': subclaims,
            'dependencies': struct_result['dependencies'],
            'topological_order': topological_order,
            'subclaim_results': [],
            'structurer_usage': struct_res.get('usage')
        }

        # Step 2: Process each subclaim in topological order
        for sc_id in topological_order:
            # Find corresponding subclaim
            sc = next((s for s in subclaims if s['id'] == sc_id), None)
            if sc is None:
                logger.warning(f"Subclaim {sc_id} not found in subclaims list")
                continue

            logger.info(f"Processing subclaim {sc_id}: {sc['text']}")

            # Contextualizer: rewrite subclaim
            ctx_res = self.contextualizer.run(sc, self.knowledge_base)
            rewritten_sc = ctx_res.get('text', '')

            # Retriever: retrieve evidence
            retriever_res = self.retriever.run(rewritten_sc, config.COMPLEX_EVIDENCE_NUM)
            evidence = retriever_res.get('evidence', [])
            evidence = self._truncate_evidence(evidence)

            # Grapher: build logic graph
            grapher_res = self.grapher.run(claim, rewritten_sc, evidence, self.knowledge_base)
            logic_graph = grapher_res.get('mermaid', '')
            graph_edges = grapher_res.get('edges', [])

            # Reasoner: reasoning and judgment
            reason_result = self.reasoner.run(
                subclaim=rewritten_sc,
                logic_graph=logic_graph,
                evidence=self._get_reasoner_evidence(evidence),
                knowledge_base=self.knowledge_base,
                output_symbols=sc.get('symbols', []),
                graph_edges=graph_edges
            )

            # Update knowledge base
            for triple in reason_result.get('knowledge', []):
                self.knowledge_base.add(
                    subject=triple.get('subject', ''),
                    relation=triple.get('relation', ''),
                    obj=triple.get('object', ''),
                    source_subclaim=sc_id,
                    confidence=triple.get('confidence', 'medium')
                )

            # Prioritize using Reasoner's explicit symbol resolution results
            resolved_symbols = self._apply_symbol_resolutions(sc, reason_result.get('symbol_resolutions', []), sc_id)
            self._log_missing_symbol_resolutions(sc, reason_result.get('symbol_resolutions', []), sc_id)
            # Fallback: only collect candidates for unresolved output symbols
            self._collect_symbol_candidates(sc, reason_result.get('knowledge', []), sc_id, unresolved_only=(set(sc.get('symbols', [])) - resolved_symbols))

            # Record subclaim result
            sc_role = self._classify_subclaim_role(sc)
            sc_verdict = reason_result.get('verdict', 'SUPPORTED')
            sc_result = {
                'subclaim_id': sc_id,
                'original_text': sc['text'],
                'rewritten_text': rewritten_sc,
                'evidence': evidence,
                'logic_graph': logic_graph,
                'graph_edges': graph_edges,
                'verdict': sc_verdict,
                'reasoning': reason_result.get('reasoning', ''),
                'role': sc_role,
                'symbol_resolutions': reason_result.get('symbol_resolutions', []),
                'symbol_map_snapshot': self.knowledge_base.get_all_symbols(),
                'extracted_knowledge': reason_result.get('knowledge', []),
                'contextualizer_usage': ctx_res.get('usage'),
                'retriever_usage': retriever_res.get('usage'),
                'grapher_usage': grapher_res.get('usage'),
                'reasoner_usage': reason_result.get('usage')
            }
            result['subclaim_results'].append(sc_result)

            # Early stop: if any critical subclaim is NOT_SUPPORTED -> directly judge refutes and stop further verification
            if getattr(config, 'COMPLEX_EARLY_STOP_ON_REFUTE', False) and sc_role == 'verdict_critical' and sc_verdict == 'NOT_SUPPORTED':
                logger.info(f"Early stop triggered by {sc_id}: verdict_critical NOT_SUPPORTED")
                break

        # Aggregate judgment: unified judgment after processing (or early stopping)
        all_evidence = [e for sr in result['subclaim_results'] for e in sr.get('evidence', [])]
        result['all_evidence'] = all_evidence

        # Direction consistency check: exclude sub-conclusions clearly opposite to main claim direction
        filtered_results = []
        dropped = []
        for sr in result['subclaim_results']:
            if sr.get('role', 'verdict_critical') != 'verdict_critical':
                filtered_results.append(sr)
                continue
            if self._claims_direction_match(claim, sr.get('rewritten_text', '') or sr.get('original_text', '')):
                filtered_results.append(sr)
            else:
                dropped.append(sr.get('subclaim_id'))

        if dropped:
            logger.warning(f"Direction mismatch: dropped critical subclaims {dropped} from aggregation")

        result['predicted_label'] = self._aggregate_complex_verdict(filtered_results)

        return result

    def _apply_symbol_resolutions(self, subclaim: Dict, symbol_resolutions: List[Dict], sc_id: str) -> Set[str]:
        """
        Apply Reasoner's explicit symbol -> candidates mapping.
        Returns the set of symbols successfully written with candidates in this round.
        """
        symbols = set(subclaim.get('symbols', []))
        if not symbols or not symbol_resolutions:
            return set()

        sc_text = subclaim.get('text', '')
        ph_re = re.compile(r'\[(?:([^\]]*?)\s+)?([A-Z][A-Z0-9]*)\]')
        sym_desc: Dict[str, str] = {}
        for m in ph_re.finditer(sc_text):
            desc_part, sym = m.group(1), m.group(2)
            if desc_part and sym in symbols:
                sym_desc[sym] = desc_part.strip().lower()

        applied = 0
        resolved_syms: Set[str] = set()
        for item in symbol_resolutions:
            if not isinstance(item, dict):
                continue
            sym = str(item.get('symbol', '')).strip()
            if sym not in symbols:
                continue
            cands = item.get('candidates', [])
            if not isinstance(cands, list):
                cands = [cands]
            desc = sym_desc.get(sym, '')
            wrote_this_symbol = False
            for c in cands:
                v = str(c).strip()
                if v:
                    self.knowledge_base.set_symbol(sym, v, desc=desc, source=sc_id)
                    applied += 1
                    wrote_this_symbol = True
            if wrote_this_symbol:
                resolved_syms.add(sym)

        if applied:
            logger.info(f"Applied {applied} explicit symbol candidates from Reasoner for {sc_id}")
        return resolved_syms

    def _log_missing_symbol_resolutions(self, subclaim: Dict, symbol_resolutions: List[Dict], sc_id: str):
        """
        Diagnostic: if subclaim declares output symbols but Reasoner didn't return corresponding resolution,
        log a warning.
        """
        symbols = set(subclaim.get('symbols', []))
        if not symbols:
            return
        returned = set()
        for item in symbol_resolutions or []:
            if isinstance(item, dict):
                s = str(item.get('symbol', '')).strip()
                if s:
                    returned.add(s)
        missing = sorted(list(symbols - returned))
        if missing:
            logger.warning(f"Missing explicit symbol_resolutions for {sc_id}: {missing}")

    def _collect_symbol_candidates(self, subclaim: Dict, knowledge_triples: List[Dict], sc_id: str, unresolved_only: Set[str] = None):
        """
        Collect candidate entity values for output symbols from Reasoner-returned knowledge triples (fallback path).
        Only execute fallback for symbols in unresolved_only to avoid polluting explicitly resolved symbols.
        """
        symbols = subclaim.get('symbols', [])
        if unresolved_only is not None:
            symbols = [s for s in symbols if s in unresolved_only]
        if not symbols or not knowledge_triples:
            return

        sc_text = subclaim.get('text', '')

        # Parse symbol descriptors, e.g., [director D1] -> D1: "director"
        ph_re = re.compile(r'\[(?:([^\]]*?)\s+)?([A-Z][A-Z0-9]*)\]')
        sym_desc: Dict[str, str] = {}
        for m in ph_re.finditer(sc_text):
            desc_part, sym = m.group(1), m.group(2)
            if desc_part and sym in symbols:
                sym_desc[sym] = desc_part.strip().lower()

        # Exclude non-entity values
        skip_values = {'unverified', 'confirmed', 'unknown', 'n/a', 'none', 'true', 'false',
                       'yes', 'no', 'supported', 'not_supported', 'not supported'}

        def _is_real_entity(val: str) -> bool:
            v = val.strip().lower()
            if not v or len(v) <= 1:
                return False
            if v in skip_values:
                return False
            # Placeholder format "[person A]"
            if re.match(r'\[.*\]', val.strip()):
                return False
            return True

        # Collect all entity values from triples (add type protection to avoid strip errors on list/dict)
        all_entities: List[str] = []
        for tri in knowledge_triples:
            # Only harvest "answer entity" style objects, reduce subject sprawl pollution
            raw_val = tri.get('object')
            if raw_val is None:
                continue

            # list/tuple: concatenate to string; dict: extract text/name/value if possible; other types convert to string
            if isinstance(raw_val, (list, tuple)):
                val = ' '.join(str(x) for x in raw_val if x is not None).strip()
            elif isinstance(raw_val, dict):
                val = str(raw_val.get('text') or raw_val.get('name') or raw_val.get('value') or '').strip()
            else:
                val = str(raw_val).strip()

            if val and _is_real_entity(val) and val.lower() not in [e.lower() for e in all_entities]:
                all_entities.append(val)

        # Write candidates for each output symbol (with lightweight type filtering)
        for sym in symbols:
            desc = sym_desc.get(sym, '')
            desc_l = desc.lower()

            def _type_match(v: str) -> bool:
                t = v.strip()
                tl = t.lower()
                if not t:
                    return False
                # Numeric placeholders (N1/N2...) only accept digits/approximate numbers
                if desc_l in {'number', 'count', 'amount'} or sym.startswith('N'):
                    return bool(re.search(r'\d', t))
                # Year/date types
                if desc_l in {'year', 'date', 'time'} or sym.startswith('Y'):
                    return bool(re.search(r'\d{4}|\d{1,2}\s+[A-Za-z]+|[A-Za-z]+\s+\d{1,2},?\s*\d{4}', t))
                # Person types
                if any(k in desc_l for k in {'person', 'author', 'director', 'actor', 'host', 'journalist', 'philosopher', 'winner', 'solicitor'}) or sym.startswith(('P', 'A', 'D', 'H', 'S')):
                    bad_person_markers = ['family', 'genus', 'species', 'city', 'country', 'organisation', 'organization', 'company']
                    if any(m in tl for m in bad_person_markers):
                        return False
                    return bool(re.search(r'[A-Za-z]', t))
                # Tree/plant types: exclude higher-level taxonomy terms, prefer entity names
                if any(k in desc_l for k in {'tree', 'plant'}) or sym.startswith(('T',)):
                    bad_taxonomy = ['family', 'cupressaceae', 'fabaceae']
                    if any(m in tl for m in bad_taxonomy):
                        return False
                    return True
                # Country/city types: avoid obvious person names (simple heuristic)
                if desc_l in {'country', 'city', 'location', 'place'} or sym.startswith(('C', 'L')):
                    return not bool(re.search(r'\b(born|mr\.?|mrs\.?|dr\.?|sir)\b', tl))
                return True

            filtered = [e for e in all_entities if _type_match(e)]
            # Fallback: if filtered is empty, keep original candidates (avoid over-filtering)
            candidates = filtered if filtered else all_entities

            for entity in candidates:
                self.knowledge_base.set_symbol(sym, entity, desc=desc, source=sc_id)

            vals = self.knowledge_base.get_symbol_values(sym)
            logger.info(f"Symbol candidates (fallback): [{desc} {sym}] -> {vals} (from {sc_id})")

    def _classify_subclaim_role(self, subclaim: Dict) -> str:
        """
        Subclaim role classification:
        - resolve_only: mainly for resolving symbols/querying intermediate values, not directly participating in global aggregation
        - verdict_critical: directly participating in global label aggregation
        """
        text = (subclaim.get('text') or '').lower()
        outputs = subclaim.get('symbols', []) or []

        if outputs:
            # Subclaims with output symbols are typically query/resolution tasks
            return 'resolve_only'

        # Obvious comparative/negation/final judgment semantics viewed as critical judgment
        critical_markers = [
            ' not ', ' no ', ' greater than ', ' less than ', ' equal', ' both ',
            ' either ', ' neither ', ' same as ', ' is a ', ' is an ', ' was ', ' were '
        ]
        if any(m in f" {text} " for m in critical_markers):
            return 'verdict_critical'

        return 'verdict_critical'

    def _aggregate_complex_verdict(self, subclaim_results: List[Dict]) -> str:
        """Aggregate subclaim judgments: only verdict_critical participates; any NOT_SUPPORTED -> refutes"""
        if not subclaim_results:
            return 'supports'

        critical = [sr for sr in subclaim_results if sr.get('role', 'verdict_critical') == 'verdict_critical']
        if not critical:
            # Fallback: if all marked as resolve_only, fall back to full set
            critical = subclaim_results

        for sr in critical:
            if sr.get('verdict') == 'NOT_SUPPORTED':
                return 'refutes'
        return 'supports'

    @staticmethod
    def _claims_direction_match(parent_claim: str, subclaim_text: str) -> bool:
        """
        Simple direction consistency check: detect if sub-conclusion reverses the parent claim's
        affirmative/negative direction. Rule: if parent and subclaim show obvious negation conflict semantically,
        view as direction mismatch. Only lightweight rules to avoid false positives.
        """
        def _has_negation(text: str) -> bool:
            t = f" {text.lower()} "
            neg_markers = [
                " not ", " no ", " never ", " none ", " neither ", " without ",
                " cannot ", " can't ", " doesn't ", " does not ", " isn't ", " is not ",
                " wasn't ", " was not ", " weren't ", " were not ", " fail to ", " failed to "
            ]
            return any(m in t for m in neg_markers)

        parent_neg = _has_negation(parent_claim)
        sub_neg = _has_negation(subclaim_text)
        # If negation polarity differs, direction is inconsistent
        return parent_neg == sub_neg

    def _process_no_decomp_gold(self, claim: str, claim_data: Dict) -> Dict:
        """
        DAG_MODE='none' Gold mode: claim + gold evidence -> Grapher -> Reasoner.
        """
        gold_evidence_texts = self._get_gold_evidence_texts(claim_data)
        evidence = self._truncate_evidence(gold_evidence_texts)

        grapher_res = self.grapher.run(claim, claim, evidence, self.knowledge_base)
        logic_graph = grapher_res.get('mermaid', '')
        graph_edges = grapher_res.get('edges', [])

        reason_result = self.reasoner.run(
            subclaim=claim,
            logic_graph=logic_graph,
            evidence=evidence,
            knowledge_base=self.knowledge_base,
            graph_edges=graph_edges
        )

        predicted_label = 'supports' if reason_result['verdict'] == 'SUPPORTED' else 'refutes'
        return {
            'gold_evidence': gold_evidence_texts,
            'all_evidence': gold_evidence_texts,
            'logic_graph': logic_graph,
            'verdict': reason_result['verdict'],
            'reasoning': reason_result.get('reasoning', ''),
            'predicted_label': predicted_label,
            'grapher_usage': grapher_res.get('usage'),
            'reasoner_usage': reason_result.get('usage'),
        }

    def _process_flat_decomp_gold(self, claim: str, claim_data: Dict) -> Dict:
        """
        DAG_MODE='flat' Gold mode: flat Structurer -> each subclaim independently uses gold evidence
        through Grapher->Reasoner.
        """
        gold_evidence_texts = self._get_gold_evidence_texts(claim_data)
        evidence = self._truncate_evidence(gold_evidence_texts)

        struct_res = self.structurer.run(claim, flat=True)
        subclaims = struct_res.get('subclaims', [])

        subclaim_results = []
        for sc in subclaims:
            sc_text = sc.get('text', '')

            isolated_kb = KnowledgeBase()
            grapher_res = self.grapher.run(claim, sc_text, evidence, isolated_kb)
            logic_graph = grapher_res.get('mermaid', '')
            graph_edges = grapher_res.get('edges', [])

            reason_result = self.reasoner.run(
                subclaim=sc_text,
                logic_graph=logic_graph,
                evidence=evidence,
                knowledge_base=isolated_kb,
                graph_edges=graph_edges
            )

            sc_verdict = reason_result.get('verdict', 'SUPPORTED')
            subclaim_results.append({
                'subclaim_id': sc.get('id', ''),
                'original_text': sc_text,
                'rewritten_text': sc_text,
                'evidence': evidence,
                'logic_graph': logic_graph,
                'graph_edges': graph_edges,
                'verdict': sc_verdict,
                'reasoning': reason_result.get('reasoning', ''),
                'role': 'verdict_critical',
                'grapher_usage': grapher_res.get('usage'),
                'reasoner_usage': reason_result.get('usage'),
            })

            if getattr(config, 'COMPLEX_EARLY_STOP_ON_REFUTE', False) and sc_verdict == 'NOT_SUPPORTED':
                logger.info(f"Early stop triggered by flat gold subclaim {sc.get('id', '')}: NOT_SUPPORTED")
                break

        predicted_label = self._aggregate_complex_verdict(subclaim_results)
        return {
            'subclaims': subclaims,
            'dependencies': [],
            'topological_order': [sc.get('id', '') for sc in subclaims],
            'subclaim_results': subclaim_results,
            'gold_evidence': gold_evidence_texts,
            'all_evidence': gold_evidence_texts,
            'predicted_label': predicted_label,
            'structurer_usage': struct_res.get('usage'),
        }

    def _process_complex_gold(self, claim: str, claim_data: Dict) -> Dict:
        """
        DAG_MODE='dag' Gold mode: use gold evidence through full complex pipeline
        """
        gold_evidence_texts = self._get_gold_evidence_texts(claim_data)

        # Step 1: Structurer decomposition
        struct_res = self.structurer.run(claim)
        struct_result = struct_res.copy()

        # Step 1.5: Safety validate dependencies
        struct_result = self._validate_and_fix_dependencies(struct_result)
        topological_order = self.structurer._build_dag(struct_result)
        struct_result['topological_order'] = topological_order

        subclaims = struct_result['subclaims']
        topological_order = struct_result['topological_order']

        result = {
            'subclaims': subclaims,
            'dependencies': struct_result['dependencies'],
            'topological_order': topological_order,
            'subclaim_results': [],
            'gold_evidence': gold_evidence_texts,
            'structurer_usage': struct_res.get('usage')
        }

        # Step 2: Process each subclaim in topological order
        for sc_id in topological_order:
            sc = next((s for s in subclaims if s['id'] == sc_id), None)
            if sc is None:
                continue

            logger.info(f"Processing subclaim {sc_id} (gold mode): {sc['text']}")

            # Contextualizer: rewrite subclaim
            ctx_res = self.contextualizer.run(sc, self.knowledge_base)
            rewritten_sc = ctx_res.get('text', '')

            # Use gold evidence
            evidence = gold_evidence_texts
            evidence = self._truncate_evidence(evidence)

            # Grapher: build logic graph
            grapher_res = self.grapher.run(claim, rewritten_sc, evidence, self.knowledge_base)
            logic_graph = grapher_res.get('mermaid', '')
            graph_edges = grapher_res.get('edges', [])

            # Reasoner: reasoning and judgment
            reason_result = self.reasoner.run(
                subclaim=rewritten_sc,
                logic_graph=logic_graph,
                evidence=evidence,
                knowledge_base=self.knowledge_base,
                output_symbols=sc.get('symbols', []),
                graph_edges=graph_edges
            )

            # Update knowledge base
            for triple in reason_result.get('knowledge', []):
                self.knowledge_base.add(
                    subject=triple.get('subject', ''),
                    relation=triple.get('relation', ''),
                    obj=triple.get('object', ''),
                    source_subclaim=sc_id,
                    confidence=triple.get('confidence', 'medium')
                )

            # Prioritize using Reasoner's explicit symbol resolution results
            resolved_symbols = self._apply_symbol_resolutions(sc, reason_result.get('symbol_resolutions', []), sc_id)
            self._log_missing_symbol_resolutions(sc, reason_result.get('symbol_resolutions', []), sc_id)
            # Fallback: only collect candidates for unresolved output symbols
            self._collect_symbol_candidates(sc, reason_result.get('knowledge', []), sc_id, unresolved_only=(set(sc.get('symbols', [])) - resolved_symbols))

            # Record subclaim result
            sc_role = self._classify_subclaim_role(sc)
            sc_verdict = reason_result.get('verdict', 'SUPPORTED')
            sc_result = {
                'subclaim_id': sc_id,
                'original_text': sc['text'],
                'rewritten_text': rewritten_sc,
                'evidence': evidence,
                'logic_graph': logic_graph,
                'graph_edges': graph_edges,
                'verdict': sc_verdict,
                'reasoning': reason_result.get('reasoning', ''),
                'role': sc_role,
                'symbol_resolutions': reason_result.get('symbol_resolutions', []),
                'symbol_map_snapshot': self.knowledge_base.get_all_symbols(),
                'extracted_knowledge': reason_result.get('knowledge', []),
                'contextualizer_usage': ctx_res.get('usage'),
                'grapher_usage': grapher_res.get('usage'),
                'reasoner_usage': reason_result.get('usage')
            }
            result['subclaim_results'].append(sc_result)

            # Early stop: if any critical subclaim is NOT_SUPPORTED -> directly judge refutes and stop further verification
            if getattr(config, 'COMPLEX_EARLY_STOP_ON_REFUTE', False) and sc_role == 'verdict_critical' and sc_verdict == 'NOT_SUPPORTED':
                logger.info(f"Early stop triggered by {sc_id}: verdict_critical NOT_SUPPORTED (gold mode)")
                break

        # Summarize gold evidence (for unified display and subsequent analysis)
        all_evidence = [e for sr in result['subclaim_results'] for e in sr.get('evidence', [])]
        result['all_evidence'] = all_evidence

        # Aggregate judgment
        result['predicted_label'] = self._aggregate_complex_verdict(result['subclaim_results'])

        return result
