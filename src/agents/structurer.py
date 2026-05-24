"""
Structurer: decomposes complex claims into sub-claims and constructs a DAG
"""
import json
import logging
from typing import Dict, List, Tuple
import networkx as nx
import os
import sys

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from llm_client import get_llm_client
import config

logger = logging.getLogger(__name__)


class Structurer:
    """
    Structurer is responsible for decomposing complex claims into multiple sub-claims and constructing a dependency DAG
    """
    
    def __init__(self):
        self.llm_client = get_llm_client()
        
    def run(self, claim: str, flat: bool = False) -> Dict:
        """
        Decompose a claim and construct a DAG.

        Args:
            claim: Original claim text

        Returns:
            {
                "subclaims": [
                    {"id": "C1", "text": "...", "symbols": ["P", "V"]},
                    ...
                ],
                "dependencies": [["C3", "C1"], ["C3", "C2"]],  # C3 depends on C1 and C2
                "topological_order": ["C1", "C2", "C3", ...],
                "usage": Dict
            }
        """
        prompt = self._build_flat_prompt(claim) if flat else self._build_prompt(claim)
        
        llm_response = self.llm_client.call_llm(
            messages=[{"role": "user", "content": prompt}],
            agent_name="Structurer",
            max_tokens=config.STRUCTURER_MAX_TOKENS,
            temperature=0.0,
            json_mode=True
        )
        
        # Parse LLM output
        result = self._parse_flat_response(llm_response['content']) if flat else self._parse_response(llm_response['content'])
        result['usage'] = llm_response['usage']

        # Construct DAG and compute topological order (flat mode has no dependencies, return sequential order)
        if flat:
            topological_order = [sc['id'] for sc in result['subclaims']]
        else:
            topological_order = self._build_dag(result)
        result['topological_order'] = topological_order

        logger.info(f"Structurer decomposed claim into {len(result['subclaims'])} subclaims with topological order: {topological_order}")
        
        return result
    
    def _build_prompt(self, claim: str) -> str:
        """
        Build few-shot prompt for claim decomposition.
        Sub-claims must be self-contained declarative statements that can be independently retrieved and verified.
        Avoid imperative styles like "Identify...".
        Dependencies are expressed using "earlier -> later" arrow format to clearly indicate processing order.
        """
        prompt = """You are a claim decomposer. Your task is to break down a complex claim into simpler sub-claims and identify their processing order.

Instructions:
1. Decompose the claim into multiple atomic sub-claims, each verifiable independently once its dependencies are resolved.
2. Each sub-claim must be a **self-contained, declarative statement** (not a command like "Identify..."). It must retain all entity names and sufficient context from the original claim so it can be independently retrieved and verified.
3. Direction consistency is mandatory: sub-claims must preserve the original claim's assertion direction (no polarity flips). Never rewrite a positive assertion as a negative one or vice versa; avoid introducing negation that contradicts the parent claim.
4. Assign each sub-claim an ID (C1, C2, C3, ...).
5. For sub-claims that need to discover an unknown entity (e.g., who directed a film, what university someone attended), use symbolic placeholders like [director D1], [university U1] and list the symbol in "symbols". The "symbols" field means this sub-claim will **discover and output** these values.
6. If a sub-claim **consumes** a symbol produced by another sub-claim, reference it with the same placeholder (e.g., [D1]).
7. Define the processing order using arrows: "A -> B" means A must be processed FIRST and B processed AFTER, because B needs information from A. Think: which sub-claim produces the symbol, and which consumes it? The producer goes on the left.
8. Output in JSON format with keys: "subclaims" (list of objects with "id", "text", "symbols") and "order" (list of "A -> B" strings).

Example 1:
Claim: "The director of Inception also directed Interstellar."
Output:
```json
{{
  "subclaims": [
    {{"id": "C1", "text": "Inception was directed by [director D1]", "symbols": ["D1"]}},
    {{"id": "C2", "text": "[D1] also directed Interstellar", "symbols": []}}
  ],
  "order": ["C1 -> C2"]
}}
```
Explanation: C1 discovers D1, C2 needs D1, so C1 must run before C2.

Example 2:
Claim: "Barack Obama's alma mater has more Nobel Prize laureates than the university where Angela Merkel earned her doctorate."
Output:
```json
{{
  "subclaims": [
    {{"id": "C1", "text": "Barack Obama attended [university U1] as his alma mater", "symbols": ["U1"]}},
    {{"id": "C2", "text": "[U1] has [number N1] Nobel Prize laureates", "symbols": ["N1"]}},
    {{"id": "C3", "text": "Angela Merkel earned her doctorate at [university U2]", "symbols": ["U2"]}},
    {{"id": "C4", "text": "[U2] has [number N2] Nobel Prize laureates", "symbols": ["N2"]}},
    {{"id": "C5", "text": "[N1] is greater than [N2]", "symbols": []}}
  ],
  "order": ["C1 -> C2", "C2 -> C5", "C3 -> C4", "C4 -> C5"]
}}
```

Example 3:
Claim: "The host of Way Too Early frequently serves as fill-in anchor on Today for a tv journalist that hosted PM Magazine from 1980-86."
Output:
```json
{{
  "subclaims": [
    {{"id": "C1", "text": "[person H] is the host of the news program Way Too Early", "symbols": ["H"]}},
    {{"id": "C2", "text": "[journalist J] was the host of PM Magazine from 1980-86", "symbols": ["J"]}},
    {{"id": "C3", "text": "[H] frequently serves as fill-in anchor on Today for [J]", "symbols": []}}
  ],
  "order": ["C1 -> C3", "C2 -> C3"]
}}
```
Explanation: C1 discovers H, C2 discovers J, C3 consumes both. C1 and C2 can run in parallel.

Now decompose the following claim:

Claim: "{claim}"

Output:"""
        
        return prompt.format(claim=claim)
    
    def _build_flat_prompt(self, claim: str) -> str:
        """
        Flat mode prompt: self-contained decomposition with no symbols or dependencies.
        Each sub-claim must contain complete entity names without pronouns or indirect references to ensure independent retrievability.
        """
        prompt = """You are an expert verifier. Decompose the claim into a series of sub-claims that each need to be verified. Cover all information in the original claim. Do not lose any facts.
Assign each sub-claim an ID (C1, C2, ...).
Output in JSON format: {{"subclaims": [{{"id": "C1", "text": "..."}}, ...]}}

Example 1:
Claim: "The director of Inception also directed Interstellar."
Output:
```json
{{"subclaims": [
  {{"id": "C1", "text": "Inception was directed by a certain director"}},
  {{"id": "C2", "text": "The director of Inception also directed Interstellar"}}
]}}
```

Example 2:
Claim: "Barack Obama's alma mater has more Nobel Prize laureates than the university where Angela Merkel earned her doctorate."
Output:
```json
{{"subclaims": [
  {{"id": "C1", "text": "Barack Obama attended a certain university as his alma mater"}},
  {{"id": "C2", "text": "Barack Obama's alma mater has a certain number of Nobel Prize laureates"}},
  {{"id": "C3", "text": "Angela Merkel earned her doctorate at a certain university"}},
  {{"id": "C4", "text": "The university where Angela Merkel earned her doctorate has a certain number of Nobel Prize laureates"}},
  {{"id": "C5", "text": "Barack Obama's alma mater has more Nobel Prize laureates than the university where Angela Merkel earned her doctorate"}}
]}}
```

Example 3:
Claim: "The host of Way Too Early frequently serves as fill-in anchor on Today for a tv journalist that hosted PM Magazine from 1980-86."
Output:
```json
{{"subclaims": [
  {{"id": "C1", "text": "Way Too Early has a certain host"}},
  {{"id": "C2", "text": "A certain tv journalist hosted PM Magazine from 1980-86"}},
  {{"id": "C3", "text": "The host of Way Too Early frequently serves as fill-in anchor on Today for the tv journalist that hosted PM Magazine from 1980-86"}}
]}}
```

Now decompose the following claim:

Claim: "{claim}"

Output:"""
        return prompt.format(claim=claim)

    def _parse_flat_response(self, response: str) -> Dict:
        """
        Parse LLM response in flat mode.
        Only requires the subclaims field; each sub-claim has no symbols and no dependencies.
        """
        try:
            response = response.strip()
            if "```json" in response:
                start = response.find("```json") + 7
                end = response.find("```", start)
                response = response[start:end].strip()
            elif "```" in response:
                start = response.find("```") + 3
                end = response.find("```", start)
                response = response[start:end].strip()

            result = json.loads(response)
            if 'subclaims' not in result:
                raise ValueError("Missing 'subclaims' field")

            # Ensure each sub-claim has id and text, with symbols as empty list
            for sc in result['subclaims']:
                sc.setdefault('symbols', [])

            result['dependencies'] = []
            return result

        except Exception as e:
            logger.error(f"Failed to parse flat Structurer response: {e}. Response: {response}")
            return {
                'subclaims': [{'id': 'C1', 'text': 'Verify the entire claim', 'symbols': []}],
                'dependencies': []
            }

    def _parse_response(self, response: str) -> Dict:
        """
        Parse LLM response.
        Supports two dependency formats:
          - New format "order": ["C1 -> C2", ...]  (earlier -> later)
          - Old format "dependencies": [["C2", "C1"], ...]  (dependent depends on dependency)
        Both are unified into internal format dependencies = [[dependent, dependency], ...]
        """
        try:
            response = response.strip()

            # Extract JSON
            if "```json" in response:
                start = response.find("```json") + 7
                end = response.find("```", start)
                response = response[start:end].strip()
            elif "```" in response:
                start = response.find("```") + 3
                end = response.find("```", start)
                response = response[start:end].strip()

            result = json.loads(response)

            # Validate required fields
            if 'subclaims' not in result:
                raise ValueError("Missing 'subclaims' field")

            # Parse dependencies
            import re
            if 'order' in result:
                # New format: "C1 -> C2" means C1 is processed first, C2 later (C2 depends on C1)
                deps = []
                for arrow in result['order']:
                    m = re.match(r'(C\d+)\s*->\s*(C\d+)', arrow.strip())
                    if m:
                        first, later = m.group(1), m.group(2)
                        deps.append([later, first])  # [dependent, dependency]
                    else:
                        logger.warning(f"Cannot parse order arrow: {arrow}")
                result['dependencies'] = deps
            elif 'dependencies' not in result:
                result['dependencies'] = []
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to parse Structurer response: {e}. Response: {response}")
            return {
                'subclaims': [
                    {'id': 'C1', 'text': 'Verify the entire claim', 'symbols': []}
                ],
                'dependencies': []
            }
    
    def _build_dag(self, decomposition: Dict) -> List[str]:
        """
        Construct a DAG and return its topological sort.

        Args:
            decomposition: Dictionary containing subclaims and dependencies

        Returns:
            List of sub-claim IDs in topological order
        """
        subclaims = decomposition['subclaims']
        dependencies = decomposition['dependencies']

        # Construct directed graph
        G = nx.DiGraph()

        # Add all nodes
        for sc in subclaims:
            G.add_node(sc['id'])

        # Add edges: [A, B] means A depends on B, i.e., B -> A
        for dep in dependencies:
            if len(dep) >= 2:
                dependent, dependency = dep[0], dep[1]
                G.add_edge(dependency, dependent)

        # Check for cycles
        if not nx.is_directed_acyclic_graph(G):
            logger.warning("Dependency graph contains cycle, falling back to sequential order")
            return [sc['id'] for sc in subclaims]

        # Topological sort
        try:
            topo_order = list(nx.topological_sort(G))
            return topo_order
        except nx.NetworkXError as e:
            logger.error(f"Topological sort failed: {e}, falling back to sequential order")
            return [sc['id'] for sc in subclaims]
