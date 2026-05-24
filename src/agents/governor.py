"""
Governor controller: evaluates claim complexity
"""
import json
import logging
from typing import Dict
import os
import sys

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from llm_client import get_llm_client
import config

logger = logging.getLogger(__name__)


class Governor:
    """
    Governor is responsible for determining the complexity of claims to decide which verification strategy to use
    """
    
    def __init__(self):
        self.llm_client = get_llm_client()
        
    def run(self, claim: str) -> Dict:
        """
        Determine the complexity of a claim.

        Args:
            claim: Claim text

        Returns:
            {
                "complexity": "brief" | "medium" | "complex",
                "evidence_num": int,
                "reasoning": str,
                "usage": Dict
            }
        """
        prompt = self._build_prompt(claim)

        total_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
        for attempt in range(2):
            llm_response = self.llm_client.call_llm(
                messages=[{"role": "user", "content": prompt}],
                agent_name="Governor",
                max_tokens=config.GOVERNOR_MAX_TOKENS,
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
                logger.info(f"Governor judged claim as '{result['complexity']}' with {result['evidence_num']} evidence needed")
                return result

            logger.warning(f"Governor JSON parse failed (attempt {attempt+1}), retrying...")

        logger.error("Governor parse failed after 2 attempts, defaulting to COMPLEX")
        return {
            'complexity': 'complex',
            'evidence_num': config.COMPLEX_EVIDENCE_NUM,
            'reasoning': 'Parsing failed after 2 attempts, defaulting to complex',
            'usage': total_usage
        }
    
    def _build_prompt(self, claim: str) -> str:
        """
        Build few-shot prompt for complexity classification
        """
        prompt = """You are a claim complexity classifier. Your task is to determine whether a claim is BRIEF, MEDIUM, or COMPLEX, and estimate how many pieces of evidence are needed for verification.

Definitions:
- BRIEF: The claim can be verified using the model's internal knowledge without retrieving external evidence. Usually simple factual statements about well-known facts.
- MEDIUM: The claim requires a moderate amount of external evidence (around {medium_num} documents) for verification. Usually involves 2-3 related facts that need simple reasoning.
- COMPLEX: The claim requires substantial evidence and multi-hop reasoning. It typically involves multiple sub-claims with dependencies, requiring {complex_num}+ documents and complex logical inference.

Conservative Strategy: When uncertain between two complexity levels, always choose the HIGHER complexity level to ensure thorough verification.

Examples:

Example 1:
Claim: "Paris is the capital of France."
Analysis: This is a simple, well-known fact that the model knows.
Complexity: BRIEF
Evidence needed: 0

Example 2:
Claim: "The Eiffel Tower was completed in 1889."
Analysis: This requires checking a specific historical date.
Complexity: BRIEF
Evidence needed: 0

Example 3:
Claim: "The director of Inception also directed Interstellar and both films featured Matthew McConaughey."
Analysis: Requires verifying the director of two films and checking if an actor appeared in both. Involves 2-3 separate facts but straightforward verification.
Complexity: MEDIUM
Evidence needed: {medium_num}

Example 4:
Claim: "Barack Obama's alma mater has more Nobel Prize laureates than the university where Angela Merkel earned her doctorate."
Analysis: This requires: (1) identifying Obama's alma mater, (2) identifying Merkel's doctorate university, (3) counting Nobel laureates for each, (4) comparing the numbers. Multiple dependencies and multi-hop reasoning.
Complexity: COMPLEX
Evidence needed: {complex_num}

Example 5:
Claim: "The actor who played Iron Man in the MCU was born in the same decade as the actor who played Captain America."
Analysis: Requires: (1) identifying the Iron Man actor, (2) finding his birth year, (3) identifying the Captain America actor, (4) finding his birth year, (5) comparing decades. Multi-hop with dependencies.
Complexity: COMPLEX
Evidence needed: {complex_num}

Now classify the following claim.

STRICT output requirements:
1. Return valid JSON only (no markdown fences, no extra text).
2. Keep "reasoning" concise: at most 3 sentences, and under 320 characters total.
3. Do not self-correct inside reasoning; provide the final concise rationale only.
4. Output keys in this exact order: "evidence_num", "reasoning", "complexity".
5. "complexity" must be one of BRIEF/MEDIUM/COMPLEX.

Claim: "{claim}"

Output:"""
        
        return prompt.format(
            claim=claim,
            medium_num=config.MEDIUM_EVIDENCE_NUM,
            complex_num=config.COMPLEX_EVIDENCE_NUM,
        )
    
    def _parse_response(self, response: str):
        """
        Parse LLM response. Returns dict on success, None on failure (triggers retry).
        """
        try:
            # Attempt to extract JSON
            response = response.strip()

            # If there is a ```json marker, extract its content
            if "```json" in response:
                start = response.find("```json") + 7
                end = response.find("```", start)
                response = response[start:end].strip()
            elif "```" in response:
                start = response.find("```") + 3
                end = response.find("```", start)
                response = response[start:end].strip()

            result = json.loads(response)

            # Normalize fields
            complexity = result.get('complexity', '').upper()
            if complexity not in ['BRIEF', 'MEDIUM', 'COMPLEX']:
                logger.warning(f"Invalid complexity: {complexity}, defaulting to COMPLEX")
                complexity = 'COMPLEX'

            # Convert to lowercase
            complexity = complexity.lower()

            # Determine the number of evidence pieces
            if 'evidence_num' in result:
                evidence_num = int(result['evidence_num'])
            else:
                # Set default values based on complexity
                if complexity == 'brief':
                    evidence_num = 0
                elif complexity == 'medium':
                    evidence_num = config.MEDIUM_EVIDENCE_NUM
                else:  # complex
                    evidence_num = config.COMPLEX_EVIDENCE_NUM

            return {
                'complexity': complexity,
                'evidence_num': evidence_num,
                'reasoning': result.get('reasoning', '')
            }

        except Exception as e:
            logger.error(f"Failed to parse Governor response: {e}. Response: {response}")
            return None
