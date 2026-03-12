"""
Outcome scorer for NovaReli evaluation engine.

This module implements the OutcomeScorer class, which evaluates how well
the agent achieved its intended final state. It uses Amazon Nova Lite via
AWS Bedrock for partial credit determination when states don't match exactly.
"""

import json
from typing import Dict, Any
from nova_reli.engine.scorers.base import BaseScorer


class OutcomeScorer(BaseScorer):
    """
    Evaluates how well the agent achieved its intended final state.
    
    The OutcomeScorer compares the expected_final_state against the actual
    final_state from the run data. It returns a score of 100 for exact matches
    or when no expected state is provided. For partial matches, it uses
    Amazon Nova Lite to determine an appropriate partial credit score.
    
    This scorer contributes 40% weight to the final NovaReli Score.
    """
    
    def __init__(self, bedrock_client):
        """
        Initialize the OutcomeScorer with a Bedrock client.
        
        Args:
            bedrock_client: boto3 bedrock-runtime client for invoking Nova models
        """
        self.bedrock_client = bedrock_client
    
    def score(self, run_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate outcome achievement and return a score with details.
        
        Algorithm:
        1. Extract expected_final_state and actual final_state from run_data
        2. If expected_final_state is None, return 100 (no expectation to validate)
        3. If states match exactly, return 100
        4. If states differ, use Nova Lite for partial credit analysis
        
        Args:
            run_data: Dictionary containing agent execution trace
        
        Returns:
            Dictionary with:
                - score (float): 0-100 representing outcome achievement
                - details (Dict): Information about state comparison
        """
        expected = run_data.get('expected_final_state')
        actual = run_data.get('final_state')
        
        # No expected state provided - nothing to validate
        if expected is None:
            return {
                "score": 100.0,
                "details": {"reason": "No expected state provided"}
            }
        
        # Exact match - perfect outcome
        if expected == actual:
            return {
                "score": 100.0,
                "details": {"match": "exact"}
            }
        
        # Partial match - use Nova Lite for partial credit
        score = self._compute_partial_credit(expected, actual)
        return {
            "score": score,
            "details": {
                "expected": expected,
                "actual": actual,
                "match": "partial"
            }
        }
    
    def _compute_partial_credit(self, expected: Any, actual: Any) -> float:
        """
        Use Nova Lite to determine partial credit for state similarity.
        
        This method invokes Amazon Nova Lite via AWS Bedrock to analyze
        the similarity between expected and actual states. Nova Lite provides
        intelligent reasoning about state equivalence, handling cases where
        states may be semantically similar but not structurally identical.
        
        This satisfies Requirement 1.11: Nova call that directly influences score.
        
        Args:
            expected: Expected final state (any JSON-serializable type)
            actual: Actual final state (any JSON-serializable type)
        
        Returns:
            float: Similarity score between 0 and 100
        """
        # Construct prompt for Nova Lite
        prompt = f"""Compare these two states and determine their similarity as a percentage (0-100).

Expected State: {json.dumps(expected, indent=2)}
Actual State: {json.dumps(actual, indent=2)}

Respond with only a number between 0 and 100."""
        
        # Invoke Nova Lite via Bedrock
        # Model: amazon.nova-2-lite-v1:0 (Requirement 1.8)
        response = self.bedrock_client.invoke_model(
            modelId="amazon.nova-2-lite-v1:0",
            body=json.dumps({
                "messages": [{"role": "user", "content": prompt}],
                "anthropic_version": "bedrock-2023-05-31",  # Required parameter
                "max_tokens": 512,  # Sufficient for numeric response
                "inferenceConfig": {"temperature": 0.0}  # Deterministic scoring
            })
        )
        
        # Parse response safely with fallback for different formats
        response_body = json.loads(response['body'].read())
        
        # Try different response formats
        # Format 1: response_body['output']['text']
        # Format 2: response_body['output']['message']['content'][0]['text']
        text = None
        if 'output' in response_body:
            output = response_body['output']
            if isinstance(output, dict):
                # Try direct text field
                if 'text' in output:
                    text = output['text']
                # Try message content array
                elif 'message' in output and 'content' in output['message']:
                    content = output['message']['content']
                    if isinstance(content, list) and len(content) > 0:
                        if 'text' in content[0]:
                            text = content[0]['text']
        
        # Fallback: if we still don't have text, try to extract from response
        if text is None:
            # Last resort: convert entire response to string and try to find a number
            text = str(response_body)
        
        # Extract numeric score from text
        # Remove any non-numeric characters except decimal point
        import re
        numbers = re.findall(r'\d+\.?\d*', text)
        if numbers:
            score = float(numbers[0])
            # Clamp to valid range
            return max(0.0, min(100.0, score))
        
        # If we can't parse a number, return 0 as a safe fallback
        return 0.0
    
    def name(self) -> str:
        """
        Return the scorer's name identifier.
        
        Returns:
            str: "Outcome"
        """
        return "Outcome"
