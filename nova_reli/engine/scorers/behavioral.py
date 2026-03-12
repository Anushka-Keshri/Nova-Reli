"""
Behavioral scorer for NovaReli evaluation engine.

This module implements the BehavioralScorer class, which evaluates how closely
the agent followed the expected execution path using the Longest Common
Subsequence (LCS) algorithm to measure step sequence similarity.
"""

from typing import Dict, Any, List
from nova_reli.engine.scorers.base import BaseScorer


class BehavioralScorer(BaseScorer):
    """
    Evaluates behavioral correctness by comparing expected vs actual step sequences.
    
    The BehavioralScorer uses the Longest Common Subsequence (LCS) algorithm to
    compute similarity between the expected execution path and the actual path
    taken by the agent. A higher LCS length indicates better adherence to the
    expected behavior.
    
    Scoring Formula:
        similarity = (LCS_length / max(expected_length, actual_length)) * 100
    
    Special Cases:
        - If expected_steps is empty, returns score of 100 (no expectation to validate)
        - If both sequences are empty, returns score of 100
        - If only actual_steps is empty, returns score of 0
    """
    
    def __init__(self, bedrock_client):
        """
        Initialize the BehavioralScorer.
        
        Args:
            bedrock_client: boto3 Bedrock client for potential future use
                (currently not used but kept for interface consistency)
        """
        self.bedrock_client = bedrock_client
    
    def score(self, run_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate behavioral correctness by comparing step sequences.
        
        Args:
            run_data: Dictionary containing execution trace data
        
        Returns:
            Dictionary with:
                - score (float): Similarity score between 0 and 100
                - details (dict): Contains lcs_length, expected_length,
                  actual_length, and deviations list
        """
        expected = run_data.get('expected_steps', [])
        actual = run_data.get('actual_steps', [])
        
        # If no expected steps provided, return perfect score
        if not expected:
            return {
                "score": 100.0,
                "details": {"reason": "No expected steps provided"}
            }
        
        # Compute LCS length between sequences
        lcs_length = self._compute_lcs_length(expected, actual)
        max_length = max(len(expected), len(actual))
        
        # Calculate similarity score
        if max_length == 0:
            score = 100.0
        else:
            score = (lcs_length / max_length) * 100
        
        return {
            "score": score,
            "details": {
                "lcs_length": lcs_length,
                "expected_length": len(expected),
                "actual_length": len(actual),
                "deviations": self._find_deviations(expected, actual)
            }
        }
    
    def _compute_lcs_length(self, seq1: List[str], seq2: List[str]) -> int:
        """
        Compute the length of the Longest Common Subsequence using dynamic programming.
        
        This implementation uses a 2D DP table where dp[i][j] represents the
        length of the LCS of seq1[0:i] and seq2[0:j].
        
        Time Complexity: O(m * n) where m, n are sequence lengths
        Space Complexity: O(m * n)
        
        Args:
            seq1: First sequence of steps
            seq2: Second sequence of steps
        
        Returns:
            int: Length of the longest common subsequence
        """
        m, n = len(seq1), len(seq2)
        
        # Create DP table with (m+1) x (n+1) dimensions
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        # Fill DP table
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    # Characters match: extend LCS by 1
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    # Characters don't match: take max of excluding either character
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        return dp[m][n]
    
    def _find_deviations(self, expected: List[str], actual: List[str]) -> List[Dict]:
        """
        Identify steps present in expected sequence but missing from actual sequence.
        
        This provides detailed information about which expected steps were not
        executed by the agent, helping with debugging and improvement.
        
        Args:
            expected: Expected sequence of steps
            actual: Actual sequence of steps executed
        
        Returns:
            List of dictionaries, each containing:
                - index (int): Position in expected sequence
                - step (str): The missing step description
                - type (str): Always "missing" for this implementation
        """
        deviations = []
        for i, step in enumerate(expected):
            if step not in actual:
                deviations.append({
                    "index": i,
                    "step": step,
                    "type": "missing"
                })
        return deviations
    
    def name(self) -> str:
        """
        Return the scorer's name identifier.
        
        Returns:
            str: "Behavioral"
        """
        return "Behavioral"
