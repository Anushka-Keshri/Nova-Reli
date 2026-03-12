"""
Base scorer interface for NovaReli evaluation engine.

This module defines the abstract BaseScorer class that all scorer components
(Outcome, Behavioral, Visual) must inherit from. It establishes the contract
for scoring methods and ensures consistent return types across all scorers.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any


class BaseScorer(ABC):
    """
    Abstract base class for all scorer components.
    
    All scorers in the NovaReli evaluation engine must inherit from this class
    and implement the score() and name() methods. This ensures a consistent
    interface for the aggregator to invoke scorers and collect results.
    """
    
    @abstractmethod
    def score(self, run_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate a run and return a score with details.
        
        This method analyzes the provided run data and computes a score
        representing how well the agent performed in this scorer's dimension
        (e.g., outcome achievement, behavioral correctness, visual fidelity).
        
        Args:
            run_data: Dictionary containing the agent execution trace with keys:
                - task (str): Description of the agent's task
                - expected_steps (List[str]): Expected action sequence
                - actual_steps (List[str]): Actual actions the agent took
                - screenshots (List[str]): Screenshot filenames captured during execution
                - final_state (Dict[str, Any]): Final state achieved by the agent
                - expected_final_state (Optional[Dict[str, Any]]): Desired final state
                - expected_final_screenshot (Optional[str]): Expected final screenshot filename
                - screenshot_data (Dict[str, bytes]): Loaded image data keyed by filename
        
        Returns:
            Dictionary with exactly two keys:
                - score (float): Numeric score between 0 and 100 (inclusive)
                - details (Dict[str, Any]): Scorer-specific information explaining
                  the score, such as comparison results, deviations, or error messages
        
        Raises:
            Exception: Scorers may raise exceptions for critical errors. The
                aggregator will catch these and assign a score of 0.0 with
                error details.
        """
        pass
    
    @abstractmethod
    def name(self) -> str:
        """
        Return the scorer's name identifier.
        
        This name is used as a key in the aggregated results dictionary and
        for weighting the scorer's contribution to the final NovaReli Score.
        
        Returns:
            str: The scorer's name (e.g., "Outcome", "Behavioral", "Visual")
        """
        pass
