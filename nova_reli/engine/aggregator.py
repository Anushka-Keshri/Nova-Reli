"""
Score aggregation module for NovaReli evaluation engine.

This module defines the ScoreAggregator class that coordinates the execution
of all scorer components and computes the weighted final NovaReli Score.
The aggregator handles scorer failures gracefully and ensures robust evaluation.
"""

from typing import Dict, Any, List
from nova_reli.engine.scorers.base import BaseScorer


class ScoreAggregator:
    """
    Coordinates scorer execution and computes weighted NovaReli Score.
    
    The ScoreAggregator manages a collection of scorer components (Outcome,
    Behavioral, Visual) and orchestrates their execution. It applies predefined
    weights to each dimension score and computes the final composite NovaReli
    Score. The aggregator handles individual scorer failures gracefully by
    catching exceptions and assigning a score of 0.0 with error details.
    
    Weights:
        - Outcome: 40% (0.40)
        - Behavioral: 30% (0.30)
        - Visual: 30% (0.30)
    
    Attributes:
        scorers: List of BaseScorer instances to execute
        weights: Dictionary mapping scorer names to their weight coefficients
    """
    
    def __init__(self, scorers: List[BaseScorer]):
        """
        Initialize the aggregator with a list of scorers.
        
        Args:
            scorers: List of BaseScorer instances (typically OutcomeScorer,
                BehavioralScorer, and VisualScorer)
        """
        self.scorers = scorers
        self.weights = {
            "Outcome": 0.40,
            "Behavioral": 0.30,
            "Visual": 0.30
        }
    
    def aggregate(self, run_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run all scorers and compute weighted NovaReli Score.
        
        This method iterates through all registered scorers, invokes their
        score() method with the provided run data, and collects the results.
        If a scorer raises an exception, the aggregator catches it and assigns
        a score of 0.0 with error details. After all scorers complete, the
        method computes the weighted NovaReli Score using the predefined weights.
        
        Args:
            run_data: Dictionary containing the agent execution trace with keys:
                - task (str): Description of the agent's task
                - expected_steps (List[str]): Expected action sequence
                - actual_steps (List[str]): Actual actions the agent took
                - screenshots (List[str]): Screenshot filenames
                - final_state (Dict[str, Any]): Final state achieved
                - expected_final_state (Optional[Dict[str, Any]]): Desired final state
                - expected_final_screenshot (Optional[str]): Expected screenshot
                - screenshot_data (Dict[str, bytes]): Loaded image data
        
        Returns:
            Dictionary with:
                - nova_reli_score (float): Weighted composite score (0-100)
                - dimension_scores (Dict[str, Dict]): Results from each scorer,
                  keyed by scorer name, each containing "score" and "details"
        
        Example:
            >>> aggregator = ScoreAggregator([outcome_scorer, behavioral_scorer, visual_scorer])
            >>> result = aggregator.aggregate(run_data)
            >>> print(result['nova_reli_score'])
            85.5
            >>> print(result['dimension_scores']['Outcome']['score'])
            90.0
        """
        results = {}
        
        # Execute each scorer and collect results
        for scorer in self.scorers:
            try:
                result = scorer.score(run_data)
                results[scorer.name()] = result
            except Exception as e:
                # Handle scorer failure gracefully
                results[scorer.name()] = {
                    "score": 0.0,
                    "details": {"error": str(e)}
                }
        
        # Compute weighted NovaReli Score
        nova_reli_score = 0.0
        for scorer_name, result in results.items():
            weight = self.weights.get(scorer_name, 0.0)
            nova_reli_score += result['score'] * weight
        
        return {
            "nova_reli_score": nova_reli_score,
            "dimension_scores": results
        }
