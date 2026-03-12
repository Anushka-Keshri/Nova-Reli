"""
Unit tests for ScoreAggregator.

These tests verify specific examples and edge cases for the ScoreAggregator class,
focusing on weighted score computation, error handling, and scorer coordination.
"""

from unittest.mock import Mock
import pytest
from nova_reli.engine.aggregator import ScoreAggregator
from nova_reli.engine.scorers.base import BaseScorer


class TestScoreAggregator:
    """Unit tests for the ScoreAggregator class."""
    
    def test_aggregation_with_all_scorers_returning_100(self):
        """
        Test aggregation with all scorers returning 100 (should return 100).
        
        When all dimension scorers return a perfect score of 100,
        the weighted NovaReli Score should also be 100.
        
        Validates: Requirements 5.1, 5.2, 5.3, 5.4
        """
        # Create mock scorers that all return 100
        mock_outcome_scorer = Mock(spec=BaseScorer)
        mock_outcome_scorer.name.return_value = "Outcome"
        mock_outcome_scorer.score.return_value = {
            "score": 100.0,
            "details": {"match": "exact"}
        }
        
        mock_behavioral_scorer = Mock(spec=BaseScorer)
        mock_behavioral_scorer.name.return_value = "Behavioral"
        mock_behavioral_scorer.score.return_value = {
            "score": 100.0,
            "details": {"lcs_length": 5, "expected_length": 5, "actual_length": 5}
        }
        
        mock_visual_scorer = Mock(spec=BaseScorer)
        mock_visual_scorer.name.return_value = "Visual"
        mock_visual_scorer.score.return_value = {
            "score": 100.0,
            "details": {"similarity": 1.0}
        }
        
        # Create aggregator with mock scorers
        scorers = [mock_outcome_scorer, mock_behavioral_scorer, mock_visual_scorer]
        aggregator = ScoreAggregator(scorers)
        
        # Create minimal run data
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png"],
            "final_state": {"form_submitted": True}
        }
        
        # Execute aggregation
        result = aggregator.aggregate(run_data)
        
        # Verify all scorers were called
        mock_outcome_scorer.score.assert_called_once_with(run_data)
        mock_behavioral_scorer.score.assert_called_once_with(run_data)
        mock_visual_scorer.score.assert_called_once_with(run_data)
        
        # Verify NovaReli Score is 100
        assert result['nova_reli_score'] == 100.0, "All perfect scores should yield NovaReli Score of 100"
        
        # Verify dimension scores are included
        assert 'dimension_scores' in result
        assert result['dimension_scores']['Outcome']['score'] == 100.0
        assert result['dimension_scores']['Behavioral']['score'] == 100.0
        assert result['dimension_scores']['Visual']['score'] == 100.0
    
    def test_aggregation_with_mixed_scores(self):
        """
        Test aggregation with mixed scores (should apply correct weights).
        
        When scorers return different scores, the aggregator should apply
        the correct weights: Outcome 40%, Behavioral 30%, Visual 30%.
        
        Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.6
        """
        # Create mock scorers with different scores
        mock_outcome_scorer = Mock(spec=BaseScorer)
        mock_outcome_scorer.name.return_value = "Outcome"
        mock_outcome_scorer.score.return_value = {
            "score": 90.0,
            "details": {"match": "partial"}
        }
        
        mock_behavioral_scorer = Mock(spec=BaseScorer)
        mock_behavioral_scorer.name.return_value = "Behavioral"
        mock_behavioral_scorer.score.return_value = {
            "score": 80.0,
            "details": {"lcs_length": 4, "expected_length": 5, "actual_length": 5}
        }
        
        mock_visual_scorer = Mock(spec=BaseScorer)
        mock_visual_scorer.name.return_value = "Visual"
        mock_visual_scorer.score.return_value = {
            "score": 70.0,
            "details": {"similarity": 0.7}
        }
        
        # Create aggregator with mock scorers
        scorers = [mock_outcome_scorer, mock_behavioral_scorer, mock_visual_scorer]
        aggregator = ScoreAggregator(scorers)
        
        # Create minimal run data
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png"],
            "final_state": {"form_submitted": True}
        }
        
        # Execute aggregation
        result = aggregator.aggregate(run_data)
        
        # Calculate expected weighted score
        # Outcome: 90 * 0.40 = 36.0
        # Behavioral: 80 * 0.30 = 24.0
        # Visual: 70 * 0.30 = 21.0
        # Total: 36.0 + 24.0 + 21.0 = 81.0
        expected_score = (90.0 * 0.40) + (80.0 * 0.30) + (70.0 * 0.30)
        
        # Verify NovaReli Score matches expected weighted calculation
        assert result['nova_reli_score'] == expected_score, \
            f"Weighted score should be {expected_score}, got {result['nova_reli_score']}"
        assert result['nova_reli_score'] == 81.0, "Weighted score should be 81.0"
        
        # Verify dimension scores are preserved
        assert result['dimension_scores']['Outcome']['score'] == 90.0
        assert result['dimension_scores']['Behavioral']['score'] == 80.0
        assert result['dimension_scores']['Visual']['score'] == 70.0
    
    def test_aggregation_when_one_scorer_fails(self):
        """
        Test aggregation when one scorer fails (should handle gracefully).
        
        When a scorer raises an exception, the aggregator should catch it,
        assign a score of 0.0 to that dimension, include error details,
        and continue with the remaining scorers.
        
        Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.6
        """
        # Create mock scorers where one fails
        mock_outcome_scorer = Mock(spec=BaseScorer)
        mock_outcome_scorer.name.return_value = "Outcome"
        mock_outcome_scorer.score.return_value = {
            "score": 100.0,
            "details": {"match": "exact"}
        }
        
        mock_behavioral_scorer = Mock(spec=BaseScorer)
        mock_behavioral_scorer.name.return_value = "Behavioral"
        # This scorer will raise an exception
        mock_behavioral_scorer.score.side_effect = Exception("LCS computation failed")
        
        mock_visual_scorer = Mock(spec=BaseScorer)
        mock_visual_scorer.name.return_value = "Visual"
        mock_visual_scorer.score.return_value = {
            "score": 100.0,
            "details": {"similarity": 1.0}
        }
        
        # Create aggregator with mock scorers
        scorers = [mock_outcome_scorer, mock_behavioral_scorer, mock_visual_scorer]
        aggregator = ScoreAggregator(scorers)
        
        # Create minimal run data
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png"],
            "final_state": {"form_submitted": True}
        }
        
        # Execute aggregation (should not raise exception)
        result = aggregator.aggregate(run_data)
        
        # Verify all scorers were attempted
        mock_outcome_scorer.score.assert_called_once_with(run_data)
        mock_behavioral_scorer.score.assert_called_once_with(run_data)
        mock_visual_scorer.score.assert_called_once_with(run_data)
        
        # Verify failed scorer has score of 0.0
        assert result['dimension_scores']['Behavioral']['score'] == 0.0, \
            "Failed scorer should have score of 0.0"
        
        # Verify error details are included
        assert 'error' in result['dimension_scores']['Behavioral']['details'], \
            "Failed scorer should include error details"
        assert result['dimension_scores']['Behavioral']['details']['error'] == "LCS computation failed"
        
        # Verify other scorers succeeded
        assert result['dimension_scores']['Outcome']['score'] == 100.0
        assert result['dimension_scores']['Visual']['score'] == 100.0
        
        # Calculate expected weighted score with failed scorer
        # Outcome: 100 * 0.40 = 40.0
        # Behavioral: 0 * 0.30 = 0.0 (failed)
        # Visual: 100 * 0.30 = 30.0
        # Total: 40.0 + 0.0 + 30.0 = 70.0
        expected_score = (100.0 * 0.40) + (0.0 * 0.30) + (100.0 * 0.30)
        
        # Verify NovaReli Score reflects the failure
        assert result['nova_reli_score'] == expected_score, \
            f"Weighted score with failure should be {expected_score}"
        assert result['nova_reli_score'] == 70.0, "Weighted score should be 70.0"
    
    def test_aggregation_when_multiple_scorers_fail(self):
        """
        Test aggregation when multiple scorers fail.
        
        The aggregator should handle multiple failures gracefully and
        compute the weighted score with only the successful scorers.
        
        Validates: Requirements 5.6
        """
        # Create mock scorers where two fail
        mock_outcome_scorer = Mock(spec=BaseScorer)
        mock_outcome_scorer.name.return_value = "Outcome"
        mock_outcome_scorer.score.side_effect = Exception("State comparison failed")
        
        mock_behavioral_scorer = Mock(spec=BaseScorer)
        mock_behavioral_scorer.name.return_value = "Behavioral"
        mock_behavioral_scorer.score.side_effect = Exception("LCS computation failed")
        
        mock_visual_scorer = Mock(spec=BaseScorer)
        mock_visual_scorer.name.return_value = "Visual"
        mock_visual_scorer.score.return_value = {
            "score": 85.0,
            "details": {"similarity": 0.85}
        }
        
        # Create aggregator with mock scorers
        scorers = [mock_outcome_scorer, mock_behavioral_scorer, mock_visual_scorer]
        aggregator = ScoreAggregator(scorers)
        
        # Create minimal run data
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png"],
            "final_state": {"form_submitted": True}
        }
        
        # Execute aggregation (should not raise exception)
        result = aggregator.aggregate(run_data)
        
        # Verify failed scorers have score of 0.0
        assert result['dimension_scores']['Outcome']['score'] == 0.0
        assert result['dimension_scores']['Behavioral']['score'] == 0.0
        
        # Verify error details are included for both failures
        assert 'error' in result['dimension_scores']['Outcome']['details']
        assert 'error' in result['dimension_scores']['Behavioral']['details']
        
        # Verify successful scorer
        assert result['dimension_scores']['Visual']['score'] == 85.0
        
        # Calculate expected weighted score
        # Outcome: 0 * 0.40 = 0.0 (failed)
        # Behavioral: 0 * 0.30 = 0.0 (failed)
        # Visual: 85 * 0.30 = 25.5
        # Total: 0.0 + 0.0 + 25.5 = 25.5
        expected_score = (0.0 * 0.40) + (0.0 * 0.30) + (85.0 * 0.30)
        
        # Verify NovaReli Score
        assert result['nova_reli_score'] == expected_score
        assert result['nova_reli_score'] == 25.5
    
    def test_aggregation_when_all_scorers_fail(self):
        """
        Test aggregation when all scorers fail.
        
        When all scorers fail, the NovaReli Score should be 0.0.
        
        Validates: Requirements 5.6
        """
        # Create mock scorers that all fail
        mock_outcome_scorer = Mock(spec=BaseScorer)
        mock_outcome_scorer.name.return_value = "Outcome"
        mock_outcome_scorer.score.side_effect = Exception("State comparison failed")
        
        mock_behavioral_scorer = Mock(spec=BaseScorer)
        mock_behavioral_scorer.name.return_value = "Behavioral"
        mock_behavioral_scorer.score.side_effect = Exception("LCS computation failed")
        
        mock_visual_scorer = Mock(spec=BaseScorer)
        mock_visual_scorer.name.return_value = "Visual"
        mock_visual_scorer.score.side_effect = Exception("Embedding generation failed")
        
        # Create aggregator with mock scorers
        scorers = [mock_outcome_scorer, mock_behavioral_scorer, mock_visual_scorer]
        aggregator = ScoreAggregator(scorers)
        
        # Create minimal run data
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png"],
            "final_state": {"form_submitted": True}
        }
        
        # Execute aggregation (should not raise exception)
        result = aggregator.aggregate(run_data)
        
        # Verify all scorers have score of 0.0
        assert result['dimension_scores']['Outcome']['score'] == 0.0
        assert result['dimension_scores']['Behavioral']['score'] == 0.0
        assert result['dimension_scores']['Visual']['score'] == 0.0
        
        # Verify NovaReli Score is 0.0
        assert result['nova_reli_score'] == 0.0
    
    def test_weights_are_correct(self):
        """
        Test that the aggregator uses the correct weights.
        
        Verifies that the weights dictionary contains:
        - Outcome: 0.40 (40%)
        - Behavioral: 0.30 (30%)
        - Visual: 0.30 (30%)
        
        Validates: Requirements 5.2, 5.3, 5.4
        """
        # Create aggregator with empty scorers list
        aggregator = ScoreAggregator([])
        
        # Verify weights
        assert aggregator.weights['Outcome'] == 0.40, "Outcome weight should be 0.40"
        assert aggregator.weights['Behavioral'] == 0.30, "Behavioral weight should be 0.30"
        assert aggregator.weights['Visual'] == 0.30, "Visual weight should be 0.30"
        
        # Verify weights sum to 1.0
        total_weight = sum(aggregator.weights.values())
        assert abs(total_weight - 1.0) < 0.001, "Weights should sum to 1.0"
    
    def test_result_structure(self):
        """
        Test that aggregate() returns the correct structure.
        
        The result should contain:
        - nova_reli_score: float
        - dimension_scores: dict with keys for each scorer
        
        Validates: Requirements 5.1
        """
        # Create mock scorer
        mock_scorer = Mock(spec=BaseScorer)
        mock_scorer.name.return_value = "Outcome"
        mock_scorer.score.return_value = {
            "score": 100.0,
            "details": {"match": "exact"}
        }
        
        # Create aggregator
        aggregator = ScoreAggregator([mock_scorer])
        
        # Create minimal run data
        run_data = {
            "task": "Complete a web form",
            "expected_steps": [],
            "actual_steps": [],
            "screenshots": [],
            "final_state": {}
        }
        
        # Execute aggregation
        result = aggregator.aggregate(run_data)
        
        # Verify structure
        assert isinstance(result, dict), "Result should be a dictionary"
        assert 'nova_reli_score' in result, "Result should contain 'nova_reli_score'"
        assert 'dimension_scores' in result, "Result should contain 'dimension_scores'"
        assert isinstance(result['nova_reli_score'], (int, float)), "NovaReli Score should be numeric"
        assert isinstance(result['dimension_scores'], dict), "Dimension scores should be a dictionary"
        
        # Verify dimension scores structure
        assert 'Outcome' in result['dimension_scores']
        assert 'score' in result['dimension_scores']['Outcome']
        assert 'details' in result['dimension_scores']['Outcome']
    
    def test_aggregation_with_zero_scores(self):
        """
        Test aggregation when all scorers return 0.
        
        When all scorers return 0, the NovaReli Score should also be 0.
        
        Validates: Requirements 5.1, 5.5
        """
        # Create mock scorers that all return 0
        mock_outcome_scorer = Mock(spec=BaseScorer)
        mock_outcome_scorer.name.return_value = "Outcome"
        mock_outcome_scorer.score.return_value = {
            "score": 0.0,
            "details": {"match": "none"}
        }
        
        mock_behavioral_scorer = Mock(spec=BaseScorer)
        mock_behavioral_scorer.name.return_value = "Behavioral"
        mock_behavioral_scorer.score.return_value = {
            "score": 0.0,
            "details": {"lcs_length": 0}
        }
        
        mock_visual_scorer = Mock(spec=BaseScorer)
        mock_visual_scorer.name.return_value = "Visual"
        mock_visual_scorer.score.return_value = {
            "score": 0.0,
            "details": {"similarity": 0.0}
        }
        
        # Create aggregator with mock scorers
        scorers = [mock_outcome_scorer, mock_behavioral_scorer, mock_visual_scorer]
        aggregator = ScoreAggregator(scorers)
        
        # Create minimal run data
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": [],
            "screenshots": [],
            "final_state": {}
        }
        
        # Execute aggregation
        result = aggregator.aggregate(run_data)
        
        # Verify NovaReli Score is 0.0
        assert result['nova_reli_score'] == 0.0, "All zero scores should yield NovaReli Score of 0"
