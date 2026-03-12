"""
Unit tests for BehavioralScorer.

These tests verify specific examples and edge cases for the BehavioralScorer class,
focusing on LCS computation, identical steps, different steps, and empty sequences.
"""

from unittest.mock import Mock
import pytest
from nova_reli.engine.scorers.behavioral import BehavioralScorer


class TestBehavioralScorer:
    """Unit tests for the BehavioralScorer class."""
    
    def test_identical_steps_returns_100(self):
        """
        Test with identical steps (should return 100).
        
        When expected_steps and actual_steps are identical, the BehavioralScorer
        should return a score of 100 since the agent followed the expected path perfectly.
        
        Validates: Requirements 3.3
        """
        # Create mock Bedrock client (not used by BehavioralScorer)
        mock_bedrock_client = Mock()
        scorer = BehavioralScorer(mock_bedrock_client)
        
        # Create run data with identical step sequences
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate to form", "Fill name field", "Fill email field", "Submit form"],
            "actual_steps": ["Navigate to form", "Fill name field", "Fill email field", "Submit form"],
            "screenshots": ["step1.png", "step2.png", "step3.png", "step4.png"],
            "final_state": {"form_submitted": True}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify score is 100
        assert result['score'] == 100.0, "Identical steps should return score of 100"
        
        # Verify details
        assert 'details' in result
        assert result['details']['lcs_length'] == 4
        assert result['details']['expected_length'] == 4
        assert result['details']['actual_length'] == 4
        assert result['details']['deviations'] == []
    
    def test_completely_different_steps_returns_low_score(self):
        """
        Test with completely different steps (should return low score).
        
        When expected_steps and actual_steps have no common elements, the LCS
        length is 0, resulting in a score of 0.
        
        Validates: Requirements 3.4
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        scorer = BehavioralScorer(mock_bedrock_client)
        
        # Create run data with completely different step sequences
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate to form", "Fill name field", "Submit form"],
            "actual_steps": ["Open settings", "Change password", "Logout"],
            "screenshots": ["step1.png", "step2.png", "step3.png"],
            "final_state": {"logged_out": True}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify score is 0 (no common steps)
        assert result['score'] == 0.0, "Completely different steps should return score of 0"
        
        # Verify details
        assert 'details' in result
        assert result['details']['lcs_length'] == 0
        assert result['details']['expected_length'] == 3
        assert result['details']['actual_length'] == 3
        
        # All expected steps should be marked as deviations
        assert len(result['details']['deviations']) == 3
    
    def test_empty_expected_steps_returns_100(self):
        """
        Test with empty expected steps (should return 100).
        
        When expected_steps is empty, there's no expectation to validate,
        so the scorer should return 100.
        
        Validates: Requirements 3.3
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        scorer = BehavioralScorer(mock_bedrock_client)
        
        # Create run data with empty expected_steps
        run_data = {
            "task": "Complete a web form",
            "expected_steps": [],
            "actual_steps": ["Navigate to form", "Fill name field", "Submit form"],
            "screenshots": ["step1.png", "step2.png", "step3.png"],
            "final_state": {"form_submitted": True}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify score is 100
        assert result['score'] == 100.0, "Empty expected steps should return score of 100"
        
        # Verify details explain why
        assert 'details' in result
        assert result['details']['reason'] == "No expected steps provided"
    
    def test_lcs_computation_with_known_sequences(self):
        """
        Test LCS computation with known sequences.
        
        This test verifies the LCS algorithm with a known example:
        Expected: ["A", "B", "C", "D"]
        Actual: ["A", "C", "E", "D"]
        LCS: ["A", "C", "D"] with length 3
        Score: (3 / 4) * 100 = 75
        
        Validates: Requirements 3.2, 3.4
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        scorer = BehavioralScorer(mock_bedrock_client)
        
        # Create run data with known LCS
        run_data = {
            "task": "Test LCS computation",
            "expected_steps": ["A", "B", "C", "D"],
            "actual_steps": ["A", "C", "E", "D"],
            "screenshots": ["step1.png"],
            "final_state": {}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify LCS length is 3 (A, C, D)
        assert result['details']['lcs_length'] == 3, "LCS length should be 3"
        
        # Verify score is 75 (3/4 * 100)
        assert result['score'] == 75.0, "Score should be 75 for LCS length 3 out of 4"
        
        # Verify details
        assert result['details']['expected_length'] == 4
        assert result['details']['actual_length'] == 4
        
        # Verify deviations (B is missing from actual)
        deviations = result['details']['deviations']
        assert len(deviations) == 1
        assert deviations[0]['step'] == "B"
        assert deviations[0]['index'] == 1
        assert deviations[0]['type'] == "missing"
    
    def test_lcs_with_partial_overlap(self):
        """
        Test LCS computation with partial overlap.
        
        Expected: ["Step 1", "Step 2", "Step 3", "Step 4", "Step 5"]
        Actual: ["Step 1", "Step 3", "Step 5"]
        LCS: ["Step 1", "Step 3", "Step 5"] with length 3
        Score: (3 / 5) * 100 = 60
        
        Validates: Requirements 3.2, 3.4
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        scorer = BehavioralScorer(mock_bedrock_client)
        
        # Create run data with partial overlap
        run_data = {
            "task": "Test partial overlap",
            "expected_steps": ["Step 1", "Step 2", "Step 3", "Step 4", "Step 5"],
            "actual_steps": ["Step 1", "Step 3", "Step 5"],
            "screenshots": ["step1.png"],
            "final_state": {}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify LCS length is 3
        assert result['details']['lcs_length'] == 3, "LCS length should be 3"
        
        # Verify score is 60 (3/5 * 100)
        assert result['score'] == 60.0, "Score should be 60 for LCS length 3 out of 5"
        
        # Verify deviations (Step 2 and Step 4 are missing)
        deviations = result['details']['deviations']
        assert len(deviations) == 2
        missing_steps = [d['step'] for d in deviations]
        assert "Step 2" in missing_steps
        assert "Step 4" in missing_steps
    
    def test_lcs_with_longer_actual_sequence(self):
        """
        Test LCS when actual sequence is longer than expected.
        
        Expected: ["A", "B", "C"]
        Actual: ["A", "X", "B", "Y", "C", "Z"]
        LCS: ["A", "B", "C"] with length 3
        Score: (3 / 6) * 100 = 50 (max length is 6)
        
        Validates: Requirements 3.4
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        scorer = BehavioralScorer(mock_bedrock_client)
        
        # Create run data where actual is longer
        run_data = {
            "task": "Test longer actual sequence",
            "expected_steps": ["A", "B", "C"],
            "actual_steps": ["A", "X", "B", "Y", "C", "Z"],
            "screenshots": ["step1.png"],
            "final_state": {}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify LCS length is 3
        assert result['details']['lcs_length'] == 3, "LCS length should be 3"
        
        # Verify score is 50 (3/6 * 100, using max length)
        assert result['score'] == 50.0, "Score should be 50 for LCS length 3 out of max 6"
        
        # Verify details
        assert result['details']['expected_length'] == 3
        assert result['details']['actual_length'] == 6
    
    def test_both_sequences_empty(self):
        """
        Test when both expected and actual sequences are empty.
        
        When both sequences are empty, max_length is 0, so score should be 100.
        
        Validates: Requirements 3.3
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        scorer = BehavioralScorer(mock_bedrock_client)
        
        # Create run data with both sequences empty
        run_data = {
            "task": "Test empty sequences",
            "expected_steps": [],
            "actual_steps": [],
            "screenshots": [],
            "final_state": {}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify score is 100 (no expected steps)
        assert result['score'] == 100.0, "Empty sequences should return score of 100"
    
    def test_scorer_name_returns_behavioral(self):
        """
        Test that the scorer's name() method returns "Behavioral".
        
        Validates: Requirements 6.3
        """
        mock_bedrock_client = Mock()
        scorer = BehavioralScorer(mock_bedrock_client)
        
        # Verify name
        assert scorer.name() == "Behavioral"
    
    def test_score_return_structure(self):
        """
        Test that score() returns correct structure with score and details.
        
        Validates: Requirements 6.4
        """
        mock_bedrock_client = Mock()
        scorer = BehavioralScorer(mock_bedrock_client)
        
        # Create simple run data
        run_data = {
            "task": "Test structure",
            "expected_steps": ["Step 1"],
            "actual_steps": ["Step 1"],
            "screenshots": ["step1.png"],
            "final_state": {}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify structure
        assert isinstance(result, dict), "Result should be a dictionary"
        assert 'score' in result, "Result should contain 'score' key"
        assert 'details' in result, "Result should contain 'details' key"
        assert isinstance(result['score'], (int, float)), "Score should be numeric"
        assert isinstance(result['details'], dict), "Details should be a dictionary"
    
    def test_deviations_identification(self):
        """
        Test that deviations are correctly identified.
        
        Deviations should list all steps in expected that are not in actual.
        
        Validates: Requirements 3.4
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        scorer = BehavioralScorer(mock_bedrock_client)
        
        # Create run data with specific deviations
        run_data = {
            "task": "Test deviations",
            "expected_steps": ["Login", "Navigate", "Edit", "Save", "Logout"],
            "actual_steps": ["Login", "Navigate", "Logout"],
            "screenshots": ["step1.png"],
            "final_state": {}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify deviations
        deviations = result['details']['deviations']
        assert len(deviations) == 2, "Should identify 2 missing steps"
        
        # Check that Edit and Save are marked as missing
        missing_steps = [d['step'] for d in deviations]
        assert "Edit" in missing_steps
        assert "Save" in missing_steps
        
        # Verify deviation structure
        for deviation in deviations:
            assert 'index' in deviation
            assert 'step' in deviation
            assert 'type' in deviation
            assert deviation['type'] == "missing"
