"""
Unit tests for OutcomeScorer.

These tests verify specific examples and edge cases for the OutcomeScorer class,
focusing on exact matches, missing expected states, and partial credit scenarios.
"""

import json
from unittest.mock import Mock
import pytest
from nova_reli.engine.scorers.outcome import OutcomeScorer


class TestOutcomeScorer:
    """Unit tests for the OutcomeScorer class."""
    
    def test_exact_state_match_returns_100(self):
        """
        Test with exact state match (should return 100).
        
        When the actual_final_state matches expected_final_state exactly,
        the OutcomeScorer should return a score of 100 without calling Nova Lite.
        
        Validates: Requirements 2.2
        """
        # Create mock Bedrock client (should not be called)
        mock_bedrock_client = Mock()
        scorer = OutcomeScorer(mock_bedrock_client)
        
        # Create run data with matching states
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png"],
            "final_state": {"form_submitted": True, "status": "success"},
            "expected_final_state": {"form_submitted": True, "status": "success"}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify score is 100
        assert result['score'] == 100.0, "Exact match should return score of 100"
        
        # Verify details indicate exact match
        assert 'details' in result
        assert result['details']['match'] == 'exact'
        
        # Verify Nova Lite was NOT called (no partial credit needed)
        mock_bedrock_client.invoke_model.assert_not_called()
    
    def test_no_expected_state_returns_100(self):
        """
        Test with no expected state (should return 100).
        
        When expected_final_state is not provided, the OutcomeScorer should
        return a score of 100 since there's no expectation to validate.
        
        Validates: Requirements 2.2
        """
        # Create mock Bedrock client (should not be called)
        mock_bedrock_client = Mock()
        scorer = OutcomeScorer(mock_bedrock_client)
        
        # Create run data without expected_final_state
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png"],
            "final_state": {"form_submitted": True, "status": "success"}
            # Note: expected_final_state is intentionally missing
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify score is 100
        assert result['score'] == 100.0, "No expected state should return score of 100"
        
        # Verify details explain why
        assert 'details' in result
        assert result['details']['reason'] == "No expected state provided"
        
        # Verify Nova Lite was NOT called
        mock_bedrock_client.invoke_model.assert_not_called()
    
    def test_partial_match_calls_nova_lite(self):
        """
        Test with partial match (should call Nova Lite).
        
        When the actual_final_state partially matches expected_final_state,
        the OutcomeScorer should invoke Nova Lite to determine partial credit.
        
        Validates: Requirements 2.3, 2.4
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        
        # Mock the invoke_model response to return a partial credit score
        mock_response = {
            'body': Mock()
        }
        
        # Create response body with a partial credit score (e.g., 75)
        response_body = {
            'output': {
                'message': {
                    'content': [
                        {'text': '75'}
                    ]
                }
            }
        }
        
        mock_response['body'].read = Mock(return_value=json.dumps(response_body).encode('utf-8'))
        mock_bedrock_client.invoke_model = Mock(return_value=mock_response)
        
        # Create scorer with mocked client
        scorer = OutcomeScorer(mock_bedrock_client)
        
        # Create run data with different states
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png"],
            "final_state": {"form_submitted": True, "status": "partial"},
            "expected_final_state": {"form_submitted": True, "status": "success"}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify Nova Lite was called
        mock_bedrock_client.invoke_model.assert_called_once()
        
        # Verify the call used the correct model ID
        call_args = mock_bedrock_client.invoke_model.call_args
        assert call_args[1]['modelId'] == "amazon.nova-2-lite-v1:0"
        
        # Verify the prompt includes both states
        body_str = call_args[1]['body']
        body_dict = json.loads(body_str)
        prompt = body_dict['messages'][0]['content']
        assert 'Expected State' in prompt
        assert 'Actual State' in prompt
        assert 'form_submitted' in prompt
        
        # Verify score is the partial credit value returned by Nova Lite
        assert result['score'] == 75.0, "Should return partial credit score from Nova Lite"
        
        # Verify details indicate partial match
        assert 'details' in result
        assert result['details']['match'] == 'partial'
        assert result['details']['expected'] == {"form_submitted": True, "status": "success"}
        assert result['details']['actual'] == {"form_submitted": True, "status": "partial"}
    
    def test_partial_match_with_completely_different_states(self):
        """
        Test with completely different states (should call Nova Lite).
        
        When states are completely different, Nova Lite should return a low score.
        
        Validates: Requirements 2.3, 2.4
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        
        # Mock the invoke_model response to return a low score
        mock_response = {
            'body': Mock()
        }
        
        # Create response body with a low score (e.g., 10)
        response_body = {
            'output': {
                'message': {
                    'content': [
                        {'text': '10'}
                    ]
                }
            }
        }
        
        mock_response['body'].read = Mock(return_value=json.dumps(response_body).encode('utf-8'))
        mock_bedrock_client.invoke_model = Mock(return_value=mock_response)
        
        # Create scorer with mocked client
        scorer = OutcomeScorer(mock_bedrock_client)
        
        # Create run data with completely different states
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png"],
            "final_state": {"error": "timeout", "status": "failed"},
            "expected_final_state": {"form_submitted": True, "status": "success"}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify Nova Lite was called
        mock_bedrock_client.invoke_model.assert_called_once()
        
        # Verify score is the low value returned by Nova Lite
        assert result['score'] == 10.0, "Should return low score for completely different states"
        
        # Verify details indicate partial match
        assert 'details' in result
        assert result['details']['match'] == 'partial'
    
    def test_scorer_name_returns_outcome(self):
        """
        Test that the scorer's name() method returns "Outcome".
        
        Validates: Requirements 6.3
        """
        mock_bedrock_client = Mock()
        scorer = OutcomeScorer(mock_bedrock_client)
        
        # Verify name
        assert scorer.name() == "Outcome"
    
    def test_score_return_structure(self):
        """
        Test that score() returns correct structure with score and details.
        
        Validates: Requirements 6.4
        """
        mock_bedrock_client = Mock()
        scorer = OutcomeScorer(mock_bedrock_client)
        
        # Create run data with no expected state (simplest case)
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png"],
            "final_state": {"form_submitted": True}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify structure
        assert isinstance(result, dict), "Result should be a dictionary"
        assert 'score' in result, "Result should contain 'score' key"
        assert 'details' in result, "Result should contain 'details' key"
        assert isinstance(result['score'], (int, float)), "Score should be numeric"
        assert isinstance(result['details'], dict), "Details should be a dictionary"
    
    def test_nova_lite_response_parsing_alternative_format(self):
        """
        Test that the scorer can parse Nova Lite responses in alternative formats.
        
        Some Nova Lite responses may use different JSON structures.
        
        Validates: Requirements 2.3, 2.4
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        
        # Mock the invoke_model response with alternative format (direct text field)
        mock_response = {
            'body': Mock()
        }
        
        # Create response body with alternative format
        response_body = {
            'output': {
                'text': '85'
            }
        }
        
        mock_response['body'].read = Mock(return_value=json.dumps(response_body).encode('utf-8'))
        mock_bedrock_client.invoke_model = Mock(return_value=mock_response)
        
        # Create scorer with mocked client
        scorer = OutcomeScorer(mock_bedrock_client)
        
        # Create run data with different states
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png"],
            "final_state": {"form_submitted": True, "status": "partial"},
            "expected_final_state": {"form_submitted": True, "status": "success"}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify score was parsed correctly from alternative format
        assert result['score'] == 85.0, "Should parse score from alternative response format"
    
    def test_nova_lite_score_clamping_above_100(self):
        """
        Test that scores above 100 from Nova Lite are clamped to 100.
        
        Validates: Requirements 2.4, 5.5
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        
        # Mock the invoke_model response to return a score above 100
        mock_response = {
            'body': Mock()
        }
        
        response_body = {
            'output': {
                'message': {
                    'content': [
                        {'text': '150'}
                    ]
                }
            }
        }
        
        mock_response['body'].read = Mock(return_value=json.dumps(response_body).encode('utf-8'))
        mock_bedrock_client.invoke_model = Mock(return_value=mock_response)
        
        # Create scorer with mocked client
        scorer = OutcomeScorer(mock_bedrock_client)
        
        # Create run data with different states
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png"],
            "final_state": {"form_submitted": True},
            "expected_final_state": {"form_submitted": True, "status": "success"}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify score is clamped to 100
        assert result['score'] == 100.0, "Score above 100 should be clamped to 100"
    
    def test_nova_lite_unparseable_response_returns_0(self):
        """
        Test that unparseable responses from Nova Lite return 0.
        
        When Nova Lite returns a response that cannot be parsed as a number,
        the scorer should return 0 as a safe fallback.
        
        Validates: Requirements 2.4, 5.5
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        
        # Mock the invoke_model response to return unparseable text
        mock_response = {
            'body': Mock()
        }
        
        response_body = {
            'output': {
                'message': {
                    'content': [
                        {'text': 'Unable to determine similarity'}
                    ]
                }
            }
        }
        
        mock_response['body'].read = Mock(return_value=json.dumps(response_body).encode('utf-8'))
        mock_bedrock_client.invoke_model = Mock(return_value=mock_response)
        
        # Create scorer with mocked client
        scorer = OutcomeScorer(mock_bedrock_client)
        
        # Create run data with different states
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png"],
            "final_state": {"error": "critical failure"},
            "expected_final_state": {"form_submitted": True, "status": "success"}
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify score is 0 for unparseable response
        assert result['score'] == 0.0, "Unparseable response should return 0"
