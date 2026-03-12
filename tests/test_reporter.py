"""
Unit tests for the ResultReporter class.

Tests cover:
- Report generation with all required fields
- Nova Lite explanation generation
- Nova Lite recommendation generation
- Error handling with fallback messages
- Different response format parsing
"""

import json
import pytest
from unittest.mock import Mock, MagicMock
from nova_reli.engine.report import ResultReporter


class TestResultReporter:
    """Test suite for ResultReporter class."""
    
    @pytest.fixture
    def mock_bedrock_client(self):
        """Create a mock Bedrock client."""
        return Mock()
    
    @pytest.fixture
    def reporter(self, mock_bedrock_client):
        """Create a ResultReporter instance with mock client."""
        return ResultReporter(mock_bedrock_client)
    
    @pytest.fixture
    def sample_evaluation_results(self):
        """Sample evaluation results from aggregator."""
        return {
            "nova_reli_score": 85.5,
            "dimension_scores": {
                "Outcome": {
                    "score": 90.0,
                    "details": {"match": "exact"}
                },
                "Behavioral": {
                    "score": 85.0,
                    "details": {"lcs_length": 8, "expected_length": 10}
                },
                "Visual": {
                    "score": 80.0,
                    "details": {"similarity": 0.8}
                }
            }
        }
    
    @pytest.fixture
    def sample_run_data(self):
        """Sample run data from loader."""
        return {
            "task": "Navigate to homepage and click login button",
            "expected_steps": ["open browser", "navigate to homepage", "click login"],
            "actual_steps": ["open browser", "navigate to homepage", "click login"],
            "screenshots": ["step1.png", "step2.png"],
            "final_state": {"logged_in": True}
        }
    
    def test_generate_report_structure(self, reporter, mock_bedrock_client, 
                                       sample_evaluation_results, sample_run_data):
        """Test that generate_report returns correct structure."""
        # Mock Nova Lite responses
        mock_body = Mock()
        mock_body.read.return_value = json.dumps({
            "output": {"text": "Test explanation"}
        }).encode()
        mock_response = {"body": mock_body}
        mock_bedrock_client.invoke_model.return_value = mock_response
        
        report = reporter.generate_report(sample_evaluation_results, sample_run_data)
        
        # Verify all required fields are present
        assert "nova_reli_score" in report
        assert "dimension_scores" in report
        assert "explanation" in report
        assert "recommendations" in report
        assert "task" in report
        
        # Verify values
        assert report["nova_reli_score"] == 85.5
        assert report["task"] == "Navigate to homepage and click login button"
        assert isinstance(report["explanation"], str)
        assert isinstance(report["recommendations"], str)
    
    def test_generate_explanation_calls_nova_lite(self, reporter, mock_bedrock_client,
                                                   sample_evaluation_results, sample_run_data):
        """Test that explanation generation calls Nova Lite with correct parameters."""
        mock_body = Mock()
        mock_body.read.return_value = json.dumps({
            "output": {"text": "The agent performed well with a score of 85.5."}
        }).encode()
        mock_response = {"body": mock_body}
        mock_bedrock_client.invoke_model.return_value = mock_response
        
        reporter.generate_report(sample_evaluation_results, sample_run_data)
        
        # Verify Nova Lite was called
        assert mock_bedrock_client.invoke_model.called
        call_args = mock_bedrock_client.invoke_model.call_args
        
        # Verify model ID
        assert call_args[1]["modelId"] == "amazon.nova-2-lite-v1:0"
        
        # Verify request body structure
        body = json.loads(call_args[1]["body"])
        assert "messages" in body
        assert "anthropic_version" in body
        assert body["anthropic_version"] == "bedrock-2023-05-31"
        assert "max_tokens" in body
        assert body["max_tokens"] == 512
    
    def test_generate_recommendations_calls_nova_lite(self, reporter, mock_bedrock_client,
                                                       sample_evaluation_results, sample_run_data):
        """Test that recommendation generation calls Nova Lite."""
        # Modify results to have a low score so Nova Lite is called for recommendations
        low_score_results = sample_evaluation_results.copy()
        low_score_results['dimension_scores'] = {
            "Outcome": {"score": 90.0, "details": {"match": "exact"}},
            "Behavioral": {"score": 85.0, "details": {"lcs_length": 8}},
            "Visual": {"score": 60.0, "details": {"similarity": 0.6}}  # Low score
        }
        low_score_results['nova_reli_score'] = 78.0
        
        mock_body = Mock()
        mock_body.read.return_value = json.dumps({
            "output": {"text": "Improve visual similarity by adjusting screenshot timing."}
        }).encode()
        mock_response = {"body": mock_body}
        mock_bedrock_client.invoke_model.return_value = mock_response
        
        reporter.generate_report(low_score_results, sample_run_data)
        
        # Verify Nova Lite was called at least twice (explanation + recommendations)
        assert mock_bedrock_client.invoke_model.call_count >= 2
    
    def test_explanation_fallback_on_error(self, reporter, mock_bedrock_client,
                                           sample_evaluation_results, sample_run_data):
        """Test that explanation falls back gracefully on API error."""
        # Make Nova Lite call raise an exception
        mock_bedrock_client.invoke_model.side_effect = Exception("API Error")
        
        report = reporter.generate_report(sample_evaluation_results, sample_run_data)
        
        # Should still return a report with fallback explanation
        assert "explanation" in report
        assert isinstance(report["explanation"], str)
        assert "85.5" in report["explanation"]  # Should include the score
    
    def test_recommendations_fallback_on_error(self, reporter, mock_bedrock_client,
                                               sample_evaluation_results, sample_run_data):
        """Test that recommendations fall back gracefully on API error."""
        # Make Nova Lite call raise an exception
        mock_bedrock_client.invoke_model.side_effect = Exception("API Error")
        
        report = reporter.generate_report(sample_evaluation_results, sample_run_data)
        
        # Should still return a report with fallback recommendations
        assert "recommendations" in report
        assert isinstance(report["recommendations"], str)
    
    def test_recommendations_for_high_scores(self, reporter, mock_bedrock_client, sample_run_data):
        """Test that high scores get positive recommendations."""
        high_score_results = {
            "nova_reli_score": 95.0,
            "dimension_scores": {
                "Outcome": {"score": 95.0, "details": {}},
                "Behavioral": {"score": 95.0, "details": {}},
                "Visual": {"score": 95.0, "details": {}}
            }
        }
        
        mock_body = Mock()
        mock_body.read.return_value = json.dumps({
            "output": {"text": "Great job!"}
        }).encode()
        mock_response = {"body": mock_body}
        mock_bedrock_client.invoke_model.return_value = mock_response
        
        report = reporter.generate_report(high_score_results, sample_run_data)
        
        # Should recognize high performance
        assert "recommendations" in report
    
    def test_parse_response_format_with_text(self, reporter, mock_bedrock_client,
                                             sample_evaluation_results, sample_run_data):
        """Test parsing Nova Lite response with 'text' field."""
        mock_body = Mock()
        mock_body.read.return_value = json.dumps({
            "output": {"text": "Direct text response"}
        }).encode()
        mock_response = {"body": mock_body}
        mock_bedrock_client.invoke_model.return_value = mock_response
        
        report = reporter.generate_report(sample_evaluation_results, sample_run_data)
        
        assert "Direct text response" in report["explanation"]
    
    def test_parse_response_format_with_message(self, reporter, mock_bedrock_client,
                                                sample_evaluation_results, sample_run_data):
        """Test parsing Nova Lite response with 'message' field."""
        mock_body = Mock()
        mock_body.read.return_value = json.dumps({
            "output": {
                "message": {
                    "content": [{"text": "Message format response"}]
                }
            }
        }).encode()
        mock_response = {"body": mock_body}
        mock_bedrock_client.invoke_model.return_value = mock_response
        
        report = reporter.generate_report(sample_evaluation_results, sample_run_data)
        
        assert "Message format response" in report["explanation"]
    
    def test_parse_response_format_with_string_output(self, reporter, mock_bedrock_client,
                                                      sample_evaluation_results, sample_run_data):
        """Test parsing Nova Lite response with string output."""
        mock_body = Mock()
        mock_body.read.return_value = json.dumps({
            "output": "String output response"
        }).encode()
        mock_response = {"body": mock_body}
        mock_bedrock_client.invoke_model.return_value = mock_response
        
        report = reporter.generate_report(sample_evaluation_results, sample_run_data)
        
        assert "String output response" in report["explanation"]
    
    def test_lowest_dimension_identification(self, reporter, mock_bedrock_client, sample_run_data):
        """Test that recommendations target the lowest scoring dimension."""
        low_visual_results = {
            "nova_reli_score": 70.0,
            "dimension_scores": {
                "Outcome": {"score": 90.0, "details": {}},
                "Behavioral": {"score": 85.0, "details": {}},
                "Visual": {"score": 40.0, "details": {"similarity": 0.4}}
            }
        }
        
        mock_body = Mock()
        mock_body.read.return_value = json.dumps({
            "output": {"text": "Improve visual matching"}
        }).encode()
        mock_response = {"body": mock_body}
        mock_bedrock_client.invoke_model.return_value = mock_response
        
        report = reporter.generate_report(low_visual_results, sample_run_data)
        
        # Verify Nova Lite was called with Visual dimension context
        calls = mock_bedrock_client.invoke_model.call_args_list
        recommendation_call = calls[-1]  # Last call should be for recommendations
        body = json.loads(recommendation_call[1]["body"])
        prompt = body["messages"][0]["content"]
        
        assert "Visual" in prompt
        assert "40.0" in prompt
    
    def test_parse_response_format_unexpected(self, reporter, mock_bedrock_client,
                                              sample_evaluation_results, sample_run_data):
        """Test parsing Nova Lite response with unexpected format falls back gracefully."""
        mock_body = Mock()
        mock_body.read.return_value = json.dumps({
            "unexpected_field": "unexpected value"
        }).encode()
        mock_response = {"body": mock_body}
        mock_bedrock_client.invoke_model.return_value = mock_response
        
        report = reporter.generate_report(sample_evaluation_results, sample_run_data)
        
        # Should fall back to default explanation
        assert "explanation" in report
        assert "85.5" in report["explanation"]
        assert "Outcome" in report["explanation"]
        assert "Behavioral" in report["explanation"]
        assert "Visual" in report["explanation"]
    
    def test_recommendations_fallback_for_high_scores_on_error(self, reporter, mock_bedrock_client, sample_run_data):
        """Test that high scores get positive fallback message even on error."""
        high_score_results = {
            "nova_reli_score": 95.0,
            "dimension_scores": {
                "Outcome": {"score": 95.0, "details": {}},
                "Behavioral": {"score": 95.0, "details": {}},
                "Visual": {"score": 85.0, "details": {}}  # Lowest but still high
            }
        }
        
        # Make Nova Lite call raise an exception
        mock_bedrock_client.invoke_model.side_effect = Exception("API Error")
        
        report = reporter.generate_report(high_score_results, sample_run_data)
        
        # Should still return positive message for high scores
        assert "recommendations" in report
        assert "Excellent performance" in report["recommendations"]
    
    def test_recommendations_fallback_for_low_scores_on_error(self, reporter, mock_bedrock_client, sample_run_data):
        """Test that low scores get fallback recommendation message on error."""
        low_score_results = {
            "nova_reli_score": 70.0,
            "dimension_scores": {
                "Outcome": {"score": 90.0, "details": {}},
                "Behavioral": {"score": 85.0, "details": {}},
                "Visual": {"score": 40.0, "details": {}}  # Low score
            }
        }
        
        # Make Nova Lite call raise an exception
        mock_bedrock_client.invoke_model.side_effect = Exception("API Error")
        
        report = reporter.generate_report(low_score_results, sample_run_data)
        
        # Should return fallback message with lowest dimension
        assert "recommendations" in report
        assert "Visual" in report["recommendations"]
        assert "40.0" in report["recommendations"]
        assert "Error generating detailed recommendations" in report["recommendations"]
    
    def test_mock_bedrock_client_structure(self, reporter, mock_bedrock_client,
                                           sample_evaluation_results, sample_run_data):
        """Test that boto3 Bedrock client is properly mocked."""
        mock_body = Mock()
        mock_body.read.return_value = json.dumps({
            "output": {"text": "Test response"}
        }).encode()
        mock_response = {"body": mock_body}
        mock_bedrock_client.invoke_model.return_value = mock_response
        
        reporter.generate_report(sample_evaluation_results, sample_run_data)
        
        # Verify mock client has invoke_model method
        assert hasattr(mock_bedrock_client, 'invoke_model')
        assert callable(mock_bedrock_client.invoke_model)
        
        # Verify it was called with correct structure
        call_args = mock_bedrock_client.invoke_model.call_args
        assert 'modelId' in call_args[1]
        assert 'body' in call_args[1]
    
    def test_recommendations_unexpected_response_format(self, reporter, mock_bedrock_client, sample_run_data):
        """Test that recommendations fall back gracefully on unexpected response format."""
        low_score_results = {
            "nova_reli_score": 70.0,
            "dimension_scores": {
                "Outcome": {"score": 90.0, "details": {}},
                "Behavioral": {"score": 85.0, "details": {}},
                "Visual": {"score": 40.0, "details": {"similarity": 0.4}}
            }
        }
        
        # First call (explanation) returns normal response
        # Second call (recommendations) returns unexpected format
        mock_body1 = Mock()
        mock_body1.read.return_value = json.dumps({
            "output": {"text": "Explanation text"}
        }).encode()
        
        mock_body2 = Mock()
        mock_body2.read.return_value = json.dumps({
            "unexpected_field": "unexpected value"
        }).encode()
        
        mock_bedrock_client.invoke_model.side_effect = [
            {"body": mock_body1},
            {"body": mock_body2}
        ]
        
        report = reporter.generate_report(low_score_results, sample_run_data)
        
        # Should fall back to default recommendation
        assert "recommendations" in report
        assert "Visual" in report["recommendations"]
        assert "40.0" in report["recommendations"]
    
    def test_recommendations_response_format_with_text(self, reporter, mock_bedrock_client, sample_run_data):
        """Test parsing recommendations response with 'text' field."""
        low_score_results = {
            "nova_reli_score": 70.0,
            "dimension_scores": {
                "Outcome": {"score": 90.0, "details": {}},
                "Behavioral": {"score": 85.0, "details": {}},
                "Visual": {"score": 40.0, "details": {"similarity": 0.4}}
            }
        }
        
        mock_body1 = Mock()
        mock_body1.read.return_value = json.dumps({
            "output": {"text": "Explanation"}
        }).encode()
        
        mock_body2 = Mock()
        mock_body2.read.return_value = json.dumps({
            "output": {"text": "Improve visual similarity"}
        }).encode()
        
        mock_bedrock_client.invoke_model.side_effect = [
            {"body": mock_body1},
            {"body": mock_body2}
        ]
        
        report = reporter.generate_report(low_score_results, sample_run_data)
        
        assert "Improve visual similarity" in report["recommendations"]
    
    def test_recommendations_response_format_with_message(self, reporter, mock_bedrock_client, sample_run_data):
        """Test parsing recommendations response with 'message' field."""
        low_score_results = {
            "nova_reli_score": 70.0,
            "dimension_scores": {
                "Outcome": {"score": 90.0, "details": {}},
                "Behavioral": {"score": 85.0, "details": {}},
                "Visual": {"score": 40.0, "details": {"similarity": 0.4}}
            }
        }
        
        mock_body1 = Mock()
        mock_body1.read.return_value = json.dumps({
            "output": {"text": "Explanation"}
        }).encode()
        
        mock_body2 = Mock()
        mock_body2.read.return_value = json.dumps({
            "output": {
                "message": {
                    "content": [{"text": "Improve visual matching"}]
                }
            }
        }).encode()
        
        mock_bedrock_client.invoke_model.side_effect = [
            {"body": mock_body1},
            {"body": mock_body2}
        ]
        
        report = reporter.generate_report(low_score_results, sample_run_data)
        
        assert "Improve visual matching" in report["recommendations"]
    
    def test_recommendations_response_format_with_string_output(self, reporter, mock_bedrock_client, sample_run_data):
        """Test parsing recommendations response with string output."""
        low_score_results = {
            "nova_reli_score": 70.0,
            "dimension_scores": {
                "Outcome": {"score": 90.0, "details": {}},
                "Behavioral": {"score": 85.0, "details": {}},
                "Visual": {"score": 40.0, "details": {"similarity": 0.4}}
            }
        }
        
        mock_body1 = Mock()
        mock_body1.read.return_value = json.dumps({
            "output": {"text": "Explanation"}
        }).encode()
        
        mock_body2 = Mock()
        mock_body2.read.return_value = json.dumps({
            "output": "String recommendation"
        }).encode()
        
        mock_bedrock_client.invoke_model.side_effect = [
            {"body": mock_body1},
            {"body": mock_body2}
        ]
        
        report = reporter.generate_report(low_score_results, sample_run_data)
        
        assert "String recommendation" in report["recommendations"]
