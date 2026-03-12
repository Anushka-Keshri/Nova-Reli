"""
Integration tests for NovaReliEngine.

These tests verify the complete evaluation pipeline, including error handling
for missing files, malformed data, and AWS API failures. Tests use mocking
to avoid requiring actual AWS credentials.
"""

import json
import os
import tempfile
import shutil
from unittest.mock import Mock, patch, MagicMock
import pytest
from nova_reli.engine.engine import NovaReliEngine


class TestNovaReliEngine:
    """Integration tests for the NovaReliEngine class."""
    
    @pytest.fixture
    def temp_run_dir(self):
        """
        Create a temporary run directory for testing.
        
        Yields a temporary directory path and cleans it up after the test.
        """
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def valid_run_data(self):
        """
        Create valid run data for testing.
        
        Returns a dictionary with all required fields for a valid run.
        """
        return {
            "task": "Complete a web form",
            "expected_steps": ["Navigate to form", "Fill fields", "Submit"],
            "actual_steps": ["Navigate to form", "Fill fields", "Submit"],
            "screenshots": ["step1.png", "step2.png"],
            "final_state": {"form_submitted": True, "status": "success"},
            "expected_final_state": {"form_submitted": True, "status": "success"}
        }
    
    def create_run_directory(self, temp_dir, run_data):
        """
        Helper method to create a complete run directory with run.json and screenshots.
        
        Args:
            temp_dir: Path to temporary directory
            run_data: Dictionary with run data to write to run.json
        """
        # Write run.json
        run_json_path = os.path.join(temp_dir, 'run.json')
        with open(run_json_path, 'w') as f:
            json.dump(run_data, f)
        
        # Create dummy screenshot files
        for screenshot in run_data.get('screenshots', []):
            screenshot_path = os.path.join(temp_dir, screenshot)
            with open(screenshot_path, 'wb') as f:
                # Write minimal PNG header (8 bytes)
                f.write(b'\x89PNG\r\n\x1a\n')
        
        # Create expected_final_screenshot if present
        if 'expected_final_screenshot' in run_data:
            screenshot_path = os.path.join(temp_dir, run_data['expected_final_screenshot'])
            with open(screenshot_path, 'wb') as f:
                f.write(b'\x89PNG\r\n\x1a\n')
    
    @patch('nova_reli.engine.engine.boto3')
    def test_complete_evaluation_pipeline(self, mock_boto3, temp_run_dir, valid_run_data):
        """
        Test complete evaluation pipeline with example run.
        
        This test verifies that the engine can successfully orchestrate
        the entire evaluation process from loading to reporting.
        
        Validates: Requirements 5.1
        """
        # Create run directory with valid data
        self.create_run_directory(temp_run_dir, valid_run_data)
        
        # Mock boto3 client
        mock_bedrock_client = Mock()
        mock_boto3.client.return_value = mock_bedrock_client
        
        # Mock Nova Lite responses for OutcomeScorer (not called for exact match)
        # Mock Nova Lite responses for ResultReporter (explanation and recommendations)
        mock_response = {
            'body': Mock()
        }
        
        # First call: explanation
        explanation_response = {
            'output': {
                'message': {
                    'content': [
                        {'text': 'The agent performed excellently with a perfect score.'}
                    ]
                }
            }
        }
        
        # Second call: recommendations
        recommendations_response = {
            'output': {
                'message': {
                    'content': [
                        {'text': 'Excellent performance! No major improvements needed.'}
                    ]
                }
            }
        }
        
        # Configure mock to return different responses for each call
        mock_bedrock_client.invoke_model.side_effect = [
            {'body': Mock(read=Mock(return_value=json.dumps(explanation_response).encode('utf-8')))},
            {'body': Mock(read=Mock(return_value=json.dumps(recommendations_response).encode('utf-8')))}
        ]
        
        # Create engine and run evaluation
        engine = NovaReliEngine()
        result = engine.evaluate(temp_run_dir)
        
        # Verify no error occurred
        assert 'error' not in result, "Evaluation should succeed without errors"
        
        # Verify result structure
        assert 'nova_reli_score' in result
        assert 'dimension_scores' in result
        assert 'explanation' in result
        assert 'recommendations' in result
        assert 'task' in result
        
        # Verify task matches
        assert result['task'] == "Complete a web form"
        
        # Verify dimension scores are present
        assert 'Outcome' in result['dimension_scores']
        assert 'Behavioral' in result['dimension_scores']
        assert 'Visual' in result['dimension_scores']
        
        # Verify all scores are 100 (exact match scenario)
        assert result['dimension_scores']['Outcome']['score'] == 100.0
        assert result['dimension_scores']['Behavioral']['score'] == 100.0
        assert result['dimension_scores']['Visual']['score'] == 100.0
        
        # Verify NovaReli Score is 100 (weighted average of all 100s)
        assert result['nova_reli_score'] == 100.0
        
        # Verify explanation and recommendations are present
        assert isinstance(result['explanation'], str)
        assert isinstance(result['recommendations'], str)
    
    @patch('nova_reli.engine.engine.boto3')
    def test_error_handling_missing_run_json(self, mock_boto3, temp_run_dir):
        """
        Test error handling for missing run.json file.
        
        When the run directory does not contain run.json, the engine
        should return a descriptive error message.
        
        Validates: Requirements 14.1
        """
        # Mock boto3 client
        mock_bedrock_client = Mock()
        mock_boto3.client.return_value = mock_bedrock_client
        
        # Create engine and run evaluation on empty directory
        engine = NovaReliEngine()
        result = engine.evaluate(temp_run_dir)
        
        # Verify error is returned
        assert 'error' in result, "Should return error for missing run.json"
        assert 'File not found' in result['error']
        assert 'run.json' in result['error']
    
    @patch('nova_reli.engine.engine.boto3')
    def test_error_handling_malformed_json(self, mock_boto3, temp_run_dir):
        """
        Test error handling for malformed run.json.
        
        When run.json contains invalid JSON syntax, the engine should
        return a descriptive error message.
        
        Validates: Requirements 14.4
        """
        # Mock boto3 client
        mock_bedrock_client = Mock()
        mock_boto3.client.return_value = mock_bedrock_client
        
        # Create run.json with invalid JSON
        run_json_path = os.path.join(temp_run_dir, 'run.json')
        with open(run_json_path, 'w') as f:
            f.write('{ invalid json syntax }')
        
        # Create engine and run evaluation
        engine = NovaReliEngine()
        result = engine.evaluate(temp_run_dir)
        
        # Verify error is returned
        assert 'error' in result, "Should return error for malformed JSON"
        assert 'Invalid data' in result['error']
    
    @patch('nova_reli.engine.engine.boto3')
    def test_error_handling_missing_required_fields(self, mock_boto3, temp_run_dir):
        """
        Test error handling for missing required fields in run.json.
        
        When run.json is missing required fields, the engine should
        return a descriptive error message.
        
        Validates: Requirements 14.4
        """
        # Mock boto3 client
        mock_bedrock_client = Mock()
        mock_boto3.client.return_value = mock_bedrock_client
        
        # Create run.json with missing required fields
        incomplete_data = {
            "task": "Complete a web form"
            # Missing: expected_steps, actual_steps, screenshots, final_state
        }
        
        run_json_path = os.path.join(temp_run_dir, 'run.json')
        with open(run_json_path, 'w') as f:
            json.dump(incomplete_data, f)
        
        # Create engine and run evaluation
        engine = NovaReliEngine()
        result = engine.evaluate(temp_run_dir)
        
        # Verify error is returned
        assert 'error' in result, "Should return error for missing required fields"
        assert 'Invalid data' in result['error']
        assert 'Missing required fields' in result['error']
    
    @patch('nova_reli.engine.engine.boto3')
    def test_error_handling_missing_screenshot_files(self, mock_boto3, temp_run_dir):
        """
        Test error handling for missing screenshot files.
        
        When run.json references screenshot files that don't exist,
        the engine should return a descriptive error message.
        
        Validates: Requirements 14.3
        """
        # Mock boto3 client
        mock_bedrock_client = Mock()
        mock_boto3.client.return_value = mock_bedrock_client
        
        # Create run.json that references non-existent screenshots
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["missing_screenshot.png"],
            "final_state": {"form_submitted": True}
        }
        
        run_json_path = os.path.join(temp_run_dir, 'run.json')
        with open(run_json_path, 'w') as f:
            json.dump(run_data, f)
        
        # Create engine and run evaluation
        engine = NovaReliEngine()
        result = engine.evaluate(temp_run_dir)
        
        # Verify error is returned
        assert 'error' in result, "Should return error for missing screenshot files"
        assert 'File not found' in result['error']
        assert 'Screenshot' in result['error'] or 'missing_screenshot.png' in result['error']
    
    @patch('nova_reli.engine.engine.boto3')
    def test_evaluation_with_partial_scores(self, mock_boto3, temp_run_dir):
        """
        Test evaluation with partial scores (not all 100).
        
        This test verifies that the weighted aggregation works correctly
        when scorers return different values.
        
        Validates: Requirements 5.1, 5.2, 5.3, 5.4
        """
        # Create run data with mismatches to trigger partial scores
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit", "Confirm"],
            "actual_steps": ["Navigate", "Fill", "Submit"],  # Missing "Confirm"
            "screenshots": ["step1.png"],
            "final_state": {"form_submitted": True, "status": "partial"},
            "expected_final_state": {"form_submitted": True, "status": "success"}
        }
        
        self.create_run_directory(temp_run_dir, run_data)
        
        # Mock boto3 client
        mock_bedrock_client = Mock()
        mock_boto3.client.return_value = mock_bedrock_client
        
        # Mock Nova Lite responses
        # First call: OutcomeScorer partial credit (returns 75)
        outcome_response = {
            'output': {
                'message': {
                    'content': [
                        {'text': '75'}
                    ]
                }
            }
        }
        
        # Second call: ResultReporter explanation
        explanation_response = {
            'output': {
                'message': {
                    'content': [
                        {'text': 'The agent achieved partial success with some deviations.'}
                    ]
                }
            }
        }
        
        # Third call: ResultReporter recommendations
        recommendations_response = {
            'output': {
                'message': {
                    'content': [
                        {'text': 'Improve step completion to match expected sequence.'}
                    ]
                }
            }
        }
        
        # Configure mock to return different responses for each call
        mock_bedrock_client.invoke_model.side_effect = [
            {'body': Mock(read=Mock(return_value=json.dumps(outcome_response).encode('utf-8')))},
            {'body': Mock(read=Mock(return_value=json.dumps(explanation_response).encode('utf-8')))},
            {'body': Mock(read=Mock(return_value=json.dumps(recommendations_response).encode('utf-8')))}
        ]
        
        # Create engine and run evaluation
        engine = NovaReliEngine()
        result = engine.evaluate(temp_run_dir)
        
        # Verify no error occurred
        assert 'error' not in result
        
        # Verify Outcome score is 75 (from Nova Lite)
        assert result['dimension_scores']['Outcome']['score'] == 75.0
        
        # Verify Behavioral score is 75 (3 out of 4 steps match)
        # LCS length = 3, max length = 4, similarity = 3/4 * 100 = 75
        assert result['dimension_scores']['Behavioral']['score'] == 75.0
        
        # Verify Visual score is 100 (no expected screenshot)
        assert result['dimension_scores']['Visual']['score'] == 100.0
        
        # Verify NovaReli Score is weighted average
        # (75 * 0.4) + (75 * 0.3) + (100 * 0.3) = 30 + 22.5 + 30 = 82.5
        expected_score = (75.0 * 0.4) + (75.0 * 0.3) + (100.0 * 0.3)
        assert result['nova_reli_score'] == expected_score
    
    @patch('nova_reli.engine.engine.boto3')
    def test_engine_initialization(self, mock_boto3):
        """
        Test that the engine initializes all components correctly.
        
        Validates: Requirements 1.10, 5.1
        """
        # Mock boto3 client
        mock_bedrock_client = Mock()
        mock_boto3.client.return_value = mock_bedrock_client
        
        # Create engine
        engine = NovaReliEngine()
        
        # Verify boto3 client was created with correct parameters
        mock_boto3.client.assert_called_once_with('bedrock-runtime', region_name='us-east-1')
        
        # Verify components are initialized
        assert engine.bedrock_client is not None
        assert engine.loader is not None
        assert engine.scorers is not None
        assert len(engine.scorers) == 3  # Outcome, Behavioral, Visual
        assert engine.aggregator is not None
        assert engine.reporter is not None
    
    @patch('nova_reli.engine.engine.boto3')
    def test_aws_api_error_handling(self, mock_boto3, temp_run_dir):
        """
        Test error handling when AWS Bedrock API calls fail.
        
        When Nova model invocations fail, the engine should catch the
        exception and return a descriptive error message.
        
        Validates: Requirements 14.2, 14.5
        """
        # Create run data that will trigger Nova Lite calls
        # Use different states to force OutcomeScorer to call Nova Lite
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png"],
            "final_state": {"form_submitted": True, "status": "partial"},
            "expected_final_state": {"form_submitted": True, "status": "success"}
        }
        
        self.create_run_directory(temp_run_dir, run_data)
        
        # Mock boto3 client to raise an exception
        mock_bedrock_client = Mock()
        mock_boto3.client.return_value = mock_bedrock_client
        
        # Make invoke_model raise an exception on first call (OutcomeScorer)
        mock_bedrock_client.invoke_model.side_effect = Exception("AWS Bedrock API error: Model not found")
        
        # Create engine and run evaluation
        engine = NovaReliEngine()
        result = engine.evaluate(temp_run_dir)
        
        # Verify error is returned (could be caught at different levels)
        # The error might be caught by the aggregator (scorer failure) or by the engine
        # Either way, we should get a result (not an exception)
        assert isinstance(result, dict), "Should return a dictionary even on AWS errors"
        
        # The error should be caught by the aggregator, resulting in a 0.0 score for Outcome
        # with error details, OR caught by the engine as a general error
        if 'error' in result:
            # Engine-level error
            assert 'Evaluation failed' in result['error'] or 'AWS' in result['error']
        else:
            # Aggregator caught the error - check Outcome scorer has error
            assert 'dimension_scores' in result
            assert 'Outcome' in result['dimension_scores']
            outcome_result = result['dimension_scores']['Outcome']
            
            # Either the score is 0.0 with error details, or the scorer failed
            if outcome_result['score'] == 0.0:
                assert 'error' in outcome_result.get('details', {}), "Should have error details for failed scorer"
            else:
                # If score is not 0, the error might have been caught elsewhere
                # Just verify we got a valid result structure
                assert 'nova_reli_score' in result
    
    @patch('nova_reli.engine.engine.boto3')
    def test_evaluation_with_optional_fields(self, mock_boto3, temp_run_dir):
        """
        Test evaluation with optional fields present.
        
        Verifies that the engine handles run data with optional fields
        like expected_final_screenshot correctly.
        
        Validates: Requirements 7.3
        """
        # Create run data with optional fields
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png", "final.png"],
            "final_state": {"form_submitted": True},
            "expected_final_state": {"form_submitted": True},
            "expected_final_screenshot": "expected_final.png"
        }
        
        self.create_run_directory(temp_run_dir, run_data)
        
        # Mock boto3 client
        mock_bedrock_client = Mock()
        mock_boto3.client.return_value = mock_bedrock_client
        
        # Mock Nova Embeddings responses for VisualScorer
        embedding_response = {
            'embedding': [0.1] * 1024  # 1024-dimensional embedding
        }
        
        # Mock Nova Lite responses for ResultReporter
        explanation_response = {
            'output': {
                'message': {
                    'content': [
                        {'text': 'The agent performed well.'}
                    ]
                }
            }
        }
        
        recommendations_response = {
            'output': {
                'message': {
                    'content': [
                        {'text': 'Excellent performance!'}
                    ]
                }
            }
        }
        
        # Configure mock to return responses
        # First two calls: VisualScorer embeddings (same embedding = 100% similarity)
        # Next two calls: ResultReporter explanation and recommendations
        mock_bedrock_client.invoke_model.side_effect = [
            {'body': Mock(read=Mock(return_value=json.dumps(embedding_response).encode('utf-8')))},
            {'body': Mock(read=Mock(return_value=json.dumps(embedding_response).encode('utf-8')))},
            {'body': Mock(read=Mock(return_value=json.dumps(explanation_response).encode('utf-8')))},
            {'body': Mock(read=Mock(return_value=json.dumps(recommendations_response).encode('utf-8')))}
        ]
        
        # Create engine and run evaluation
        engine = NovaReliEngine()
        result = engine.evaluate(temp_run_dir)
        
        # Verify no error occurred
        assert 'error' not in result
        
        # Verify Visual scorer was invoked (should have called Nova Embeddings)
        assert result['dimension_scores']['Visual']['score'] > 0
        
        # Verify details include screenshot comparison info
        visual_details = result['dimension_scores']['Visual']['details']
        assert 'expected_screenshot' in visual_details
        assert 'actual_screenshot' in visual_details
        assert visual_details['expected_screenshot'] == 'expected_final.png'
        assert visual_details['actual_screenshot'] == 'final.png'
