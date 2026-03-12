"""
Unit tests for VisualScorer.

These tests verify specific examples and edge cases for the VisualScorer class,
focusing on no expected screenshot, identical images, and different images scenarios.
"""

import json
import numpy as np
from unittest.mock import Mock
import pytest
from nova_reli.engine.scorers.visual import VisualScorer


class TestVisualScorer:
    """Unit tests for the VisualScorer class."""
    
    def test_no_expected_screenshot_returns_100(self):
        """
        Test with no expected screenshot (should return 100).
        
        When expected_final_screenshot is not provided, the VisualScorer should
        return a score of 100 since there's no visual expectation to validate.
        
        Validates: Requirements 4.3
        """
        # Create mock Bedrock client (should not be called)
        mock_bedrock_client = Mock()
        scorer = VisualScorer(mock_bedrock_client)
        
        # Create run data without expected_final_screenshot
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png", "step2.png", "step3.png"],
            "final_state": {"form_submitted": True}
            # Note: expected_final_screenshot is intentionally missing
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify score is 100
        assert result['score'] == 100.0, "No expected screenshot should return score of 100"
        
        # Verify details explain why
        assert 'details' in result
        assert result['details']['reason'] == "No expected screenshot provided"
        
        # Verify Nova Embeddings was NOT called
        mock_bedrock_client.invoke_model.assert_not_called()
    
    def test_identical_images_returns_100(self):
        """
        Test with identical images (should return 100).
        
        When the expected and actual screenshots are identical, the cosine
        similarity should be 1.0, resulting in a score of 100.
        
        Validates: Requirements 4.6
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        
        # Create a mock embedding (same for both images since they're identical)
        mock_embedding = [0.1] * 1024  # 1024-dimensional vector
        
        # Mock the invoke_model response to return the same embedding for both calls
        mock_response = {
            'body': Mock()
        }
        
        response_body = {
            'embedding': mock_embedding
        }
        
        mock_response['body'].read = Mock(return_value=json.dumps(response_body).encode('utf-8'))
        mock_bedrock_client.invoke_model = Mock(return_value=mock_response)
        
        # Create scorer with mocked client
        scorer = VisualScorer(mock_bedrock_client)
        
        # Create run data with expected screenshot
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png", "step2.png", "step3.png"],
            "final_state": {"form_submitted": True},
            "expected_final_screenshot": "expected_final.png",
            "screenshot_data": {
                "step1.png": b"fake_image_data_1",
                "step2.png": b"fake_image_data_2",
                "step3.png": b"fake_image_data_3",
                "expected_final.png": b"fake_image_data_3"  # Same as step3
            }
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify Nova Embeddings was called twice (once for each image)
        assert mock_bedrock_client.invoke_model.call_count == 2
        
        # Verify the calls used the correct model ID
        for call in mock_bedrock_client.invoke_model.call_args_list:
            assert call[1]['modelId'] == "amazon.nova-2-multimodal-embeddings-v1:0"
        
        # Verify score is 100 (identical embeddings have cosine similarity of 1.0)
        assert result['score'] == 100.0, "Identical images should return score of 100"
        
        # Verify details
        assert 'details' in result
        assert result['details']['similarity'] == 1.0
        assert result['details']['expected_screenshot'] == "expected_final.png"
        assert result['details']['actual_screenshot'] == "step3.png"
    
    def test_different_images_calls_nova_embeddings(self):
        """
        Test with different images (should call Nova Embeddings).
        
        When the expected and actual screenshots are different, the VisualScorer
        should invoke Nova Embeddings to compute visual similarity.
        
        Validates: Requirements 4.7
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        
        # Create different embeddings for the two images
        embedding1 = [0.5] * 512 + [0.0] * 512  # First half non-zero
        embedding2 = [0.0] * 512 + [0.5] * 512  # Second half non-zero
        
        # Mock the invoke_model response to return different embeddings
        call_count = [0]
        
        def mock_invoke_model(*args, **kwargs):
            mock_response = {'body': Mock()}
            call_count[0] += 1
            
            if call_count[0] == 1:
                response_body = {'embedding': embedding1}
            else:
                response_body = {'embedding': embedding2}
            
            mock_response['body'].read = Mock(return_value=json.dumps(response_body).encode('utf-8'))
            return mock_response
        
        mock_bedrock_client.invoke_model = Mock(side_effect=mock_invoke_model)
        
        # Create scorer with mocked client
        scorer = VisualScorer(mock_bedrock_client)
        
        # Create run data with different screenshots
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png", "step2.png", "step3.png"],
            "final_state": {"form_submitted": True},
            "expected_final_screenshot": "expected_final.png",
            "screenshot_data": {
                "step1.png": b"fake_image_data_1",
                "step2.png": b"fake_image_data_2",
                "step3.png": b"fake_image_data_3",
                "expected_final.png": b"fake_image_data_expected"
            }
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify Nova Embeddings was called twice
        assert mock_bedrock_client.invoke_model.call_count == 2
        
        # Verify the calls used the correct model ID
        for call in mock_bedrock_client.invoke_model.call_args_list:
            assert call[1]['modelId'] == "amazon.nova-2-multimodal-embeddings-v1:0"
        
        # Verify score is between 0 and 100
        assert 0.0 <= result['score'] <= 100.0, "Score should be between 0 and 100"
        
        # Verify score is 0 for orthogonal vectors (cosine similarity = 0)
        assert result['score'] == 0.0, "Orthogonal embeddings should have similarity of 0"
        
        # Verify details
        assert 'details' in result
        assert 'similarity' in result['details']
        assert result['details']['expected_screenshot'] == "expected_final.png"
        assert result['details']['actual_screenshot'] == "step3.png"
    
    def test_no_actual_screenshots_returns_0(self):
        """
        Test with no actual screenshots (should return 0).
        
        When the screenshots list is empty, the VisualScorer should return 0
        since there's no actual screenshot to compare.
        
        Validates: Requirements 4.1
        """
        # Create mock Bedrock client (should not be called)
        mock_bedrock_client = Mock()
        scorer = VisualScorer(mock_bedrock_client)
        
        # Create run data with expected screenshot but no actual screenshots
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": [],  # Empty screenshots list
            "final_state": {"form_submitted": True},
            "expected_final_screenshot": "expected_final.png",
            "screenshot_data": {
                "expected_final.png": b"fake_image_data_expected"
            }
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify score is 0
        assert result['score'] == 0.0, "No actual screenshots should return score of 0"
        
        # Verify details explain the error
        assert 'details' in result
        assert result['details']['error'] == "No actual screenshots found"
        
        # Verify Nova Embeddings was NOT called
        mock_bedrock_client.invoke_model.assert_not_called()
    
    def test_missing_screenshot_data_returns_0(self):
        """
        Test with missing screenshot data (should return 0).
        
        When screenshot_data is missing or doesn't contain the required images,
        the VisualScorer should return 0.
        
        Validates: Requirements 4.1
        """
        # Create mock Bedrock client (should not be called)
        mock_bedrock_client = Mock()
        scorer = VisualScorer(mock_bedrock_client)
        
        # Create run data with missing screenshot_data
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png", "step2.png", "step3.png"],
            "final_state": {"form_submitted": True},
            "expected_final_screenshot": "expected_final.png",
            "screenshot_data": {}  # Empty screenshot_data
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify score is 0
        assert result['score'] == 0.0, "Missing screenshot data should return score of 0"
        
        # Verify details explain the error
        assert 'details' in result
        assert result['details']['error'] == "Screenshot data not loaded"
        
        # Verify Nova Embeddings was NOT called
        mock_bedrock_client.invoke_model.assert_not_called()
    
    def test_scorer_name_returns_visual(self):
        """
        Test that the scorer's name() method returns "Visual".
        
        Validates: Requirements 6.3
        """
        mock_bedrock_client = Mock()
        scorer = VisualScorer(mock_bedrock_client)
        
        # Verify name
        assert scorer.name() == "Visual"
    
    def test_score_return_structure(self):
        """
        Test that score() returns correct structure with score and details.
        
        Validates: Requirements 6.4
        """
        mock_bedrock_client = Mock()
        scorer = VisualScorer(mock_bedrock_client)
        
        # Create run data with no expected screenshot (simplest case)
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
    
    def test_cosine_similarity_with_zero_vectors(self):
        """
        Test cosine similarity computation with zero vectors.
        
        When either vector is a zero vector, cosine similarity should return 0.0
        since the angle is undefined.
        
        Validates: Requirements 4.5
        """
        mock_bedrock_client = Mock()
        scorer = VisualScorer(mock_bedrock_client)
        
        # Test with zero vectors
        zero_vec = np.array([0.0] * 1024)
        normal_vec = np.array([0.5] * 1024)
        
        # Test zero vector as first argument
        similarity1 = scorer._cosine_similarity(zero_vec, normal_vec)
        assert similarity1 == 0.0, "Zero vector should return similarity of 0"
        
        # Test zero vector as second argument
        similarity2 = scorer._cosine_similarity(normal_vec, zero_vec)
        assert similarity2 == 0.0, "Zero vector should return similarity of 0"
        
        # Test both zero vectors
        similarity3 = scorer._cosine_similarity(zero_vec, zero_vec)
        assert similarity3 == 0.0, "Both zero vectors should return similarity of 0"
    
    def test_cosine_similarity_with_opposite_vectors(self):
        """
        Test cosine similarity computation with opposite vectors.
        
        When vectors point in opposite directions, cosine similarity should be -1.
        
        Validates: Requirements 4.5
        """
        mock_bedrock_client = Mock()
        scorer = VisualScorer(mock_bedrock_client)
        
        # Create opposite vectors
        vec1 = np.array([1.0, 0.0, 0.0])
        vec2 = np.array([-1.0, 0.0, 0.0])
        
        similarity = scorer._cosine_similarity(vec1, vec2)
        assert similarity == -1.0, "Opposite vectors should have similarity of -1"
    
    def test_cosine_similarity_with_perpendicular_vectors(self):
        """
        Test cosine similarity computation with perpendicular vectors.
        
        When vectors are perpendicular (orthogonal), cosine similarity should be 0.
        
        Validates: Requirements 4.5
        """
        mock_bedrock_client = Mock()
        scorer = VisualScorer(mock_bedrock_client)
        
        # Create perpendicular vectors
        vec1 = np.array([1.0, 0.0, 0.0])
        vec2 = np.array([0.0, 1.0, 0.0])
        
        similarity = scorer._cosine_similarity(vec1, vec2)
        assert similarity == 0.0, "Perpendicular vectors should have similarity of 0"
    
    def test_embedding_request_format(self):
        """
        Test that embedding requests are formatted correctly.
        
        Verifies that the request to Nova Embeddings includes the correct
        structure with base64-encoded image data.
        
        Validates: Requirements 4.4, 4.7
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        
        # Mock the invoke_model response
        mock_response = {
            'body': Mock()
        }
        
        response_body = {
            'embedding': [0.1] * 1024
        }
        
        mock_response['body'].read = Mock(return_value=json.dumps(response_body).encode('utf-8'))
        mock_bedrock_client.invoke_model = Mock(return_value=mock_response)
        
        # Create scorer with mocked client
        scorer = VisualScorer(mock_bedrock_client)
        
        # Create run data
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png"],
            "final_state": {"form_submitted": True},
            "expected_final_screenshot": "expected_final.png",
            "screenshot_data": {
                "step1.png": b"fake_image_data",
                "expected_final.png": b"fake_image_data"
            }
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify the request format
        call_args = mock_bedrock_client.invoke_model.call_args_list[0]
        body_str = call_args[1]['body']
        body_dict = json.loads(body_str)
        
        # Verify structure
        assert 'input' in body_dict
        assert 'image' in body_dict['input']
        assert 'format' in body_dict['input']['image']
        assert body_dict['input']['image']['format'] == 'png'
        assert 'source' in body_dict['input']['image']
        assert 'bytes' in body_dict['input']['image']['source']
        
        # Verify embedding config
        assert 'embeddingConfig' in body_dict
        assert body_dict['embeddingConfig']['outputEmbeddingLength'] == 1024
    
    def test_uses_last_screenshot_as_actual(self):
        """
        Test that the scorer uses the last screenshot from the list.
        
        The VisualScorer should compare the expected_final_screenshot against
        the last screenshot in the screenshots list.
        
        Validates: Requirements 4.2
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        
        # Mock the invoke_model response
        mock_response = {
            'body': Mock()
        }
        
        response_body = {
            'embedding': [0.1] * 1024
        }
        
        mock_response['body'].read = Mock(return_value=json.dumps(response_body).encode('utf-8'))
        mock_bedrock_client.invoke_model = Mock(return_value=mock_response)
        
        # Create scorer with mocked client
        scorer = VisualScorer(mock_bedrock_client)
        
        # Create run data with multiple screenshots
        run_data = {
            "task": "Complete a web form",
            "expected_steps": ["Navigate", "Fill", "Submit"],
            "actual_steps": ["Navigate", "Fill", "Submit"],
            "screenshots": ["step1.png", "step2.png", "step3.png", "final.png"],
            "final_state": {"form_submitted": True},
            "expected_final_screenshot": "expected_final.png",
            "screenshot_data": {
                "step1.png": b"fake_image_data_1",
                "step2.png": b"fake_image_data_2",
                "step3.png": b"fake_image_data_3",
                "final.png": b"fake_image_data_final",
                "expected_final.png": b"fake_image_data_expected"
            }
        }
        
        # Execute scorer
        result = scorer.score(run_data)
        
        # Verify that the last screenshot was used
        assert result['details']['actual_screenshot'] == "final.png"
        assert result['details']['expected_screenshot'] == "expected_final.png"
    
    def test_score_with_positive_similarity(self):
        """
        Test that scores are computed correctly from positive cosine similarity.
        
        For typical image embeddings, cosine similarity is positive (0 to 1),
        and the score should be between 0 and 100.
        
        Validates: Requirements 4.7
        """
        # Create mock Bedrock client
        mock_bedrock_client = Mock()
        
        # Test with positive similarity values (typical for image embeddings)
        test_cases = [
            ([1.0] * 1024, [1.0] * 1024, 100.0),  # Identical vectors (similarity = 1.0)
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.0),  # Perpendicular vectors (similarity = 0.0)
        ]
        
        for emb1, emb2, expected_score in test_cases:
            # Mock the invoke_model response
            call_count = [0]
            
            def mock_invoke_model(*args, **kwargs):
                mock_response = {'body': Mock()}
                call_count[0] += 1
                
                if call_count[0] == 1:
                    response_body = {'embedding': emb1}
                else:
                    response_body = {'embedding': emb2}
                
                mock_response['body'].read = Mock(return_value=json.dumps(response_body).encode('utf-8'))
                return mock_response
            
            mock_bedrock_client.invoke_model = Mock(side_effect=mock_invoke_model)
            
            # Create scorer with mocked client
            scorer = VisualScorer(mock_bedrock_client)
            
            # Create run data
            run_data = {
                "task": "Test score range",
                "expected_steps": ["Step"],
                "actual_steps": ["Step"],
                "screenshots": ["step1.png"],
                "final_state": {},
                "expected_final_screenshot": "expected.png",
                "screenshot_data": {
                    "step1.png": b"fake_data",
                    "expected.png": b"fake_data"
                }
            }
            
            # Execute scorer
            result = scorer.score(run_data)
            
            # Verify score matches expected value
            assert result['score'] == expected_score, f"Score {result['score']} should be {expected_score}"
