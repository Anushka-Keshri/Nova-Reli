"""
Visual scorer for NovaReli evaluation engine.

This module implements the VisualScorer class, which evaluates visual similarity
between expected and actual screenshots using Amazon Nova Multimodal Embeddings
via AWS Bedrock. It computes cosine similarity between image embeddings to
determine how closely the actual final screenshot matches the expected one.
"""

import json
import base64
import numpy as np
from typing import Dict, Any
from nova_reli.engine.scorers.base import BaseScorer


class VisualScorer(BaseScorer):
    """
    Evaluates visual similarity between expected and actual screenshots.
    
    The VisualScorer compares the expected_final_screenshot against the last
    actual screenshot from the run data. It uses Amazon Nova Multimodal Embeddings
    to convert images to vector representations, then computes cosine similarity
    to determine visual fidelity. Returns a score of 100 when no expected
    screenshot is provided or when screenshots are visually identical.
    
    This scorer contributes 30% weight to the final NovaReli Score.
    """
    
    def __init__(self, bedrock_client):
        """
        Initialize the VisualScorer with a Bedrock client.
        
        Args:
            bedrock_client: boto3 bedrock-runtime client for invoking Nova models
        """
        self.bedrock_client = bedrock_client
    
    def score(self, run_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate visual similarity and return a score with details.
        
        Algorithm:
        1. Check if expected_final_screenshot is provided
        2. If not provided, return 100 (no visual expectation)
        3. Get the last screenshot from the screenshots list
        4. Convert both screenshots to embeddings using Nova Multimodal Embeddings
        5. Compute cosine similarity between embeddings
        6. Convert similarity to 0-100 score
        
        Args:
            run_data: Dictionary containing agent execution trace
        
        Returns:
            Dictionary with:
                - score (float): 0-100 representing visual similarity
                - details (Dict): Information about screenshot comparison
        """
        expected_screenshot = run_data.get('expected_final_screenshot')
        
        # No expected screenshot provided - nothing to validate
        if expected_screenshot is None:
            return {
                "score": 100.0,
                "details": {"reason": "No expected screenshot provided"}
            }
        
        screenshots = run_data.get('screenshots', [])
        if not screenshots:
            return {
                "score": 0.0,
                "details": {"error": "No actual screenshots found"}
            }
        
        # Get last actual screenshot
        actual_screenshot = screenshots[-1]
        
        # Load image data
        screenshot_data = run_data.get('screenshot_data', {})
        expected_img = screenshot_data.get(expected_screenshot)
        actual_img = screenshot_data.get(actual_screenshot)
        
        if expected_img is None or actual_img is None:
            return {
                "score": 0.0,
                "details": {"error": "Screenshot data not loaded"}
            }
        
        # Compute embeddings and similarity
        similarity = self._compute_visual_similarity(expected_img, actual_img)
        score = similarity * 100  # Convert to 0-100 scale
        
        return {
            "score": score,
            "details": {
                "similarity": similarity,
                "expected_screenshot": expected_screenshot,
                "actual_screenshot": actual_screenshot
            }
        }
    
    def _compute_visual_similarity(self, img1_bytes: bytes, img2_bytes: bytes) -> float:
        """
        Compute visual similarity between two images using embeddings.
        
        This method converts both images to embeddings using Amazon Nova
        Multimodal Embeddings, then computes cosine similarity between
        the embedding vectors to determine visual similarity.
        
        Args:
            img1_bytes: First image as bytes (PNG format)
            img2_bytes: Second image as bytes (PNG format)
        
        Returns:
            float: Cosine similarity between 0 and 1 (1 = identical)
        """
        # Convert images to embeddings using Nova Multimodal Embeddings
        emb1 = self._get_embedding(img1_bytes)
        emb2 = self._get_embedding(img2_bytes)
        
        # Compute cosine similarity
        return self._cosine_similarity(emb1, emb2)
    
    def _get_embedding(self, image_bytes: bytes) -> np.ndarray:
        """
        Convert an image to an embedding vector using Nova Multimodal Embeddings.
        
        This method invokes Amazon Nova Multimodal Embeddings via AWS Bedrock
        to generate a 1024-dimensional vector representation of the image.
        The embedding captures visual features that can be compared using
        cosine similarity.
        
        This satisfies Requirement 1.7: Converting screenshots to embeddings
        using Nova Embeddings via AWS Bedrock.
        
        Args:
            image_bytes: Image data as bytes (PNG format)
        
        Returns:
            np.ndarray: 1024-dimensional embedding vector
        """
        # Encode image to base64 for API transmission
        image_b64 = base64.b64encode(image_bytes).decode('utf-8')
        
        # Invoke Nova Multimodal Embeddings via Bedrock
        # Model: amazon.nova-2-multimodal-embeddings-v1:0 (Requirement 1.9)
        response = self.bedrock_client.invoke_model(
            modelId="amazon.nova-2-multimodal-embeddings-v1:0",
            body=json.dumps({
                "input": {
                    "image": {
                        "format": "png",
                        "source": {"bytes": image_b64}
                    }
                },
                "embeddingConfig": {"outputEmbeddingLength": 1024}
            })
        )
        
        # Parse response and extract embedding
        result = json.loads(response['body'].read())
        embedding = result['embedding']
        return np.array(embedding)
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Compute cosine similarity between two vectors.
        
        Cosine similarity measures the cosine of the angle between two vectors,
        producing a value between -1 and 1. For embeddings, values closer to 1
        indicate higher similarity. The formula is:
        
            similarity = (vec1 · vec2) / (||vec1|| * ||vec2||)
        
        Edge case: If either vector has zero norm (zero vector), returns 0.0
        to indicate no similarity, as the angle is undefined.
        
        Args:
            vec1: First embedding vector
            vec2: Second embedding vector
        
        Returns:
            float: Cosine similarity between -1 and 1 (typically 0 to 1 for embeddings)
        """
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        # Handle edge case: zero vectors have undefined angle, return 0 similarity
        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def name(self) -> str:
        """
        Return the scorer's name identifier.
        
        Returns:
            str: "Visual"
        """
        return "Visual"
