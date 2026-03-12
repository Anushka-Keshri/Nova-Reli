"""
NovaReli Engine orchestrator module.

This module defines the NovaReliEngine class, which serves as the main entry
point for the evaluation system. It coordinates the entire evaluation pipeline:
loading run data, executing scorers, aggregating results, and generating reports.
The engine handles errors gracefully and provides descriptive error messages.
"""

import boto3
import os
from typing import Dict, Any
from dotenv import load_dotenv
from nova_reli.engine.loader import RunLoader
from nova_reli.engine.scorers.outcome import OutcomeScorer
from nova_reli.engine.scorers.behavioral import BehavioralScorer
from nova_reli.engine.scorers.visual import VisualScorer
from nova_reli.engine.aggregator import ScoreAggregator
from nova_reli.engine.report import ResultReporter


class NovaReliEngine:
    """
    Main orchestrator for the NovaReli evaluation pipeline.
    
    The NovaReliEngine coordinates all components of the evaluation system:
    - RunLoader: Loads and validates run data from disk
    - Scorers: Evaluate outcome, behavioral, and visual dimensions
    - ScoreAggregator: Computes weighted NovaReli Score
    - ResultReporter: Generates explanations and recommendations
    
    The engine initializes all components with appropriate dependencies
    (AWS Bedrock client) and provides a single evaluate() method that
    executes the complete pipeline with comprehensive error handling.
    
    Usage:
        >>> engine = NovaReliEngine()
        >>> result = engine.evaluate('runs/run_1')
        >>> print(result['nova_reli_score'])
        85.5
    """
    
    def __init__(self):
        """
        Initialize the NovaReli Engine with all required components.
        
        This method:
        1. Loads AWS credentials from .env file if present (optional)
        2. Creates a boto3 Bedrock Runtime client for Nova model invocations
        3. Initializes the RunLoader for loading execution traces
        4. Initializes all three scorers (Outcome, Behavioral, Visual)
        5. Initializes the ScoreAggregator with the scorer list
        6. Initializes the ResultReporter for generating explanations
        
        AWS Credentials are loaded in the following order:
        1. Environment variables (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)
        2. .env file in project root (if present)
        3. ~/.aws/credentials file
        4. IAM role (for EC2/Lambda)
        
        The Bedrock client is configured for us-east-1 region where Nova
        models are available. All scorers receive the same client instance
        for making API calls to Amazon Nova Lite and Nova Multimodal Embeddings.
        """
        # Load environment variables from .env file if present
        # This is optional - credentials can also come from environment variables
        # or ~/.aws/credentials file
        load_dotenv()
        
        # Initialize boto3 Bedrock Runtime client
        # Region: us-east-1 (where Nova models are available)
        # Credentials are loaded automatically from environment or AWS config
        self.bedrock_client = boto3.client('bedrock-runtime', region_name='us-east-1')
        
        # Initialize RunLoader for loading execution traces
        self.loader = RunLoader()
        
        # Initialize all three scorers with Bedrock client
        # Each scorer uses Nova models for intelligent analysis:
        # - OutcomeScorer: Uses Nova Lite for partial credit determination
        # - BehavioralScorer: Uses LCS algorithm (no Nova calls currently)
        # - VisualScorer: Uses Nova Multimodal Embeddings for visual similarity
        self.scorers = [
            OutcomeScorer(self.bedrock_client),
            BehavioralScorer(self.bedrock_client),
            VisualScorer(self.bedrock_client)
        ]
        
        # Initialize ScoreAggregator with scorers list
        # Applies weights: Outcome 40%, Behavioral 30%, Visual 30%
        self.aggregator = ScoreAggregator(self.scorers)
        
        # Initialize ResultReporter with Bedrock client
        # Uses Nova Lite for generating explanations and recommendations
        self.reporter = ResultReporter(self.bedrock_client)
    
    def evaluate(self, run_dir: str) -> Dict[str, Any]:
        """
        Run complete evaluation pipeline on a run directory.
        
        This method orchestrates the entire evaluation process:
        1. Load run data from disk (run.json and screenshots)
        2. Execute all scorers to evaluate each dimension
        3. Aggregate scores into weighted NovaReli Score
        4. Generate explanations and recommendations using Nova Lite
        5. Return comprehensive report with all results
        
        The method includes comprehensive error handling for common failure
        modes: missing files, malformed data, AWS API errors, and unexpected
        exceptions. All errors are caught and returned as descriptive error
        dictionaries rather than raising exceptions.
        
        Args:
            run_dir: Path to directory containing run.json and screenshot files
        
        Returns:
            Dictionary with evaluation results:
                - nova_reli_score (float): Weighted composite score (0-100)
                - dimension_scores (Dict): Breakdown by dimension
                - explanation (str): Nova Lite generated explanation
                - recommendations (str): Nova Lite generated suggestions
                - task (str): Original task description
            
            OR error dictionary if evaluation fails:
                - error (str): Descriptive error message
        
        Example:
            >>> engine = NovaReliEngine()
            >>> result = engine.evaluate('runs/run_1')
            >>> if 'error' in result:
            ...     print(f"Evaluation failed: {result['error']}")
            ... else:
            ...     print(f"NovaReli Score: {result['nova_reli_score']:.1f}")
        """
        try:
            # Step 1: Load run data from disk
            # Raises FileNotFoundError if run.json or screenshots are missing
            # Raises ValueError if run.json is malformed or missing required fields
            run_data = self.loader.load(run_dir)
            
            # Step 2: Score all dimensions and aggregate results
            # Each scorer evaluates its dimension (Outcome, Behavioral, Visual)
            # Aggregator applies weights and computes final NovaReli Score
            evaluation_results = self.aggregator.aggregate(run_data)
            
            # Step 3: Generate report with explanations and recommendations
            # Uses Nova Lite to produce natural language insights
            report = self.reporter.generate_report(evaluation_results, run_data)
            
            return report
            
        except FileNotFoundError as e:
            # Handle missing files (run.json or screenshots)
            return {
                "error": f"File not found: {str(e)}"
            }
        
        except ValueError as e:
            # Handle malformed data (invalid JSON or missing required fields)
            return {
                "error": f"Invalid data: {str(e)}"
            }
        
        except Exception as e:
            # Handle any other unexpected errors (AWS API failures, etc.)
            return {
                "error": f"Evaluation failed: {str(e)}"
            }
