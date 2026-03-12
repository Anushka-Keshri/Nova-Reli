# Implementation Plan: NovaReli - AI Agent Reliability Evaluation Engine

## Overview

This implementation plan breaks down the NovaReli evaluation engine into discrete coding tasks. The approach follows a bottom-up strategy: build core components first (scorers, loader), then integrate them (aggregator, reporter, engine), and finally add user interfaces (CLI, dashboard). Each task builds on previous work, with testing integrated throughout to catch errors early.

## Tasks

- [x] 1. Set up project structure and base interfaces
  - Create directory structure: nova_reli/engine/, nova_reli/engine/scorers/, runs/, tests/
  - Create all __init__.py files for Python packages
  - Create requirements.txt with boto3, numpy, streamlit, Pillow, pytest, hypothesis
  - Create .gitignore for Python projects
  - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5, 10.9_

- [ ] 2. Implement BaseScorer interface
  - [x] 2.1 Create engine/scorers/base.py with BaseScorer abstract class
    - Define abstract methods: score(run_data) and name()
    - Add type hints for Dict[str, Any] return type
    - Add docstrings explaining the interface contract
    - _Requirements: 6.1, 6.2, 6.3, 6.4_

- [ ] 3. Implement RunLoader
  - [x] 3.1 Create engine/loader.py with RunLoader class
    - Implement load(run_dir) method
    - Validate run.json exists and is valid JSON
    - Validate required fields: task, expected_steps, actual_steps, screenshots, final_state
    - Load screenshot PNG files into screenshot_data dictionary
    - Raise FileNotFoundError for missing files with descriptive messages
    - Raise ValueError for missing required fields with descriptive messages
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7_
  
  - [x] 3.2 Write property test for required schema fields
    - **Property 6: Required Schema Fields**
    - **Validates: Requirements 7.2**
  
  - [x] 3.3 Write property test for screenshot file validation
    - **Property 7: Screenshot File Validation**
    - **Validates: Requirements 7.7**
  
  - [x] 3.4 Write property test for error handling on missing files
    - **Property 8: Error Handling for Missing Files**
    - **Validates: Requirements 7.5, 14.1**
  
  - [x] 3.5 Write property test for error handling on malformed JSON
    - **Property 9: Error Handling for Malformed JSON**
    - **Validates: Requirements 7.6, 14.4**
  
  - [x] 3.6 Write unit tests for RunLoader
    - Test loading valid run.json with all required fields
    - Test loading run.json with optional fields present
    - Test error when run.json is missing
    - Test error when required fields are missing
    - Test error when screenshot files are missing
    - _Requirements: 7.1, 7.2, 7.5, 7.6, 7.7_

- [x] 4. Checkpoint - Ensure loader tests pass
  - Run pytest on loader tests
  - Verify all error cases are handled correctly
  - Ask the user if questions arise

- [ ] 5. Implement OutcomeScorer
  - [x] 5.1 Create engine/scorers/outcome.py with OutcomeScorer class
    - Inherit from BaseScorer
    - Implement __init__(self, bedrock_client)
    - Implement score(run_data) method
    - Handle case when expected_final_state is None (return 100)
    - Handle exact match case (return 100)
    - Implement _compute_partial_credit using Nova Lite for partial matches
    - Use model ID "amazon.nova-2-lite-v1:0"
    - Include anthropic_version and max_tokens in API call
    - Parse response safely with fallback for different response formats
    - Implement name() method returning "Outcome"
    - _Requirements: 1.1, 1.3, 1.8, 1.11, 2.1, 2.2, 2.3, 2.4, 2.6_
  
  - [x] 5.2 Write property test for score range validity
    - **Property 2: Score Range Validity** (OutcomeScorer portion)
    - **Validates: Requirements 2.4, 5.5**
  
  - [x] 5.3 Write unit tests for OutcomeScorer
    - Test with exact state match (should return 100)
    - Test with no expected state (should return 100)
    - Test with partial match (should call Nova Lite)
    - Mock boto3 Bedrock client for tests
    - _Requirements: 2.2, 2.3, 2.4_

- [ ] 6. Implement BehavioralScorer
  - [x] 6.1 Create engine/scorers/behavioral.py with BehavioralScorer class
    - Inherit from BaseScorer
    - Add imports: from typing import Dict, Any, List
    - Implement __init__(self, bedrock_client)
    - Implement score(run_data) method
    - Handle case when expected_steps is empty (return 100)
    - Implement _compute_lcs_length using dynamic programming
    - Calculate similarity as (LCS_length / max(expected_length, actual_length)) * 100
    - Implement _find_deviations to identify missing steps
    - Implement name() method returning "Behavioral"
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.6_
  
  - [x] 6.2 Write property test for LCS similarity formula
    - **Property 4: LCS Similarity Formula**
    - **Validates: Requirements 3.2, 3.4**
  
  - [x] 6.3 Write unit tests for BehavioralScorer
    - Test with identical steps (should return 100)
    - Test with completely different steps (should return low score)
    - Test with empty expected steps (should return 100)
    - Test LCS computation with known sequences
    - _Requirements: 3.3, 3.4_

- [ ] 7. Implement VisualScorer
  - [x] 7.1 Create engine/scorers/visual.py with VisualScorer class
    - Inherit from BaseScorer
    - Add imports: numpy, base64, json
    - Implement __init__(self, bedrock_client)
    - Implement score(run_data) method
    - Handle case when expected_final_screenshot is None (return 100)
    - Get last screenshot from screenshots list
    - Implement _compute_visual_similarity using embeddings
    - Implement _get_embedding using Nova Multimodal Embeddings
    - Use model ID "amazon.nova-2-multimodal-embeddings-v1:0"
    - Use correct API format: input.image.format, input.image.source.bytes
    - Implement _cosine_similarity using numpy
    - Convert similarity to 0-100 score
    - Implement name() method returning "Visual"
    - _Requirements: 1.6, 1.7, 1.9, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7, 4.9_
  
  - [x] 7.2 Write property test for cosine similarity range
    - **Property 5: Cosine Similarity Range**
    - **Validates: Requirements 4.5, 4.7**
  
  - [x] 7.3 Write unit tests for VisualScorer
    - Test with no expected screenshot (should return 100)
    - Test with identical images (should return 100)
    - Test with different images (should call Nova Embeddings)
    - Mock boto3 Bedrock client for tests
    - _Requirements: 4.3, 4.6, 4.7_

- [x] 8. Checkpoint - Ensure all scorer tests pass
  - Run pytest on all scorer tests
  - Verify Nova API calls are correctly formatted
  - Ask the user if questions arise

- [x] 9. Implement ScoreAggregator
  - [x] 9.1 Create engine/aggregator.py with ScoreAggregator class
    - Implement __init__(self, scorers: List[BaseScorer])
    - Define weights dictionary: Outcome 0.40, Behavioral 0.30, Visual 0.30
    - Implement aggregate(run_data) method
    - Iterate through all scorers and call score(run_data)
    - Catch exceptions from individual scorers
    - Assign score of 0.0 to failed scorers with error details
    - Compute weighted NovaReli Score
    - Return dictionary with nova_reli_score and dimension_scores
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6_
  
  - [x] 9.2 Write property test for score aggregation formula
    - **Property 1: Score Aggregation Formula**
    - **Validates: Requirements 2.5, 3.5, 4.8, 5.2, 5.3, 5.4**
  
  - [x] 9.3 Write property test for graceful scorer failure
    - **Property 10: Graceful Scorer Failure**
    - **Validates: Requirements 5.6, 14.6**
  
  - [x] 9.4 Write unit tests for ScoreAggregator
    - Test aggregation with all scorers returning 100 (should return 100)
    - Test aggregation with mixed scores (should apply correct weights)
    - Test aggregation when one scorer fails (should handle gracefully)
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.6_

- [x] 10. Implement ResultReporter
  - [x] 10.1 Create engine/report.py with ResultReporter class
    - Implement __init__(self, bedrock_client)
    - Implement generate_report(evaluation_results, run_data) method
    - Implement _generate_explanation using Nova Lite
    - Implement _generate_recommendations using Nova Lite
    - Use model ID "amazon.nova-2-lite-v1:0"
    - Include anthropic_version and max_tokens in API calls
    - Parse responses safely with fallback for different formats
    - Return dictionary with nova_reli_score, dimension_scores, explanation, recommendations, task
    - _Requirements: 1.4, 1.5, 1.8, 13.1, 13.2, 13.3, 13.4, 13.5_
  
  - [x] 10.2 Write unit tests for ResultReporter
    - Test explanation generation calls Nova Lite
    - Test recommendation generation calls Nova Lite
    - Test report includes all required fields
    - Mock boto3 Bedrock client for tests
    - _Requirements: 13.1, 13.5_

- [x] 11. Implement NovaReliEngine orchestrator
  - [x] 11.1 Create engine/engine.py with NovaReliEngine class
    - Implement __init__ method
    - Initialize boto3 bedrock-runtime client with region us-east-1
    - Initialize RunLoader
    - Initialize all three scorers (Outcome, Behavioral, Visual) with bedrock_client
    - Initialize ScoreAggregator with scorers list
    - Initialize ResultReporter with bedrock_client
    - Implement evaluate(run_dir) method
    - Call loader.load(run_dir)
    - Call aggregator.aggregate(run_data)
    - Call reporter.generate_report(evaluation_results, run_data)
    - Wrap in try-except for FileNotFoundError, ValueError, and general Exception
    - Return error dictionary with descriptive messages
    - _Requirements: 1.10, 5.1, 14.1, 14.2, 14.3, 14.4, 14.5, 14.6_
  
  - [x] 11.2 Write integration tests for NovaReliEngine
    - Test complete evaluation pipeline with example runs
    - Test error handling for missing files
    - Test error handling for malformed data
    - Mock AWS Bedrock for tests
    - _Requirements: 5.1, 14.1, 14.4_

- [x] 12. Checkpoint - Ensure engine integration tests pass
  - Run pytest on all tests
  - Verify end-to-end evaluation flow works
  - Ask the user if questions arise

- [x] 13. Create example run data
  - [x] 13.1 Create runs/run_1/ directory with high-scoring example
    - Create run.json with task, expected_steps, actual_steps, screenshots list, final_state
    - Include expected_final_state and expected_final_screenshot
    - Generate realistic dummy screenshots: step1.png, step2.png, expected_final.png
    - Use Pillow to create simple colored rectangles with text labels
    - Ensure steps mostly match for high behavioral score
    - Ensure final states match for high outcome score
    - _Requirements: 11.1, 11.2, 11.3, 11.4, 11.5_
  
  - [x] 13.2 Create runs/run_2/ directory with low-scoring example
    - Create run.json with task, expected_steps, actual_steps, screenshots list, final_state
    - Include expected_final_state and expected_final_screenshot
    - Generate realistic dummy screenshots: step1.png, step2.png
    - Ensure steps deviate significantly for low behavioral score
    - Ensure final states differ for low outcome score
    - _Requirements: 11.1, 11.2, 11.3, 11.4, 11.6_

- [x] 14. Implement CLI interface
  - [x] 14.1 Create main.py with CLI entry point
    - Parse command-line arguments for run directory path
    - Instantiate NovaReliEngine
    - Call engine.evaluate(run_dir)
    - Handle error responses and print to stderr
    - Print Outcome Score, Behavioral Score, Visual Score, NovaReli Score to stdout
    - Format output clearly with labels
    - Exit with non-zero status on errors
    - Launch Streamlit dashboard with subprocess: streamlit run dashboard.py
    - Pass run directory as query parameter or environment variable
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 8.7, 8.8_
  
  - [x] 14.2 Write unit tests for CLI
    - Test CLI with valid run directory
    - Test CLI with non-existent directory (should exit with error)
    - Test CLI output format includes all scores
    - Mock subprocess call for Streamlit launch
    - _Requirements: 8.1, 8.7, 8.8_

- [x] 15. Implement Streamlit dashboard
  - [x] 15.1 Create dashboard.py with Streamlit interface
    - Get run directory from query params or environment variable
    - Instantiate NovaReliEngine and run evaluation
    - Display NovaReli Score gauge using st.metric or custom component
    - Color gauge: green (80-100), yellow (50-79), red (0-49)
    - Display dimension breakdown with three progress bars using st.progress
    - Display screenshot gallery using st.image in columns or carousel
    - If expected_final_screenshot exists, show side-by-side comparison
    - Overlay similarity score on comparison
    - Display Nova explanation in expandable section
    - Display Nova recommendations in expandable section
    - Add error handling for evaluation failures
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.8, 9.9, 9.10_

- [x] 16. Create documentation
  - [x] 16.1 Create README.md with comprehensive documentation
    - Add project overview describing NovaReli's purpose
    - Add installation instructions: pip install -r requirements.txt
    - Add AWS credentials setup instructions (environment variables, ~/.aws/credentials)
    - Add usage instructions for CLI: python main.py runs/run_1
    - Add usage instructions for dashboard: streamlit run dashboard.py
    - Add example commands for running evaluations
    - Add section on Nova Act compatibility
    - Add section explaining the three evaluation dimensions
    - Add section on interpreting NovaReli Scores
    - Add troubleshooting section for common errors
    - _Requirements: 15.1, 15.2, 15.3, 15.4, 15.5, 15.6, 12.4_
  
  - [x] 16.2 Add code comments explaining Nova usage
    - Add comments at each Nova Lite invocation point explaining purpose
    - Add comments at Nova Embeddings invocation explaining purpose
    - Add comments explaining model IDs and why they're used
    - Add comments explaining API request/response formats
    - _Requirements: 15.7_
  
  - [x] 16.3 Add docstrings to all public classes and methods
    - Add module-level docstrings to all Python files
    - Add class-level docstrings explaining purpose and usage
    - Add method-level docstrings with Args, Returns, Raises sections
    - Use Google-style or NumPy-style docstring format
    - _Requirements: 15.8_

- [x] 16.4 Add optional AWS credentials loading support and clear setup documentation
  - Create .env.example file in project root with placeholder values only (do NOT use real credentials)
  - Add python-dotenv to requirements.txt
  - Update engine.py to optionally load credentials from .env file using python-dotenv
  - Update README.md with clear AWS credentials setup section explaining three options: environment variables, ~/.aws/credentials, and .env file
  - Add .env to .gitignore to prevent accidental credential commits
  - _Requirements: 15.2, 15.5_

- [x] 17. Final checkpoint - End-to-end validation
  - Run complete evaluation on both example runs
  - Verify CLI prints all scores correctly
  - Verify dashboard launches and displays all components
  - Verify Nova API calls are working (requires AWS credentials)
  - Run full test suite with pytest
  - Check test coverage with pytest-cov
  - Ask the user if questions arise

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation throughout development
- Property tests validate universal correctness properties with 100+ iterations
- Unit tests validate specific examples and edge cases
- AWS credentials are required for Nova API integration (can be mocked for testing)
- Example runs use dummy screenshots generated with Pillow for demonstration
