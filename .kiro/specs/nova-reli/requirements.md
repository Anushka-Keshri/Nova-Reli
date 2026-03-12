# Requirements Document

## Introduction

NovaReli is an AI agent reliability evaluation engine designed for the Amazon Nova AI Hackathon. The system ingests agent execution traces and produces an explainable NovaReli Score (0-100) that evaluates agent runs across three dimensions: Outcome Success (40%), Behavioral Correctness (30%), and Visual State Fidelity (30%). The engine leverages Amazon Nova models via AWS Bedrock for intelligent analysis, reasoning, and visual similarity scoring.

## Glossary

- **NovaReli_Engine**: The core evaluation system that processes agent execution traces
- **Run_Data**: A complete agent execution trace including steps, screenshots, and final state
- **NovaReli_Score**: A weighted composite score (0-100) representing overall agent reliability
- **Outcome_Scorer**: Component that evaluates final state achievement (40% weight)
- **Behavioral_Scorer**: Component that evaluates step sequence correctness (30% weight)
- **Visual_Scorer**: Component that evaluates screenshot similarity (30% weight)
- **Nova_Lite**: Amazon Nova 2 Lite model for reasoning and explanation generation
- **Nova_Embeddings**: Amazon Nova Multimodal Embeddings model for visual similarity
- **Execution_Trace**: Complete record of an agent run including steps and screenshots
- **LCS**: Longest Common Subsequence algorithm for sequence similarity
- **Streamlit_Dashboard**: Web-based visualization interface for evaluation results
- **CLI**: Command-line interface for running evaluations
- **BaseScorer**: Abstract interface that all scorer components must implement
- **Nova_Act**: Amazon's UI automation agent system that generates compatible traces

## Requirements

### Requirement 1: Amazon Nova Model Integration

**User Story:** As a hackathon participant, I want to use Amazon Nova models as core components, so that my submission meets the mandatory Nova integration requirements.

#### Acceptance Criteria

1. WHEN the system performs trajectory mismatch reasoning, THE NovaReli_Engine SHALL use Nova_Lite via AWS Bedrock
2. WHEN the system detects anomalies in agent behavior, THE NovaReli_Engine SHALL use Nova_Lite via AWS Bedrock
3. WHEN the system makes partial credit decisions, THE NovaReli_Engine SHALL use Nova_Lite via AWS Bedrock
4. WHEN the system generates natural language explanations, THE NovaReli_Engine SHALL use Nova_Lite via AWS Bedrock
5. WHEN the system generates improvement recommendations, THE NovaReli_Engine SHALL use Nova_Lite via AWS Bedrock
6. WHEN the system computes visual similarity between screenshots, THE Visual_Scorer SHALL use Nova_Embeddings via AWS Bedrock
7. WHEN the system converts screenshot images to embeddings, THE Visual_Scorer SHALL use Nova_Embeddings via AWS Bedrock
8. THE NovaReli_Engine SHALL use model ID "amazon.nova-2-lite-v1:0" for Nova_Lite invocations
9. THE NovaReli_Engine SHALL use model ID "amazon.nova-2-multimodal-embeddings-v1:0" for Nova_Embeddings invocations
10. THE NovaReli_Engine SHALL communicate with AWS Bedrock using the boto3 SDK
11. THE NovaReli_Engine SHALL make at least one Nova_Lite call per evaluation that directly influences a score, such as partial credit determination or anomaly analysis, not only for final explanation generation

### Requirement 2: Outcome Success Evaluation

**User Story:** As a developer evaluating agent reliability, I want to measure how well the agent achieved its intended final state, so that I can assess task completion quality.

#### Acceptance Criteria

1. WHEN evaluating a run, THE Outcome_Scorer SHALL compare expected_final_state against actual_final_state
2. WHEN the actual_final_state matches expected_final_state exactly, THE Outcome_Scorer SHALL return a score of 100
3. WHEN the actual_final_state partially matches expected_final_state, THE Outcome_Scorer SHALL use Nova_Lite to determine partial credit
4. WHEN the actual_final_state does not match expected_final_state, THE Outcome_Scorer SHALL return a score between 0 and 100 based on similarity
5. THE Outcome_Scorer SHALL contribute 40% weight to the final NovaReli_Score
6. THE Outcome_Scorer SHALL return details explaining the scoring rationale

### Requirement 3: Behavioral Correctness Evaluation

**User Story:** As a developer evaluating agent reliability, I want to measure how closely the agent followed the expected execution path, so that I can assess behavioral consistency.

#### Acceptance Criteria

1. WHEN evaluating a run, THE Behavioral_Scorer SHALL compare expected_steps against actual_steps
2. WHEN computing step similarity, THE Behavioral_Scorer SHALL use the Longest Common Subsequence (LCS) algorithm
3. WHEN expected_steps and actual_steps are identical, THE Behavioral_Scorer SHALL return a score of 100
4. WHEN actual_steps deviate from expected_steps, THE Behavioral_Scorer SHALL compute LCS similarity as (LCS_length / max(expected_length, actual_length)) * 100
5. THE Behavioral_Scorer SHALL contribute 30% weight to the final NovaReli_Score
6. THE Behavioral_Scorer SHALL return details including LCS length and deviation points

### Requirement 4: Visual State Fidelity Evaluation

**User Story:** As a developer evaluating agent reliability, I want to measure visual similarity between expected and actual screenshots, so that I can assess UI state correctness.

#### Acceptance Criteria

1. WHEN evaluating a run, THE Visual_Scorer SHALL process screenshots from the "screenshots" list
2. WHERE expected_final_screenshot is present in run data, THE Visual_Scorer SHALL compare the last actual screenshot against expected_final_screenshot
3. WHERE expected_final_screenshot is not present, THE Visual_Scorer SHALL return a default score of 100
4. WHEN converting screenshots to embeddings, THE Visual_Scorer SHALL use Nova_Embeddings
5. WHEN computing similarity between embeddings, THE Visual_Scorer SHALL use cosine similarity
6. WHEN screenshots are identical, THE Visual_Scorer SHALL return a score of 100
7. WHEN screenshots differ, THE Visual_Scorer SHALL return a score between 0 and 100 based on cosine similarity
8. THE Visual_Scorer SHALL contribute 30% weight to the final NovaReli_Score
9. THE Visual_Scorer SHALL return details including similarity score for the final screenshot comparison

### Requirement 5: Score Aggregation

**User Story:** As a developer evaluating agent reliability, I want a single composite score that reflects all evaluation dimensions, so that I can quickly assess overall agent quality.

#### Acceptance Criteria

1. WHEN all dimension scores are computed, THE NovaReli_Engine SHALL calculate the weighted NovaReli_Score
2. THE NovaReli_Engine SHALL apply 40% weight to Outcome_Scorer results
3. THE NovaReli_Engine SHALL apply 30% weight to Behavioral_Scorer results
4. THE NovaReli_Engine SHALL apply 30% weight to Visual_Scorer results
5. THE NovaReli_Score SHALL be a value between 0 and 100
6. WHEN any dimension scorer fails, THE NovaReli_Engine SHALL handle the error gracefully and report which dimension failed

### Requirement 6: Scorer Architecture

**User Story:** As a developer extending the evaluation system, I want a consistent scorer interface, so that I can add new evaluation dimensions easily.

#### Acceptance Criteria

1. THE NovaReli_Engine SHALL define a BaseScorer abstract class
2. THE BaseScorer SHALL require a score(run_data) method that returns a dictionary
3. THE BaseScorer SHALL require a name() method that returns a string identifier
4. THE score method SHALL return a dictionary with "score" (float) and "details" (dict) keys
5. THE Outcome_Scorer SHALL inherit from BaseScorer
6. THE Behavioral_Scorer SHALL inherit from BaseScorer
7. THE Visual_Scorer SHALL inherit from BaseScorer
8. WHEN a scorer is invoked, THE NovaReli_Engine SHALL call the score(run_data) method

### Requirement 7: Run Data Loading

**User Story:** As a developer evaluating agent runs, I want to load execution traces from disk, so that I can evaluate previously recorded agent sessions.

#### Acceptance Criteria

1. WHEN provided a run directory path, THE NovaReli_Engine SHALL load the run.json file
2. THE run.json file SHALL contain required fields: task (string), expected_steps (list), actual_steps (list), screenshots (list of filenames), and final_state (object)
3. THE run.json file MAY contain optional fields: expected_final_state (object) and expected_final_screenshot (filename)
4. WHEN loading screenshots, THE NovaReli_Engine SHALL read PNG files from the run directory
5. WHEN a required file is missing, THE NovaReli_Engine SHALL return a descriptive error message
6. WHEN run.json is malformed, THE NovaReli_Engine SHALL return a descriptive error message
7. THE NovaReli_Engine SHALL validate that all referenced screenshot files exist

### Requirement 8: Command-Line Interface

**User Story:** As a developer evaluating agent runs, I want to run evaluations from the command line, so that I can integrate NovaReli into automated workflows.

#### Acceptance Criteria

1. WHEN invoked with "python main.py <run_directory>", THE CLI SHALL load the specified run
2. WHEN evaluation completes, THE CLI SHALL print the Outcome Score to stdout
3. WHEN evaluation completes, THE CLI SHALL print the Behavioral Score to stdout
4. WHEN evaluation completes, THE CLI SHALL print the Visual Score to stdout
5. WHEN evaluation completes, THE CLI SHALL print the NovaReli_Score to stdout
6. WHEN evaluation completes, THE CLI SHALL launch the Streamlit_Dashboard
7. WHEN the run directory does not exist, THE CLI SHALL print an error message and exit with non-zero status
8. WHEN evaluation fails, THE CLI SHALL print an error message and exit with non-zero status

### Requirement 9: Streamlit Dashboard Visualization

**User Story:** As a developer evaluating agent runs, I want a visual dashboard showing evaluation results, so that I can understand agent performance at a glance.

#### Acceptance Criteria

1. WHEN the dashboard loads, THE Streamlit_Dashboard SHALL display a NovaReli_Score gauge
2. THE NovaReli_Score gauge SHALL show green color for scores 80-100
3. THE NovaReli_Score gauge SHALL show yellow color for scores 50-79
4. THE NovaReli_Score gauge SHALL show red color for scores below 50
5. WHEN displaying dimension breakdown, THE Streamlit_Dashboard SHALL show three progress bars for Outcome, Behavioral, and Visual scores
6. WHEN displaying screenshots, THE Streamlit_Dashboard SHALL show a carousel or grid of actual screenshots from the run
7. WHERE expected_final_screenshot is present, THE Streamlit_Dashboard SHALL show a side-by-side comparison of expected vs actual final screenshot
8. WHERE expected_final_screenshot is present, THE Streamlit_Dashboard SHALL overlay the similarity score on the comparison
9. WHEN displaying explanations, THE Streamlit_Dashboard SHALL show Nova_Lite generated natural language explanations
10. WHEN displaying recommendations, THE Streamlit_Dashboard SHALL show Nova_Lite generated improvement suggestions

### Requirement 10: Project Structure

**User Story:** As a developer working with NovaReli, I want a clean modular architecture, so that I can navigate and extend the codebase easily.

#### Acceptance Criteria

1. THE NovaReli_Engine SHALL organize code in a nova_reli/ directory
2. THE nova_reli/ directory SHALL contain an engine/ subdirectory
3. THE engine/ subdirectory SHALL contain engine.py, loader.py, aggregator.py, and report.py modules
4. THE engine/ subdirectory SHALL contain a scorers/ subdirectory
5. THE scorers/ subdirectory SHALL contain base.py, outcome.py, behavioral.py, and visual.py modules
6. THE NovaReli_Engine SHALL provide a runs/ directory for storing execution traces
7. THE NovaReli_Engine SHALL provide main.py as the CLI entry point
8. THE NovaReli_Engine SHALL provide dashboard.py as the Streamlit dashboard entry point
9. THE NovaReli_Engine SHALL provide requirements.txt listing all Python dependencies
10. THE NovaReli_Engine SHALL provide README.md with usage instructions

### Requirement 11: Example Data

**User Story:** As a hackathon judge or developer testing NovaReli, I want example runs included, so that I can immediately see the system in action.

#### Acceptance Criteria

1. THE NovaReli_Engine SHALL include at least two example runs in the runs/ directory
2. WHEN an example run is provided, THE run directory SHALL contain a run.json file
3. THE run.json file SHALL include realistic task descriptions, expected_steps, actual_steps, screenshot references, and final states
4. WHEN an example run includes screenshots, THE run directory SHALL contain PNG files for each referenced screenshot
5. THE example screenshots SHALL be realistic dummy images representing UI states
6. THE example runs SHALL demonstrate both high-scoring and low-scoring scenarios

### Requirement 12: Nova Act Compatibility

**User Story:** As a developer using Nova Act for UI automation, I want NovaReli to evaluate my Nova Act runs, so that I can assess my agent's reliability.

#### Acceptance Criteria

1. WHEN a run is generated by Nova_Act, THE NovaReli_Engine SHALL accept the trace format
2. THE NovaReli_Engine SHALL support Nova_Act workflow log structure
3. WHEN Nova_Act trace fields differ from standard format, THE NovaReli_Engine SHALL map fields appropriately
4. THE NovaReli_Engine SHALL document Nova_Act compatibility in README.md

### Requirement 13: Explainability and Transparency

**User Story:** As a developer evaluating agent runs, I want detailed explanations for scores, so that I can understand what went wrong and how to improve.

#### Acceptance Criteria

1. WHEN generating explanations, THE NovaReli_Engine SHALL use Nova_Lite to produce natural language descriptions
2. WHEN a dimension score is low, THE NovaReli_Engine SHALL explain which specific aspects failed
3. WHEN behavioral deviations occur, THE NovaReli_Engine SHALL identify which steps diverged from expectations
4. WHEN visual similarity is low, THE NovaReli_Engine SHALL identify which screenshots differed most
5. WHEN generating recommendations, THE NovaReli_Engine SHALL use Nova_Lite to suggest specific improvements
6. THE explanations SHALL be included in the dashboard Nova Explanation Panel

### Requirement 14: Error Handling and Robustness

**User Story:** As a developer using NovaReli, I want clear error messages when things go wrong, so that I can quickly diagnose and fix issues.

#### Acceptance Criteria

1. WHEN AWS credentials are missing or invalid, THE NovaReli_Engine SHALL return a descriptive error message
2. WHEN AWS Bedrock API calls fail, THE NovaReli_Engine SHALL return a descriptive error message
3. WHEN screenshot files are missing, THE NovaReli_Engine SHALL return a descriptive error message indicating which files are missing
4. WHEN run.json is malformed, THE NovaReli_Engine SHALL return a descriptive error message indicating the parsing error
5. WHEN Nova model invocation fails, THE NovaReli_Engine SHALL return a descriptive error message including the model ID and error details
6. WHEN an unexpected error occurs, THE NovaReli_Engine SHALL log the full stack trace for debugging

### Requirement 15: Documentation and Usability

**User Story:** As a hackathon judge or new user, I want clear documentation, so that I can quickly understand and run NovaReli.

#### Acceptance Criteria

1. THE README.md SHALL include a project overview describing NovaReli's purpose
2. THE README.md SHALL include installation instructions with requirements.txt
3. THE README.md SHALL include usage instructions for the CLI
4. THE README.md SHALL include usage instructions for the Streamlit dashboard
5. THE README.md SHALL include AWS credentials setup instructions
6. THE README.md SHALL include example commands for running evaluations
7. THE code SHALL include comments explaining Nova model usage at each invocation point
8. THE code SHALL include docstrings for all public classes and methods
