# Design Document: NovaReli - AI Agent Reliability Evaluation Engine

## Overview

NovaReli is a Python-based evaluation engine that analyzes AI agent execution traces and produces an explainable reliability score. The system follows a modular scorer architecture where each evaluation dimension (Outcome, Behavioral, Visual) is implemented as an independent scorer component. All scorers inherit from a common BaseScorer interface and return structured results that are aggregated into a final NovaReli Score.

The engine integrates Amazon Nova models via AWS Bedrock for intelligent analysis:
- Nova 2 Lite for reasoning, partial credit decisions, and explanation generation
- Nova Multimodal Embeddings for visual similarity scoring

The system provides both a CLI for automated workflows and a Streamlit dashboard for interactive visualization.

## Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         CLI / Dashboard                      │
│                         (main.py / dashboard.py)             │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                    NovaReli Engine                           │
│                    (engine/engine.py)                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   Loader     │  │  Aggregator  │  │   Reporter   │     │
│  │ (loader.py)  │  │(aggregator.py)│  │ (report.py)  │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                    Scorer Components                         │
│                    (engine/scorers/)                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │   Outcome    │  │  Behavioral  │  │    Visual    │     │
│  │  Scorer      │  │   Scorer     │  │   Scorer     │     │
│  │(outcome.py)  │  │(behavioral.py)│  │ (visual.py)  │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                    AWS Bedrock (boto3)                       │
│  ┌──────────────────────────┐  ┌──────────────────────┐    │
│  │   Nova 2 Lite            │  │  Nova Multimodal     │    │
│  │   (Reasoning & Explain)  │  │  Embeddings          │    │
│  └──────────────────────────┘  └──────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
```

### Component Responsibilities

**Loader (loader.py)**
- Load run.json from disk
- Validate JSON schema
- Load screenshot PNG files
- Return structured run_data dictionary

**Aggregator (aggregator.py)**
- Instantiate all scorer components
- Invoke each scorer with run_data
- Apply weights (Outcome: 40%, Behavioral: 30%, Visual: 30%)
- Compute final NovaReli Score
- Collect all scorer details

**Reporter (report.py)**
- Format evaluation results for display
- Generate Nova Lite explanations
- Generate Nova Lite recommendations
- Prepare data for dashboard visualization

**Engine (engine.py)**
- Orchestrate the evaluation pipeline
- Coordinate Loader → Scorers → Aggregator → Reporter
- Handle errors and exceptions
- Provide public API for CLI and dashboard

## Components and Interfaces

### BaseScorer Interface

```python
from abc import ABC, abstractmethod
from typing import Dict, Any

class BaseScorer(ABC):
    """Abstract base class for all scorer components."""
    
    @abstractmethod
    def score(self, run_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate a run and return a score with details.
        
        Args:
            run_data: Dictionary containing:
                - task: str
                - expected_steps: List[str]
                - actual_steps: List[str]
                - screenshots: List[str] (filenames)
                - final_state: Dict[str, Any]
                - expected_final_state: Optional[Dict[str, Any]]
                - expected_final_screenshot: Optional[str]
                - screenshot_data: Dict[str, bytes] (loaded image data)
        
        Returns:
            Dictionary with:
                - score: float (0-100)
                - details: Dict[str, Any] (scorer-specific information)
        """
        pass
    
    @abstractmethod
    def name(self) -> str:
        """Return the scorer's name identifier."""
        pass
```

### OutcomeScorer

**Purpose:** Evaluate how well the agent achieved its intended final state.

**Algorithm:**
1. Extract expected_final_state and actual final_state from run_data
2. If expected_final_state is not provided, return score of 100 (no expectation to validate)
3. If states match exactly (deep equality), return score of 100
4. If states differ, invoke Nova Lite for partial credit analysis:
   - Prompt: "Compare these two states and determine similarity (0-100): Expected: {expected}, Actual: {actual}"
   - Parse Nova Lite response to extract numeric score
5. Return score and details including state comparison

**Nova Integration Point:**
- Uses Nova Lite (amazon.nova-2-lite-v1:0) for partial credit determination
- This satisfies Requirement 1.11 (Nova call that influences score)

```python
class OutcomeScorer(BaseScorer):
    def __init__(self, bedrock_client):
        self.bedrock_client = bedrock_client
    
    def score(self, run_data: Dict[str, Any]) -> Dict[str, Any]:
        expected = run_data.get('expected_final_state')
        actual = run_data.get('final_state')
        
        if expected is None:
            return {"score": 100.0, "details": {"reason": "No expected state provided"}}
        
        if expected == actual:
            return {"score": 100.0, "details": {"match": "exact"}}
        
        # Use Nova Lite for partial credit
        score = self._compute_partial_credit(expected, actual)
        return {
            "score": score,
            "details": {
                "expected": expected,
                "actual": actual,
                "match": "partial"
            }
        }
    
    def _compute_partial_credit(self, expected, actual) -> float:
        # Invoke Nova Lite via Bedrock
        prompt = f"""Compare these two states and determine their similarity as a percentage (0-100).
        
Expected State: {expected}
Actual State: {actual}

Respond with only a number between 0 and 100."""
        
        response = self.bedrock_client.invoke_model(
            modelId="amazon.nova-2-lite-v1:0",
            body=json.dumps({
                "messages": [{"role": "user", "content": prompt}],
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 512,
                "inferenceConfig": {"temperature": 0.0}
            })
        )
        
        # Parse response and extract score
        response_body = json.loads(response['body'].read())
        text = response_body.get('output', {}).get('text') or response_body['output']['message']['content'][0]['text']
        return float(text.strip())
    
    def name(self) -> str:
        return "Outcome"
```

### BehavioralScorer

**Purpose:** Evaluate how closely the agent followed the expected execution path.

**Algorithm:**
1. Extract expected_steps and actual_steps from run_data
2. Compute Longest Common Subsequence (LCS) between the two step lists
3. Calculate similarity: (LCS_length / max(len(expected_steps), len(actual_steps))) * 100
4. Return score and details including LCS length and deviation points

**LCS Implementation:**
- Use dynamic programming approach
- Time complexity: O(m * n) where m, n are step list lengths
- Space complexity: O(m * n)

```python
import numpy as np
from typing import Dict, Any, List

class BehavioralScorer(BaseScorer):
    def __init__(self, bedrock_client):
        self.bedrock_client = bedrock_client
    
    def score(self, run_data: Dict[str, Any]) -> Dict[str, Any]:
        expected = run_data.get('expected_steps', [])
        actual = run_data.get('actual_steps', [])
        
        if not expected:
            return {"score": 100.0, "details": {"reason": "No expected steps provided"}}
        
        lcs_length = self._compute_lcs_length(expected, actual)
        max_length = max(len(expected), len(actual))
        
        if max_length == 0:
            score = 100.0
        else:
            score = (lcs_length / max_length) * 100
        
        return {
            "score": score,
            "details": {
                "lcs_length": lcs_length,
                "expected_length": len(expected),
                "actual_length": len(actual),
                "deviations": self._find_deviations(expected, actual)
            }
        }
    
    def _compute_lcs_length(self, seq1: List[str], seq2: List[str]) -> int:
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        return dp[m][n]
    
    def _find_deviations(self, expected: List[str], actual: List[str]) -> List[Dict]:
        # Identify steps present in expected but not in actual
        deviations = []
        for i, step in enumerate(expected):
            if step not in actual:
                deviations.append({"index": i, "step": step, "type": "missing"})
        return deviations
    
    def name(self) -> str:
        return "Behavioral"
```

### VisualScorer

**Purpose:** Evaluate visual similarity between expected and actual screenshots.

**Algorithm:**
1. Check if expected_final_screenshot is provided in run_data
2. If not provided, return score of 100 (no visual expectation)
3. If provided:
   - Get the last screenshot from the screenshots list (actual final screenshot)
   - Convert both screenshots to embeddings using Nova Multimodal Embeddings
   - Compute cosine similarity between embeddings
   - Convert similarity to 0-100 score
4. Return score and details including similarity value

**Nova Integration Point:**
- Uses Nova Multimodal Embeddings (amazon.nova-2-multimodal-embeddings-v1:0)
- Converts images to 1024-dimensional embeddings
- Computes cosine similarity for visual comparison

```python
import numpy as np
from typing import Dict, Any

class VisualScorer(BaseScorer):
    def __init__(self, bedrock_client):
        self.bedrock_client = bedrock_client
    
    def score(self, run_data: Dict[str, Any]) -> Dict[str, Any]:
        expected_screenshot = run_data.get('expected_final_screenshot')
        
        if expected_screenshot is None:
            return {"score": 100.0, "details": {"reason": "No expected screenshot provided"}}
        
        screenshots = run_data.get('screenshots', [])
        if not screenshots:
            return {"score": 0.0, "details": {"error": "No actual screenshots found"}}
        
        # Get last actual screenshot
        actual_screenshot = screenshots[-1]
        
        # Load image data
        screenshot_data = run_data.get('screenshot_data', {})
        expected_img = screenshot_data.get(expected_screenshot)
        actual_img = screenshot_data.get(actual_screenshot)
        
        if expected_img is None or actual_img is None:
            return {"score": 0.0, "details": {"error": "Screenshot data not loaded"}}
        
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
        # Convert images to embeddings using Nova Multimodal Embeddings
        emb1 = self._get_embedding(img1_bytes)
        emb2 = self._get_embedding(img2_bytes)
        
        # Compute cosine similarity
        return self._cosine_similarity(emb1, emb2)
    
    def _get_embedding(self, image_bytes: bytes) -> np.ndarray:
        # Invoke Nova Multimodal Embeddings via Bedrock
        import base64
        
        image_b64 = base64.b64encode(image_bytes).decode('utf-8')
        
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
        
        result = json.loads(response['body'].read())
        embedding = result['embedding']
        return np.array(embedding)
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        return dot_product / (norm1 * norm2)
    
    def name(self) -> str:
        return "Visual"
```

### Loader

**Purpose:** Load and validate run data from disk.

```python
import json
import os
from typing import Dict, Any

class RunLoader:
    def load(self, run_dir: str) -> Dict[str, Any]:
        """Load run data from directory."""
        run_json_path = os.path.join(run_dir, 'run.json')
        
        if not os.path.exists(run_json_path):
            raise FileNotFoundError(f"run.json not found in {run_dir}")
        
        with open(run_json_path, 'r') as f:
            run_data = json.load(f)
        
        # Validate required fields
        required_fields = ['task', 'expected_steps', 'actual_steps', 'screenshots', 'final_state']
        for field in required_fields:
            if field not in run_data:
                raise ValueError(f"Missing required field: {field}")
        
        # Load screenshot data
        screenshot_data = {}
        screenshots_to_load = run_data['screenshots'].copy()
        
        if 'expected_final_screenshot' in run_data:
            screenshots_to_load.append(run_data['expected_final_screenshot'])
        
        for screenshot in screenshots_to_load:
            screenshot_path = os.path.join(run_dir, screenshot)
            if not os.path.exists(screenshot_path):
                raise FileNotFoundError(f"Screenshot not found: {screenshot_path}")
            
            with open(screenshot_path, 'rb') as f:
                screenshot_data[screenshot] = f.read()
        
        run_data['screenshot_data'] = screenshot_data
        return run_data
```

### Aggregator

**Purpose:** Coordinate scorer execution and compute weighted final score.

```python
from typing import Dict, Any, List

class ScoreAggregator:
    def __init__(self, scorers: List[BaseScorer]):
        self.scorers = scorers
        self.weights = {
            "Outcome": 0.40,
            "Behavioral": 0.30,
            "Visual": 0.30
        }
    
    def aggregate(self, run_data: Dict[str, Any]) -> Dict[str, Any]:
        """Run all scorers and compute weighted NovaReli Score."""
        results = {}
        
        for scorer in self.scorers:
            try:
                result = scorer.score(run_data)
                results[scorer.name()] = result
            except Exception as e:
                results[scorer.name()] = {
                    "score": 0.0,
                    "details": {"error": str(e)}
                }
        
        # Compute weighted score
        nova_reli_score = 0.0
        for scorer_name, result in results.items():
            weight = self.weights.get(scorer_name, 0.0)
            nova_reli_score += result['score'] * weight
        
        return {
            "nova_reli_score": nova_reli_score,
            "dimension_scores": results
        }
```

### Reporter

**Purpose:** Generate explanations and format results for display.

```python
import json
from typing import Dict, Any

class ResultReporter:
    def __init__(self, bedrock_client):
        self.bedrock_client = bedrock_client
    
    def generate_report(self, evaluation_results: Dict[str, Any], run_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate comprehensive report with explanations."""
        
        # Generate Nova Lite explanation
        explanation = self._generate_explanation(evaluation_results, run_data)
        
        # Generate Nova Lite recommendations
        recommendations = self._generate_recommendations(evaluation_results, run_data)
        
        return {
            "nova_reli_score": evaluation_results['nova_reli_score'],
            "dimension_scores": evaluation_results['dimension_scores'],
            "explanation": explanation,
            "recommendations": recommendations,
            "task": run_data['task']
        }
    
    def _generate_explanation(self, results: Dict[str, Any], run_data: Dict[str, Any]) -> str:
        """Use Nova Lite to generate natural language explanation."""
        
        prompt = f"""Analyze this agent evaluation and provide a clear explanation of the results.

Task: {run_data['task']}
NovaReli Score: {results['nova_reli_score']:.1f}/100

Dimension Scores:
- Outcome: {results['dimension_scores']['Outcome']['score']:.1f}/100
- Behavioral: {results['dimension_scores']['Behavioral']['score']:.1f}/100
- Visual: {results['dimension_scores']['Visual']['score']:.1f}/100

Provide a 2-3 sentence explanation of what these scores mean and what went well or poorly."""
        
        response = self.bedrock_client.invoke_model(
            modelId="amazon.nova-2-lite-v1:0",
            body=json.dumps({
                "messages": [{"role": "user", "content": prompt}],
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 512,
                "inferenceConfig": {"temperature": 0.7}
            })
        )
        
        result = json.loads(response['body'].read())
        text = result.get('output', {}).get('text') or result['output']['message']['content'][0]['text']
        return text
    
    def _generate_recommendations(self, results: Dict[str, Any], run_data: Dict[str, Any]) -> str:
        """Use Nova Lite to generate improvement recommendations."""
        
        # Find lowest scoring dimension
        scores = results['dimension_scores']
        lowest_dim = min(scores.keys(), key=lambda k: scores[k]['score'])
        lowest_score = scores[lowest_dim]['score']
        
        if lowest_score >= 80:
            return "Excellent performance! No major improvements needed."
        
        prompt = f"""The agent scored lowest in {lowest_dim} ({lowest_score:.1f}/100).

Details: {scores[lowest_dim]['details']}

Provide 2-3 specific, actionable recommendations to improve this dimension."""
        
        response = self.bedrock_client.invoke_model(
            modelId="amazon.nova-2-lite-v1:0",
            body=json.dumps({
                "messages": [{"role": "user", "content": prompt}],
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 512,
                "inferenceConfig": {"temperature": 0.7}
            })
        )
        
        result = json.loads(response['body'].read())
        text = result.get('output', {}).get('text') or result['output']['message']['content'][0]['text']
        return text
```

### Engine Orchestrator

**Purpose:** Coordinate the entire evaluation pipeline.

```python
import boto3
from typing import Dict, Any

class NovaReliEngine:
    def __init__(self):
        self.bedrock_client = boto3.client('bedrock-runtime', region_name='us-east-1')
        self.loader = RunLoader()
        
        # Initialize scorers
        self.scorers = [
            OutcomeScorer(self.bedrock_client),
            BehavioralScorer(self.bedrock_client),
            VisualScorer(self.bedrock_client)
        ]
        
        self.aggregator = ScoreAggregator(self.scorers)
        self.reporter = ResultReporter(self.bedrock_client)
    
    def evaluate(self, run_dir: str) -> Dict[str, Any]:
        """Run complete evaluation pipeline."""
        try:
            # Load run data
            run_data = self.loader.load(run_dir)
            
            # Score all dimensions
            evaluation_results = self.aggregator.aggregate(run_data)
            
            # Generate report with explanations
            report = self.reporter.generate_report(evaluation_results, run_data)
            
            return report
            
        except FileNotFoundError as e:
            return {"error": f"File not found: {str(e)}"}
        except ValueError as e:
            return {"error": f"Invalid data: {str(e)}"}
        except Exception as e:
            return {"error": f"Evaluation failed: {str(e)}"}
```

## Data Models

### run.json Schema

```json
{
  "task": "string - Description of the agent's task",
  "expected_steps": ["step1", "step2", "..."],
  "actual_steps": ["step1", "step2", "..."],
  "screenshots": ["step1.png", "step2.png", "..."],
  "final_state": {
    "key": "value",
    "...": "..."
  },
  "expected_final_state": {
    "key": "value",
    "...": "..."
  },
  "expected_final_screenshot": "expected_final.png"
}
```

**Required Fields:**
- task: String describing what the agent was supposed to do
- expected_steps: List of expected action descriptions
- actual_steps: List of actual actions the agent took
- screenshots: List of screenshot filenames captured during execution
- final_state: Dictionary representing the final state achieved

**Optional Fields:**
- expected_final_state: Dictionary representing the desired final state
- expected_final_screenshot: Filename of the expected final screenshot

### Evaluation Result Schema

```python
{
    "nova_reli_score": float,  # 0-100
    "dimension_scores": {
        "Outcome": {
            "score": float,  # 0-100
            "details": dict
        },
        "Behavioral": {
            "score": float,  # 0-100
            "details": dict
        },
        "Visual": {
            "score": float,  # 0-100
            "details": dict
        }
    },
    "explanation": str,  # Nova Lite generated
    "recommendations": str,  # Nova Lite generated
    "task": str
}
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*


### Property 1: Score Aggregation Formula

*For any* valid outcome score, behavioral score, and visual score, the NovaReli Score SHALL equal (outcome_score * 0.4) + (behavioral_score * 0.3) + (visual_score * 0.3)

**Validates: Requirements 2.5, 3.5, 4.8, 5.2, 5.3, 5.4**

### Property 2: Score Range Validity

*For any* scorer (Outcome, Behavioral, or Visual) and any valid run data, the returned score SHALL be a value between 0 and 100 (inclusive)

**Validates: Requirements 2.4, 4.7, 5.5**

### Property 3: Scorer Return Structure

*For any* scorer implementing BaseScorer and any valid run data, the score() method SHALL return a dictionary containing exactly two keys: "score" (float) and "details" (dict)

**Validates: Requirements 6.4**

### Property 4: LCS Similarity Formula

*For any* two step sequences (expected_steps and actual_steps), the Behavioral Scorer SHALL compute similarity as (LCS_length / max(len(expected_steps), len(actual_steps))) * 100, where LCS_length is the length of the longest common subsequence

**Validates: Requirements 3.2, 3.4**

### Property 5: Cosine Similarity Range

*For any* two embedding vectors, the cosine similarity SHALL produce a value between -1 and 1, and when converted to a score, SHALL produce a value between 0 and 100

**Validates: Requirements 4.5, 4.7**

### Property 6: Required Schema Fields

*For any* run.json file that successfully loads, it SHALL contain all required fields: "task" (string), "expected_steps" (list), "actual_steps" (list), "screenshots" (list), and "final_state" (object)

**Validates: Requirements 7.2**

### Property 7: Screenshot File Validation

*For any* screenshot filename referenced in the "screenshots" list or "expected_final_screenshot" field, the corresponding PNG file SHALL exist in the run directory, or the loader SHALL raise a FileNotFoundError

**Validates: Requirements 7.7**

### Property 8: Error Handling for Missing Files

*For any* run directory path where run.json does not exist, the loader SHALL raise a FileNotFoundError with a descriptive message

**Validates: Requirements 7.5, 14.1**

### Property 9: Error Handling for Malformed JSON

*For any* run.json file that contains invalid JSON syntax, the loader SHALL raise a ValueError or JSONDecodeError with a descriptive message

**Validates: Requirements 7.6, 14.4**

### Property 10: Graceful Scorer Failure

*For any* dimension scorer that raises an exception during scoring, the aggregator SHALL catch the exception, assign a score of 0.0 to that dimension, and include error details in the results without crashing the entire evaluation

**Validates: Requirements 5.6, 14.6**

## Error Handling

### Error Categories

**1. File System Errors**
- Missing run directory: Return clear error message indicating the path that doesn't exist
- Missing run.json: Return error message specifying run.json is required
- Missing screenshot files: Return error message listing which screenshot files are missing
- Unreadable files: Return error message with file permissions information

**2. Data Validation Errors**
- Malformed JSON: Return error message with JSON parsing error details
- Missing required fields: Return error message listing which required fields are missing
- Invalid field types: Return error message specifying expected vs actual types
- Empty required lists: Return error message indicating which lists cannot be empty

**3. AWS Bedrock Errors**
- Missing credentials: Return error message with instructions to configure AWS credentials
- Invalid credentials: Return error message indicating authentication failure
- Model not available: Return error message with model ID and region information
- API rate limiting: Return error message suggesting retry with backoff
- Network errors: Return error message with connection details

**4. Scorer Errors**
- Individual scorer failures are caught and logged
- Failed scorers contribute 0.0 to final score
- Error details included in dimension_scores under "details.error"
- Evaluation continues with remaining scorers

### Error Response Format

All errors return a dictionary with an "error" key:

```python
{
    "error": "Descriptive error message",
    "error_type": "FileNotFoundError|ValueError|AWSError|ScorerError",
    "details": {
        # Additional context-specific information
    }
}
```

### Logging Strategy

- All errors logged to stderr with full stack traces
- AWS API calls logged with model IDs and request/response sizes
- Scorer execution logged with timing information
- File operations logged with paths and sizes

## Testing Strategy

NovaReli uses a dual testing approach combining unit tests and property-based tests for comprehensive coverage.

### Unit Testing

Unit tests focus on specific examples, edge cases, and integration points:

**Loader Tests:**
- Test loading valid run.json with all required fields
- Test loading run.json with optional fields present
- Test error when run.json is missing
- Test error when required fields are missing
- Test error when screenshot files are missing
- Test error when JSON is malformed

**Scorer Tests:**
- Test OutcomeScorer with exact state match (should return 100)
- Test OutcomeScorer with no expected state (should return 100)
- Test OutcomeScorer with partial match (should call Nova Lite)
- Test BehavioralScorer with identical steps (should return 100)
- Test BehavioralScorer with completely different steps (should return low score)
- Test BehavioralScorer with empty expected steps (should return 100)
- Test VisualScorer with no expected screenshot (should return 100)
- Test VisualScorer with identical images (should return 100)
- Test VisualScorer with different images (should call Nova Embeddings)

**Aggregator Tests:**
- Test aggregation with all scorers returning 100 (should return 100)
- Test aggregation with mixed scores (should apply correct weights)
- Test aggregation when one scorer fails (should handle gracefully)

**Reporter Tests:**
- Test explanation generation calls Nova Lite
- Test recommendation generation calls Nova Lite
- Test report includes all required fields

**CLI Tests:**
- Test CLI with valid run directory
- Test CLI with non-existent directory (should exit with error)
- Test CLI output format includes all scores

### Property-Based Testing

Property tests verify universal properties across many generated inputs. Each test runs a minimum of 100 iterations.

**Test Configuration:**
- Framework: Hypothesis (Python)
- Minimum iterations: 100 per property
- Random seed: Fixed for reproducibility
- Shrinking: Enabled for minimal failing examples

**Property Test Suite:**

**Test 1: Score Aggregation Formula**
- Generate random scores for each dimension (0-100)
- Compute NovaReli Score using aggregator
- Assert: result == (outcome * 0.4) + (behavioral * 0.3) + (visual * 0.3)
- Tag: **Feature: nova-reli, Property 1: Score aggregation formula**

**Test 2: Score Range Validity**
- Generate random valid run data
- Execute each scorer
- Assert: 0 <= score <= 100 for all scorers
- Tag: **Feature: nova-reli, Property 2: Score range validity**

**Test 3: Scorer Return Structure**
- Generate random valid run data
- Execute each scorer
- Assert: result has keys "score" (float) and "details" (dict)
- Tag: **Feature: nova-reli, Property 3: Scorer return structure**

**Test 4: LCS Similarity Formula**
- Generate random step sequences
- Compute LCS length manually
- Execute BehavioralScorer
- Assert: score == (lcs_length / max(len1, len2)) * 100
- Tag: **Feature: nova-reli, Property 4: LCS similarity formula**

**Test 5: Cosine Similarity Range**
- Generate random embedding vectors
- Compute cosine similarity
- Assert: -1 <= similarity <= 1
- Assert: 0 <= (similarity * 100) <= 100
- Tag: **Feature: nova-reli, Property 5: Cosine similarity range**

**Test 6: Required Schema Fields**
- Generate random run.json with all required fields
- Load using RunLoader
- Assert: no errors raised
- Generate run.json missing one required field
- Assert: ValueError raised
- Tag: **Feature: nova-reli, Property 6: Required schema fields**

**Test 7: Screenshot File Validation**
- Generate run data with screenshot references
- Create corresponding PNG files
- Assert: loader succeeds
- Remove one PNG file
- Assert: FileNotFoundError raised
- Tag: **Feature: nova-reli, Property 7: Screenshot file validation**

**Test 8: Error Handling for Missing Files**
- Generate random non-existent directory path
- Attempt to load
- Assert: FileNotFoundError raised with descriptive message
- Tag: **Feature: nova-reli, Property 8: Error handling for missing files**

**Test 9: Error Handling for Malformed JSON**
- Generate invalid JSON strings (missing braces, trailing commas, etc.)
- Write to run.json
- Attempt to load
- Assert: ValueError or JSONDecodeError raised
- Tag: **Feature: nova-reli, Property 9: Error handling for malformed JSON**

**Test 10: Graceful Scorer Failure**
- Create a mock scorer that raises an exception
- Add to aggregator
- Execute aggregation
- Assert: evaluation completes without crashing
- Assert: failed scorer has score of 0.0
- Assert: error details included in results
- Tag: **Feature: nova-reli, Property 10: Graceful scorer failure**

### Integration Testing

Integration tests verify end-to-end workflows:

- Test complete evaluation pipeline with example runs
- Test AWS Bedrock integration with real API calls (requires credentials)
- Test Streamlit dashboard launches and displays results
- Test CLI launches dashboard after evaluation

### Test Data Generation

**For Property Tests:**
- Use Hypothesis strategies to generate:
  - Random step sequences (lists of strings)
  - Random state dictionaries (nested JSON objects)
  - Random scores (floats between 0-100)
  - Random image data (byte arrays)
  - Random file paths
  - Invalid JSON strings

**For Unit Tests:**
- Create fixture files in tests/fixtures/:
  - valid_run/ with complete run.json and screenshots
  - missing_field_run/ with incomplete run.json
  - missing_screenshot_run/ with references to non-existent files
  - malformed_json_run/ with invalid JSON

### Mocking Strategy

**AWS Bedrock Mocking:**
- Use boto3 stubber for unit tests
- Mock Nova Lite responses with realistic JSON
- Mock Nova Embeddings responses with random vectors
- Test error conditions (rate limiting, auth failures)

**File System Mocking:**
- Use tempfile for temporary test directories
- Clean up after each test
- Test both success and failure paths

### Coverage Goals

- Line coverage: >90%
- Branch coverage: >85%
- All error paths tested
- All Nova integration points tested

## Implementation Notes

### AWS Bedrock Configuration

**Region Selection:**
- Default region: us-east-1 (Nova models available)
- Configurable via AWS_REGION environment variable
- Fall back to AWS CLI default region

**Credentials:**
- Use standard AWS credential chain:
  1. Environment variables (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY)
  2. AWS credentials file (~/.aws/credentials)
  3. IAM role (for EC2/Lambda)

**Required IAM Permissions:**
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "bedrock:InvokeModel"
      ],
      "Resource": [
        "arn:aws:bedrock:*::foundation-model/amazon.nova-2-lite-v1:0",
        "arn:aws:bedrock:*::foundation-model/amazon.nova-2-multimodal-embeddings-v1:0"
      ]
    }
  ]
}
```

### Nova Model Usage Patterns

**Nova Lite (Text Generation):**
```python
response = bedrock_client.invoke_model(
    modelId="amazon.nova-2-lite-v1:0",
    body=json.dumps({
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 512,
        "inferenceConfig": {
            "temperature": 0.0  # Deterministic for scoring
        }
    })
)
```

**Nova Embeddings (Image):**
```python
response = bedrock_client.invoke_model(
    modelId="amazon.nova-2-multimodal-embeddings-v1:0",
    body=json.dumps({
        "input": {
            "image": {
                "format": "png",
                "source": {"bytes": base64_encoded_image}
            }
        },
        "embeddingConfig": {
            "outputEmbeddingLength": 1024
        }
    })
)
```

### Performance Considerations

**Caching:**
- Cache embeddings for screenshots to avoid redundant API calls
- Cache LCS computations for repeated step sequences
- Use functools.lru_cache for pure functions

**Batch Processing:**
- Process multiple runs in parallel using multiprocessing
- Batch screenshot embedding requests when possible
- Rate limit AWS API calls to avoid throttling

**Memory Management:**
- Stream large screenshot files instead of loading all into memory
- Release screenshot data after embedding computation
- Use generators for processing multiple runs

### Nova Act Compatibility

**Trace Format Mapping:**

Nova Act produces traces with this structure:
```json
{
  "task_description": "...",
  "actions": [...],
  "screenshots": [...],
  "final_state": {...}
}
```

Map to NovaReli format:
- task_description → task
- actions → actual_steps
- Generate expected_steps from task description using Nova Lite
- screenshots → screenshots
- final_state → final_state

**Adapter Implementation:**
```python
def convert_nova_act_trace(nova_act_trace: Dict) -> Dict:
    """Convert Nova Act trace to NovaReli format."""
    return {
        "task": nova_act_trace["task_description"],
        "actual_steps": nova_act_trace["actions"],
        "expected_steps": [],  # Will be generated or provided separately
        "screenshots": nova_act_trace["screenshots"],
        "final_state": nova_act_trace["final_state"]
    }
```

### Streamlit Dashboard Implementation

**Layout Structure:**
```
┌─────────────────────────────────────────┐
│         NovaReli Score Gauge            │
│              [85/100]                   │
└─────────────────────────────────────────┘
┌─────────────────────────────────────────┐
│       Dimension Breakdown               │
│  Outcome:    ████████░░ 80%            │
│  Behavioral: ██████████ 95%            │
│  Visual:     ████████░░ 80%            │
└─────────────────────────────────────────┘
┌─────────────────────────────────────────┐
│       Screenshot Gallery                │
│  [img1] [img2] [img3] [img4]           │
└─────────────────────────────────────────┘
┌─────────────────────────────────────────┐
│    Expected vs Actual (if available)    │
│  [Expected]     [Actual]                │
│  Similarity: 80%                        │
└─────────────────────────────────────────┘
┌─────────────────────────────────────────┐
│       Nova Explanation                  │
│  [Generated explanation text...]        │
└─────────────────────────────────────────┘
┌─────────────────────────────────────────┐
│       Recommendations                   │
│  [Generated recommendations...]         │
└─────────────────────────────────────────┘
```

**Color Scheme:**
- Green (80-100): #28a745
- Yellow (50-79): #ffc107
- Red (0-49): #dc3545

**Interactive Features:**
- Click screenshots to view full size
- Hover over scores to see detailed breakdown
- Expand/collapse explanation sections
- Export results as JSON or PDF

### Dependencies

**Core Dependencies:**
```
boto3>=1.28.0          # AWS SDK
numpy>=1.24.0          # Numerical operations
streamlit>=1.28.0      # Dashboard
Pillow>=10.0.0         # Image processing
```

**Development Dependencies:**
```
pytest>=7.4.0          # Unit testing
hypothesis>=6.88.0     # Property-based testing
pytest-cov>=4.1.0      # Coverage reporting
black>=23.0.0          # Code formatting
mypy>=1.5.0            # Type checking
```

### File Organization

```
nova_reli/
├── engine/
│   ├── __init__.py           # Package initialization
│   ├── engine.py             # Main orchestrator (NovaReliEngine)
│   ├── loader.py             # RunLoader class
│   ├── aggregator.py         # ScoreAggregator class
│   ├── report.py             # ResultReporter class
│   └── scorers/
│       ├── __init__.py       # Scorer package initialization
│       ├── base.py           # BaseScorer abstract class
│       ├── outcome.py        # OutcomeScorer implementation
│       ├── behavioral.py     # BehavioralScorer implementation
│       └── visual.py         # VisualScorer implementation
├── runs/
│   ├── run_1/                # Example run 1 (high score)
│   │   ├── run.json
│   │   ├── step1.png
│   │   ├── step2.png
│   │   └── expected_final.png
│   └── run_2/                # Example run 2 (low score)
│       ├── run.json
│       ├── step1.png
│       └── step2.png
├── tests/
│   ├── __init__.py
│   ├── test_loader.py        # Loader unit tests
│   ├── test_scorers.py       # Scorer unit tests
│   ├── test_aggregator.py    # Aggregator unit tests
│   ├── test_reporter.py      # Reporter unit tests
│   ├── test_engine.py        # Engine integration tests
│   ├── test_properties.py    # Property-based tests
│   └── fixtures/             # Test data
│       ├── valid_run/
│       ├── missing_field_run/
│       └── malformed_json_run/
├── main.py                   # CLI entry point
├── dashboard.py              # Streamlit dashboard
├── requirements.txt          # Python dependencies
├── README.md                 # Documentation
└── .gitignore               # Git ignore rules
```
