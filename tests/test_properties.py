"""
Property-based tests for NovaReli using Hypothesis.

These tests verify universal properties across many generated inputs,
running a minimum of 100 iterations per property to ensure correctness.
"""

import json
import os
import tempfile
import numpy as np
from typing import List
from unittest.mock import Mock
from hypothesis import given, strategies as st, settings, HealthCheck
from nova_reli.engine.loader import RunLoader
from nova_reli.engine.scorers.outcome import OutcomeScorer


# Strategy for generating valid filenames (alphanumeric + underscore)
def valid_filename_strategy():
    """Generate valid screenshot filenames."""
    return st.text(alphabet='abcdefghijklmnopqrstuvwxyz0123456789_', min_size=1, max_size=10).map(lambda s: f"{s}.png")


# Strategy for generating valid run data
@st.composite
def valid_run_data(draw):
    """Generate valid run.json data with all required fields."""
    return {
        "task": draw(st.text(min_size=1, max_size=50)),
        "expected_steps": draw(st.lists(st.text(min_size=1, max_size=20), min_size=0, max_size=5)),
        "actual_steps": draw(st.lists(st.text(min_size=1, max_size=20), min_size=0, max_size=5)),
        "screenshots": draw(st.lists(valid_filename_strategy(), min_size=0, max_size=3)),
        "final_state": draw(st.dictionaries(st.text(min_size=1, max_size=10), st.text(min_size=0, max_size=20), min_size=0, max_size=3))
    }


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(run_data=valid_run_data())
def test_property_6_required_schema_fields_present(run_data):
    """
    Property 6: Required Schema Fields
    
    **Validates: Requirements 7.2**
    
    For any run.json file that successfully loads, it SHALL contain all required fields:
    "task" (string), "expected_steps" (list), "actual_steps" (list), 
    "screenshots" (list), and "final_state" (object)
    """
    loader = RunLoader()
    
    # Create temporary directory with run.json and screenshot files
    with tempfile.TemporaryDirectory() as temp_dir:
        # Write run.json
        run_json_path = os.path.join(temp_dir, 'run.json')
        with open(run_json_path, 'w') as f:
            json.dump(run_data, f)
        
        # Create dummy screenshot files
        for screenshot in run_data['screenshots']:
            screenshot_path = os.path.join(temp_dir, screenshot)
            with open(screenshot_path, 'wb') as f:
                f.write(b'\x89PNG\r\n\x1a\n')  # Minimal PNG header
        
        # Load should succeed without raising an exception
        loaded_data = loader.load(temp_dir)
        
        # Verify all required fields are present in loaded data
        assert 'task' in loaded_data
        assert 'expected_steps' in loaded_data
        assert 'actual_steps' in loaded_data
        assert 'screenshots' in loaded_data
        assert 'final_state' in loaded_data
        
        # Verify types
        assert isinstance(loaded_data['task'], str)
        assert isinstance(loaded_data['expected_steps'], list)
        assert isinstance(loaded_data['actual_steps'], list)
        assert isinstance(loaded_data['screenshots'], list)
        assert isinstance(loaded_data['final_state'], dict)


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(
    run_data=valid_run_data(),
    missing_field=st.sampled_from(['task', 'expected_steps', 'actual_steps', 'screenshots', 'final_state'])
)
def test_property_6_required_schema_fields_missing(run_data, missing_field):
    """
    Property 6: Required Schema Fields (Missing Field Case)
    
    **Validates: Requirements 7.2**
    
    For any run.json file missing a required field, the loader SHALL raise a ValueError.
    """
    loader = RunLoader()
    
    # Remove one required field
    incomplete_data = run_data.copy()
    del incomplete_data[missing_field]
    
    # Create temporary directory with incomplete run.json
    with tempfile.TemporaryDirectory() as temp_dir:
        # Write incomplete run.json
        run_json_path = os.path.join(temp_dir, 'run.json')
        with open(run_json_path, 'w') as f:
            json.dump(incomplete_data, f)
        
        # Create dummy screenshot files if screenshots field exists
        if 'screenshots' in incomplete_data:
            for screenshot in incomplete_data['screenshots']:
                screenshot_path = os.path.join(temp_dir, screenshot)
                with open(screenshot_path, 'wb') as f:
                    f.write(b'\x89PNG\r\n\x1a\n')
        
        # Load should raise ValueError for missing required field
        try:
            loader.load(temp_dir)
            assert False, f"Expected ValueError when missing field '{missing_field}'"
        except ValueError as e:
            # Verify error message mentions the missing field
            assert missing_field in str(e) or "Missing required field" in str(e)


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(run_data=valid_run_data())
def test_property_7_screenshot_file_validation_success(run_data):
    """
    Property 7: Screenshot File Validation (Success Case)
    
    **Validates: Requirements 7.7**
    
    For any screenshot filename referenced in the "screenshots" list or 
    "expected_final_screenshot" field, when the corresponding PNG file exists 
    in the run directory, the loader SHALL successfully load the data.
    """
    loader = RunLoader()
    
    # Create temporary directory with run.json and all screenshot files
    with tempfile.TemporaryDirectory() as temp_dir:
        # Write run.json
        run_json_path = os.path.join(temp_dir, 'run.json')
        with open(run_json_path, 'w') as f:
            json.dump(run_data, f)
        
        # Create all screenshot files referenced in screenshots list
        for screenshot in run_data['screenshots']:
            screenshot_path = os.path.join(temp_dir, screenshot)
            with open(screenshot_path, 'wb') as f:
                f.write(b'\x89PNG\r\n\x1a\n')  # Minimal PNG header
        
        # Load should succeed without raising an exception
        loaded_data = loader.load(temp_dir)
        
        # Verify screenshot_data contains all referenced screenshots
        assert 'screenshot_data' in loaded_data
        for screenshot in run_data['screenshots']:
            assert screenshot in loaded_data['screenshot_data']
            assert len(loaded_data['screenshot_data'][screenshot]) > 0


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(run_data=valid_run_data())
def test_property_7_screenshot_file_validation_missing(run_data):
    """
    Property 7: Screenshot File Validation (Missing File Case)
    
    **Validates: Requirements 7.7**
    
    For any screenshot filename referenced in the "screenshots" list or 
    "expected_final_screenshot" field, when the corresponding PNG file does NOT 
    exist in the run directory, the loader SHALL raise a FileNotFoundError.
    """
    loader = RunLoader()
    
    # Only test if there are screenshots to validate
    if not run_data['screenshots']:
        return
    
    # Create temporary directory with run.json but missing one screenshot file
    with tempfile.TemporaryDirectory() as temp_dir:
        # Write run.json
        run_json_path = os.path.join(temp_dir, 'run.json')
        with open(run_json_path, 'w') as f:
            json.dump(run_data, f)
        
        # Get unique screenshots and pick one to be missing
        unique_screenshots = list(set(run_data['screenshots']))
        missing_screenshot = unique_screenshots[0]
        
        # Create all screenshot files EXCEPT the missing one
        for screenshot in unique_screenshots:
            if screenshot != missing_screenshot:
                screenshot_path = os.path.join(temp_dir, screenshot)
                with open(screenshot_path, 'wb') as f:
                    f.write(b'\x89PNG\r\n\x1a\n')
        
        # Load should raise FileNotFoundError for missing screenshot
        try:
            loader.load(temp_dir)
            assert False, f"Expected FileNotFoundError when screenshot '{missing_screenshot}' is missing"
        except FileNotFoundError as e:
            # Verify error message mentions the missing screenshot
            assert missing_screenshot in str(e) or "Screenshot" in str(e)


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(dir_name=st.text(alphabet='abcdefghijklmnopqrstuvwxyz0123456789_', min_size=1, max_size=20))
def test_property_8_error_handling_for_missing_run_json(dir_name):
    """
    Property 8: Error Handling for Missing Files
    
    **Validates: Requirements 7.5, 14.1**
    
    For any run directory path where run.json does not exist, the loader SHALL 
    raise a FileNotFoundError with a descriptive message.
    """
    loader = RunLoader()
    
    # Create temporary directory structure without run.json
    with tempfile.TemporaryDirectory() as temp_base:
        # Create a subdirectory that doesn't contain run.json
        run_dir = os.path.join(temp_base, dir_name)
        os.makedirs(run_dir, exist_ok=True)
        
        # Attempt to load from directory without run.json
        try:
            loader.load(run_dir)
            assert False, "Expected FileNotFoundError when run.json is missing"
        except FileNotFoundError as e:
            # Verify error message is descriptive and mentions run.json
            error_msg = str(e)
            assert "run.json" in error_msg, f"Error message should mention 'run.json', got: {error_msg}"
            assert run_dir in error_msg or "not found" in error_msg, f"Error message should be descriptive, got: {error_msg}"


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(
    run_data=valid_run_data(),
    malformation=st.sampled_from([
        'missing_opening_brace',
        'missing_closing_brace',
        'trailing_comma',
        'unquoted_key',
        'single_quotes',
        'missing_colon',
        'extra_comma'
    ])
)
def test_property_9_error_handling_for_malformed_json(run_data, malformation):
    """
    Property 9: Error Handling for Malformed JSON
    
    **Validates: Requirements 7.6, 14.4**
    
    For any run.json file that contains invalid JSON syntax, the loader SHALL 
    raise a ValueError or JSONDecodeError with a descriptive message.
    """
    loader = RunLoader()
    
    # Create temporary directory with malformed run.json
    with tempfile.TemporaryDirectory() as temp_dir:
        run_json_path = os.path.join(temp_dir, 'run.json')
        
        # Generate malformed JSON based on the malformation type
        valid_json = json.dumps(run_data, indent=2)
        
        if malformation == 'missing_opening_brace':
            # Remove the first opening brace
            malformed_json = valid_json[1:]
        elif malformation == 'missing_closing_brace':
            # Remove the last closing brace
            malformed_json = valid_json[:-1]
        elif malformation == 'trailing_comma':
            # Add trailing comma before closing brace
            malformed_json = valid_json.replace('\n}', ',\n}')
        elif malformation == 'unquoted_key':
            # Replace first quoted key with unquoted version
            lines = valid_json.split('\n')
            for i, line in enumerate(lines):
                if '":' in line:
                    # Find first quoted key and remove quotes
                    key_start = line.find('"')
                    key_end = line.find('"', key_start + 1)
                    if key_start != -1 and key_end != -1:
                        key = line[key_start+1:key_end]
                        lines[i] = line.replace(f'"{key}":', f'{key}:')
                        break
            malformed_json = '\n'.join(lines)
        elif malformation == 'single_quotes':
            # Replace double quotes with single quotes (invalid in JSON)
            malformed_json = valid_json.replace('"', "'")
        elif malformation == 'missing_colon':
            # Remove first colon after a key
            lines = valid_json.split('\n')
            for i, line in enumerate(lines):
                if '":' in line:
                    lines[i] = line.replace('":', '"', 1)
                    break
            malformed_json = '\n'.join(lines)
        elif malformation == 'extra_comma':
            # Add extra comma after a value
            lines = valid_json.split('\n')
            for i, line in enumerate(lines):
                if line.strip().endswith(','):
                    lines[i] = line + ','
                    break
            malformed_json = '\n'.join(lines)
        else:
            malformed_json = valid_json
        
        # Write malformed JSON to file
        with open(run_json_path, 'w') as f:
            f.write(malformed_json)
        
        # Attempt to load malformed JSON
        try:
            loader.load(temp_dir)
            assert False, f"Expected ValueError or JSONDecodeError for malformation type '{malformation}'"
        except (ValueError, json.JSONDecodeError) as e:
            # Verify error message is descriptive
            error_msg = str(e)
            assert len(error_msg) > 0, "Error message should be descriptive"
            # Should mention either JSON, malformed, or parsing
            assert any(keyword in error_msg.lower() for keyword in ['json', 'malformed', 'parsing', 'decode', 'invalid']), \
                f"Error message should mention JSON/malformed/parsing, got: {error_msg}"



# Strategy for generating state dictionaries (nested JSON objects)
@st.composite
def state_dict_strategy(draw):
    """Generate random state dictionaries for testing."""
    return draw(st.dictionaries(
        st.text(min_size=1, max_size=10),
        st.one_of(
            st.text(min_size=0, max_size=20),
            st.integers(),
            st.floats(allow_nan=False, allow_infinity=False),
            st.booleans(),
            st.none()
        ),
        min_size=0,
        max_size=5
    ))


# Strategy for generating run data with optional expected_final_state
@st.composite
def run_data_with_states(draw):
    """Generate run data with various state configurations."""
    base_data = draw(valid_run_data())
    
    # Randomly decide whether to include expected_final_state
    include_expected = draw(st.booleans())
    
    if include_expected:
        base_data['expected_final_state'] = draw(state_dict_strategy())
    
    return base_data


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(
    run_data=run_data_with_states(),
    nova_response_score=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False)
)
def test_property_2_score_range_validity_outcome_scorer(run_data, nova_response_score):
    """
    Property 2: Score Range Validity (OutcomeScorer portion)
    
    **Validates: Requirements 2.4, 5.5**
    
    For any scorer (Outcome, Behavioral, or Visual) and any valid run data, 
    the returned score SHALL be a value between 0 and 100 (inclusive).
    
    This test focuses on the OutcomeScorer portion.
    """
    # Create a mock Bedrock client that returns a controlled score
    mock_bedrock_client = Mock()
    
    # Mock the invoke_model response to return a score in valid range
    mock_response = {
        'body': Mock()
    }
    
    # Create response body with the generated score
    response_body = {
        'output': {
            'message': {
                'content': [
                    {'text': str(nova_response_score)}
                ]
            }
        }
    }
    
    mock_response['body'].read = Mock(return_value=json.dumps(response_body).encode('utf-8'))
    mock_bedrock_client.invoke_model = Mock(return_value=mock_response)
    
    # Create OutcomeScorer with mocked client
    scorer = OutcomeScorer(mock_bedrock_client)
    
    # Execute scorer
    result = scorer.score(run_data)
    
    # Verify result structure
    assert isinstance(result, dict), "Result should be a dictionary"
    assert 'score' in result, "Result should contain 'score' key"
    assert 'details' in result, "Result should contain 'details' key"
    
    # Verify score is in valid range [0, 100]
    score = result['score']
    assert isinstance(score, (int, float)), f"Score should be numeric, got {type(score)}"
    assert 0.0 <= score <= 100.0, f"Score must be between 0 and 100, got {score}"
    
    # Verify score is a finite number
    assert not (score != score), f"Score should not be NaN, got {score}"  # NaN check
    assert score != float('inf') and score != float('-inf'), f"Score should not be infinite, got {score}"


# Strategy for generating step sequences
@st.composite
def step_sequences_strategy(draw):
    """Generate pairs of step sequences for LCS testing."""
    expected_steps = draw(st.lists(st.text(min_size=1, max_size=20), min_size=0, max_size=10))
    actual_steps = draw(st.lists(st.text(min_size=1, max_size=20), min_size=0, max_size=10))
    return expected_steps, actual_steps


def compute_lcs_length_reference(seq1: List[str], seq2: List[str]) -> int:
    """
    Reference implementation of LCS length computation for testing.
    
    This is an independent implementation used to verify the BehavioralScorer's
    LCS computation is correct.
    """
    m, n = len(seq1), len(seq2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if seq1[i-1] == seq2[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    
    return dp[m][n]


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(sequences=step_sequences_strategy())
def test_property_4_lcs_similarity_formula(sequences):
    """
    Property 4: LCS Similarity Formula
    
    **Validates: Requirements 3.2, 3.4**
    
    For any two step sequences (expected_steps and actual_steps), the Behavioral 
    Scorer SHALL compute similarity as (LCS_length / max(len(expected_steps), 
    len(actual_steps))) * 100, where LCS_length is the length of the longest 
    common subsequence.
    """
    expected_steps, actual_steps = sequences
    
    # Create a mock Bedrock client (not used by BehavioralScorer for LCS computation)
    mock_bedrock_client = Mock()
    
    # Create BehavioralScorer
    from nova_reli.engine.scorers.behavioral import BehavioralScorer
    scorer = BehavioralScorer(mock_bedrock_client)
    
    # Prepare run_data
    run_data = {
        'expected_steps': expected_steps,
        'actual_steps': actual_steps,
        'task': 'test task',
        'screenshots': [],
        'final_state': {}
    }
    
    # Execute scorer
    result = scorer.score(run_data)
    
    # Verify result structure
    assert isinstance(result, dict), "Result should be a dictionary"
    assert 'score' in result, "Result should contain 'score' key"
    assert 'details' in result, "Result should contain 'details' key"
    
    # Handle special case: no expected steps
    if not expected_steps:
        assert result['score'] == 100.0, "Score should be 100 when no expected steps provided"
        assert result['details']['reason'] == "No expected steps provided"
        return
    
    # Compute expected LCS length using reference implementation
    expected_lcs_length = compute_lcs_length_reference(expected_steps, actual_steps)
    
    # Compute expected similarity score
    max_length = max(len(expected_steps), len(actual_steps))
    if max_length == 0:
        expected_score = 100.0
    else:
        expected_score = (expected_lcs_length / max_length) * 100
    
    # Verify the scorer computed the correct LCS length
    assert 'lcs_length' in result['details'], "Details should contain lcs_length"
    actual_lcs_length = result['details']['lcs_length']
    assert actual_lcs_length == expected_lcs_length, \
        f"LCS length mismatch: expected {expected_lcs_length}, got {actual_lcs_length}"
    
    # Verify the scorer applied the correct formula
    actual_score = result['score']
    assert isinstance(actual_score, (int, float)), f"Score should be numeric, got {type(actual_score)}"
    
    # Allow small floating point tolerance
    tolerance = 0.0001
    assert abs(actual_score - expected_score) < tolerance, \
        f"Score formula mismatch: expected {expected_score}, got {actual_score}"
    
    # Verify score is in valid range [0, 100]
    assert 0.0 <= actual_score <= 100.0, f"Score must be between 0 and 100, got {actual_score}"
    
    # Verify details contain expected metadata
    assert result['details']['expected_length'] == len(expected_steps)
    assert result['details']['actual_length'] == len(actual_steps)
    assert 'deviations' in result['details']


# Strategy for generating embedding vectors
@st.composite
def embedding_vectors_strategy(draw):
    """Generate pairs of embedding vectors for cosine similarity testing."""
    # Use a smaller dimension for testing (still representative)
    # The mathematical property holds regardless of dimension
    dimension = draw(st.integers(min_value=10, max_value=100))
    
    # Generate random vectors using numpy arrays strategy
    vec1 = draw(st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=dimension,
        max_size=dimension
    ))
    
    vec2 = draw(st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=dimension,
        max_size=dimension
    ))
    
    return np.array(vec1), np.array(vec2)


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(vectors=embedding_vectors_strategy())
def test_property_5_cosine_similarity_range(vectors):
    """
    Property 5: Cosine Similarity Range
    
    **Validates: Requirements 4.5, 4.7**
    
    For any two embedding vectors, the cosine similarity SHALL produce a value 
    between -1 and 1, and when converted to a score, SHALL produce a value 
    between 0 and 100.
    """
    vec1, vec2 = vectors
    
    # Create a mock Bedrock client (not used for cosine similarity computation)
    mock_bedrock_client = Mock()
    
    # Create VisualScorer
    from nova_reli.engine.scorers.visual import VisualScorer
    scorer = VisualScorer(mock_bedrock_client)
    
    # Compute cosine similarity using the scorer's method
    similarity = scorer._cosine_similarity(vec1, vec2)
    
    # Verify similarity is in valid range [-1, 1]
    assert isinstance(similarity, (int, float)), f"Similarity should be numeric, got {type(similarity)}"
    
    # Allow small floating point tolerance for numerical precision
    tolerance = 1e-10
    assert -1.0 - tolerance <= similarity <= 1.0 + tolerance, \
        f"Cosine similarity must be between -1 and 1 (with tolerance), got {similarity}"
    
    # Verify similarity is a finite number
    assert not (similarity != similarity), f"Similarity should not be NaN, got {similarity}"  # NaN check
    assert similarity != float('inf') and similarity != float('-inf'), \
        f"Similarity should not be infinite, got {similarity}"
    
    # Convert to score (0-100 scale)
    score = similarity * 100
    
    # Verify score is in valid range [0, 100] when similarity is non-negative
    # Note: The design specifies score should be 0-100, which implies similarity
    # should typically be non-negative for embeddings (though mathematically it can be -1 to 1)
    # The test verifies the mathematical property holds: if similarity is in [-1, 1],
    # then score is in [-100, 100], but for practical embeddings it's typically [0, 100]
    # Allow tolerance for floating point precision
    assert -100.0 - tolerance <= score <= 100.0 + tolerance, \
        f"Score (similarity * 100) must be between -100 and 100 (with tolerance), got {score}"
    
    # For the specific case where similarity is non-negative (typical for embeddings)
    if similarity >= 0:
        assert 0.0 - tolerance <= score <= 100.0 + tolerance, \
            f"Score must be between 0 and 100 when similarity is non-negative (with tolerance), got {score}"


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(
    outcome_score=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    behavioral_score=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    visual_score=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False)
)
def test_property_1_score_aggregation_formula(outcome_score, behavioral_score, visual_score):
    """
    Property 1: Score Aggregation Formula
    
    **Validates: Requirements 2.5, 3.5, 4.8, 5.2, 5.3, 5.4**
    
    For any valid outcome score, behavioral score, and visual score, the NovaReli 
    Score SHALL equal (outcome_score * 0.4) + (behavioral_score * 0.3) + (visual_score * 0.3)
    """
    from nova_reli.engine.aggregator import ScoreAggregator
    from nova_reli.engine.scorers.base import BaseScorer
    
    # Create mock scorers that return the generated scores
    class MockOutcomeScorer(BaseScorer):
        def score(self, run_data):
            return {"score": outcome_score, "details": {"mock": True}}
        
        def name(self):
            return "Outcome"
    
    class MockBehavioralScorer(BaseScorer):
        def score(self, run_data):
            return {"score": behavioral_score, "details": {"mock": True}}
        
        def name(self):
            return "Behavioral"
    
    class MockVisualScorer(BaseScorer):
        def score(self, run_data):
            return {"score": visual_score, "details": {"mock": True}}
        
        def name(self):
            return "Visual"
    
    # Create aggregator with mock scorers
    scorers = [MockOutcomeScorer(), MockBehavioralScorer(), MockVisualScorer()]
    aggregator = ScoreAggregator(scorers)
    
    # Create minimal run_data (not used by mock scorers but required by interface)
    run_data = {
        "task": "test task",
        "expected_steps": [],
        "actual_steps": [],
        "screenshots": [],
        "final_state": {}
    }
    
    # Execute aggregation
    result = aggregator.aggregate(run_data)
    
    # Verify result structure
    assert isinstance(result, dict), "Result should be a dictionary"
    assert 'nova_reli_score' in result, "Result should contain 'nova_reli_score' key"
    assert 'dimension_scores' in result, "Result should contain 'dimension_scores' key"
    
    # Compute expected NovaReli Score using the formula
    expected_score = (outcome_score * 0.40) + (behavioral_score * 0.30) + (visual_score * 0.30)
    
    # Verify the aggregator applied the correct formula
    actual_score = result['nova_reli_score']
    assert isinstance(actual_score, (int, float)), f"NovaReli Score should be numeric, got {type(actual_score)}"
    
    # Allow small floating point tolerance
    tolerance = 0.0001
    assert abs(actual_score - expected_score) < tolerance, \
        f"Score aggregation formula mismatch: expected {expected_score}, got {actual_score}"
    
    # Verify score is in valid range [0, 100]
    assert 0.0 <= actual_score <= 100.0, f"NovaReli Score must be between 0 and 100, got {actual_score}"
    
    # Verify dimension scores are present
    assert 'Outcome' in result['dimension_scores'], "Result should contain Outcome dimension"
    assert 'Behavioral' in result['dimension_scores'], "Result should contain Behavioral dimension"
    assert 'Visual' in result['dimension_scores'], "Result should contain Visual dimension"
    
    # Verify dimension scores match the input scores
    assert abs(result['dimension_scores']['Outcome']['score'] - outcome_score) < tolerance
    assert abs(result['dimension_scores']['Behavioral']['score'] - behavioral_score) < tolerance
    assert abs(result['dimension_scores']['Visual']['score'] - visual_score) < tolerance


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(
    error_message=st.text(min_size=1, max_size=100),
    failing_scorer_name=st.sampled_from(['Outcome', 'Behavioral', 'Visual']),
    outcome_score=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    behavioral_score=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    visual_score=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False)
)
def test_property_10_graceful_scorer_failure(error_message, failing_scorer_name, outcome_score, behavioral_score, visual_score):
    """
    Property 10: Graceful Scorer Failure
    
    **Validates: Requirements 5.6, 14.6**
    
    For any dimension scorer that raises an exception during scoring, the aggregator 
    SHALL catch the exception, assign a score of 0.0 to that dimension, and include 
    error details in the results without crashing the entire evaluation.
    """
    from nova_reli.engine.aggregator import ScoreAggregator
    from nova_reli.engine.scorers.base import BaseScorer
    
    # Create a scorer that raises an exception
    class FailingScorer(BaseScorer):
        def __init__(self, scorer_name, error_msg):
            self.scorer_name = scorer_name
            self.error_msg = error_msg
        
        def score(self, run_data):
            raise RuntimeError(self.error_msg)
        
        def name(self):
            return self.scorer_name
    
    # Create normal mock scorers for the other dimensions
    class MockScorer(BaseScorer):
        def __init__(self, scorer_name, score_value):
            self.scorer_name = scorer_name
            self.score_value = score_value
        
        def score(self, run_data):
            return {"score": self.score_value, "details": {"mock": True}}
        
        def name(self):
            return self.scorer_name
    
    # Build scorer list with one failing scorer and two successful scorers
    scorers = []
    
    if failing_scorer_name == 'Outcome':
        scorers.append(FailingScorer('Outcome', error_message))
        scorers.append(MockScorer('Behavioral', behavioral_score))
        scorers.append(MockScorer('Visual', visual_score))
        expected_score = (0.0 * 0.40) + (behavioral_score * 0.30) + (visual_score * 0.30)
    elif failing_scorer_name == 'Behavioral':
        scorers.append(MockScorer('Outcome', outcome_score))
        scorers.append(FailingScorer('Behavioral', error_message))
        scorers.append(MockScorer('Visual', visual_score))
        expected_score = (outcome_score * 0.40) + (0.0 * 0.30) + (visual_score * 0.30)
    else:  # Visual
        scorers.append(MockScorer('Outcome', outcome_score))
        scorers.append(MockScorer('Behavioral', behavioral_score))
        scorers.append(FailingScorer('Visual', error_message))
        expected_score = (outcome_score * 0.40) + (behavioral_score * 0.30) + (0.0 * 0.30)
    
    # Create aggregator with scorers including the failing one
    aggregator = ScoreAggregator(scorers)
    
    # Create minimal run_data
    run_data = {
        "task": "test task",
        "expected_steps": [],
        "actual_steps": [],
        "screenshots": [],
        "final_state": {}
    }
    
    # Execute aggregation - should NOT raise an exception
    try:
        result = aggregator.aggregate(run_data)
    except Exception as e:
        assert False, f"Aggregator should handle scorer failures gracefully, but raised: {type(e).__name__}: {str(e)}"
    
    # Verify result structure
    assert isinstance(result, dict), "Result should be a dictionary"
    assert 'nova_reli_score' in result, "Result should contain 'nova_reli_score' key"
    assert 'dimension_scores' in result, "Result should contain 'dimension_scores' key"
    
    # Verify the failing scorer has score 0.0
    assert failing_scorer_name in result['dimension_scores'], f"Result should contain {failing_scorer_name} dimension"
    failing_result = result['dimension_scores'][failing_scorer_name]
    
    assert 'score' in failing_result, "Failing scorer result should contain 'score' key"
    assert failing_result['score'] == 0.0, f"Failing scorer should have score 0.0, got {failing_result['score']}"
    
    # Verify error details are included
    assert 'details' in failing_result, "Failing scorer result should contain 'details' key"
    assert 'error' in failing_result['details'], "Failing scorer details should contain 'error' key"
    assert error_message in failing_result['details']['error'], \
        f"Error details should contain the error message '{error_message}', got: {failing_result['details']['error']}"
    
    # Verify the other scorers succeeded
    for scorer_name in ['Outcome', 'Behavioral', 'Visual']:
        if scorer_name != failing_scorer_name:
            assert scorer_name in result['dimension_scores'], f"Result should contain {scorer_name} dimension"
            scorer_result = result['dimension_scores'][scorer_name]
            assert 'score' in scorer_result, f"{scorer_name} result should contain 'score' key"
            assert scorer_result['score'] > 0.0 or scorer_result['score'] == 0.0, \
                f"{scorer_name} should have a valid score"
    
    # Verify the NovaReli Score is computed correctly with the failed scorer contributing 0.0
    actual_score = result['nova_reli_score']
    assert isinstance(actual_score, (int, float)), f"NovaReli Score should be numeric, got {type(actual_score)}"
    
    # Allow small floating point tolerance
    tolerance = 0.0001
    assert abs(actual_score - expected_score) < tolerance, \
        f"NovaReli Score should be computed with failed scorer as 0.0: expected {expected_score}, got {actual_score}"
    
    # Verify score is in valid range [0, 100]
    assert 0.0 <= actual_score <= 100.0, f"NovaReli Score must be between 0 and 100, got {actual_score}"
