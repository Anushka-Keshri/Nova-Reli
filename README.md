# NovaReli - AI Agent Reliability Evaluation Engine

**Powered by Amazon Nova AI Models**

NovaReli is an evaluation framework for assessing AI agent reliability across three key dimensions: Outcome Success, Behavioral Correctness, and Visual State Fidelity. Built for the Amazon Nova AI Hackathon, it leverages Amazon Nova Lite and Nova Multimodal Embeddings to provide intelligent, explainable reliability scores.

## Features

- **Multi-Dimensional Evaluation**: Assesses agents across Outcome (40%), Behavioral (30%), and Visual (30%) dimensions
- **Amazon Nova Integration**: Uses Nova Lite for outcome analysis and explanations, Nova Multimodal Embeddings for visual comparison
- **Explainable Scores**: AI-generated explanations and recommendations for every evaluation
- **Dual Interface**: Command-line tool for automation, Streamlit dashboard for interactive visualization
- **Comprehensive Testing**: 96 unit tests with 100% pass rate, including property-based tests
- **Nova Act Compatible**: Works seamlessly with execution traces from Amazon Nova Act

## Installation

### Prerequisites

- Python 3.8 or higher
- AWS account with Bedrock access
- Amazon Nova models enabled in AWS Bedrock (us-east-1 region)

### Install Dependencies

```bash
pip install -r requirements.txt
```

### AWS Credentials Setup

NovaReli requires AWS credentials to access Amazon Bedrock. Choose one of three methods:

#### Method 1: Environment Variables

```bash
export AWS_ACCESS_KEY_ID=your_access_key_id
export AWS_SECRET_ACCESS_KEY=your_secret_access_key
export AWS_REGION=us-east-1
```

#### Method 2: AWS Credentials File

Create or edit `~/.aws/credentials`:

```ini
[default]
aws_access_key_id = your_access_key_id
aws_secret_access_key = your_secret_access_key
```

And `~/.aws/config`:

```ini
[default]
region = us-east-1
```

#### Method 3: .env File (Recommended for Development)

1. Copy the example file:
   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and add your credentials:
   ```
   AWS_ACCESS_KEY_ID=your_access_key_id
   AWS_SECRET_ACCESS_KEY=your_secret_access_key
   AWS_REGION=us-east-1
   ```

3. **Important**: Never commit `.env` to version control!

## Usage

### Command-Line Interface

Evaluate a run directory:

```bash
python main.py runs/run_1
```

Output includes:
- Task description
- Outcome Score (with 40% weight)
- Behavioral Score (with 30% weight)
- Visual Score (with 30% weight)
- Overall NovaReli Score (0-100)
- AI-generated explanation
- AI-generated recommendations
- Automatic Streamlit dashboard launch

### Streamlit Dashboard

Launch the interactive dashboard:

```bash
streamlit run dashboard.py
```

Or let the CLI launch it automatically after evaluation.

Dashboard features:
- Color-coded NovaReli Score gauge (green/yellow/red)
- Dimension breakdown with progress bars
- Screenshot gallery
- Expected vs Actual screenshot comparison
- Visual similarity overlay
- Expandable explanation and recommendations panels
- Detailed dimension information viewer

### Programmatic Usage

```python
from nova_reli.engine.engine import NovaReliEngine

# Initialize engine
engine = NovaReliEngine()

# Evaluate a run
result = engine.evaluate('runs/run_1')

# Access results
print(f"NovaReli Score: {result['nova_reli_score']:.2f}/100")
print(f"Explanation: {result['explanation']}")
print(f"Recommendations: {result['recommendations']}")

# Access dimension scores
outcome_score = result['dimension_scores']['Outcome']['score']
behavioral_score = result['dimension_scores']['Behavioral']['score']
visual_score = result['dimension_scores']['Visual']['score']
```

## Run Data Format

NovaReli expects run directories with the following structure:

```
runs/run_1/
├── run.json           # Required: Run metadata and execution trace
├── step1.png          # Required: Screenshots referenced in run.json
├── step2.png
├── step3.png
└── expected_final.png # Optional: Expected final screenshot
```

### run.json Schema

```json
{
  "task": "Description of the agent's task",
  "expected_steps": [
    "Step 1 description",
    "Step 2 description",
    "Step 3 description"
  ],
  "actual_steps": [
    "Actual step 1",
    "Actual step 2",
    "Actual step 3"
  ],
  "screenshots": [
    "step1.png",
    "step2.png",
    "step3.png"
  ],
  "final_state": {
    "key": "value",
    "status": "completed"
  },
  "expected_final_state": {
    "key": "value",
    "status": "completed"
  },
  "expected_final_screenshot": "expected_final.png"
}
```

**Required Fields:**
- `task` (string): Description of what the agent should accomplish
- `expected_steps` (array): List of expected action descriptions
- `actual_steps` (array): List of actual actions taken by the agent
- `screenshots` (array): List of screenshot filenames
- `final_state` (object): Final state achieved by the agent

**Optional Fields:**
- `expected_final_state` (object): Expected final state for comparison
- `expected_final_screenshot` (string): Expected final screenshot filename

## Example Runs

Two example runs are included:

### run_1: High-Scoring Example
- **Expected Score**: ~100/100
- **Characteristics**: Perfect execution with all steps matching, correct final state, identical screenshots
- **Use Case**: Demonstrates a highly reliable agent

### run_2: Low-Scoring Example
- **Expected Score**: ~35/100
- **Characteristics**: Significant deviations in steps, wrong final state, different screenshots
- **Use Case**: Demonstrates an unreliable agent with multiple failures

Test them:
```bash
python main.py runs/run_1
python main.py runs/run_2
```

## Evaluation Dimensions

### 1. Outcome Success (40% weight)
Evaluates whether the agent achieved the intended final state.

- **100 points**: Exact match with expected final state
- **0-99 points**: Partial credit determined by Amazon Nova Lite based on semantic similarity
- **0 points**: Completely different or missing final state

### 2. Behavioral Correctness (30% weight)
Evaluates whether the agent followed the expected execution path.

- Uses Longest Common Subsequence (LCS) algorithm
- **Score**: (LCS_length / max(expected_length, actual_length)) × 100
- **100 points**: All steps match in correct order
- **0 points**: No steps match

### 3. Visual State Fidelity (30% weight)
Evaluates whether screenshots match visual expectations.

- Uses Amazon Nova Multimodal Embeddings for visual similarity
- Compares final screenshot with expected final screenshot
- **Score**: Cosine similarity × 100
- **100 points**: Identical or near-identical screenshots
- **0 points**: Completely different screenshots

### NovaReli Score Calculation

```
NovaReli Score = (Outcome × 0.40) + (Behavioral × 0.30) + (Visual × 0.30)
```

## Score Interpretation

- **80-100**: Excellent - Agent is highly reliable
- **50-79**: Good - Agent is mostly reliable with minor issues
- **0-49**: Poor - Agent has significant reliability problems

## Nova Act Compatibility

NovaReli is designed to work with execution traces from Amazon Nova Act. To use:

1. Export Nova Act execution trace to run.json format
2. Include screenshots captured during execution
3. Run NovaReli evaluation

## Architecture

```
NovaReliEngine (Orchestrator)
├── RunLoader (Data Loading)
├── Scorers
│   ├── OutcomeScorer (Nova Lite)
│   ├── BehavioralScorer (LCS Algorithm)
│   └── VisualScorer (Nova Embeddings)
├── ScoreAggregator (Weighted Scoring)
└── ResultReporter (Nova Lite Explanations)
```

## Testing

Run the full test suite:

```bash
pytest tests/ -v
```

Test coverage:
- 96 unit tests
- 11 property-based tests (100+ iterations each)
- 9 integration tests
- 100% pass rate

## Troubleshooting

### AWS Credentials Error

**Error**: `Unable to locate credentials`

**Solution**: Ensure AWS credentials are configured using one of the three methods above. Verify with:
```bash
aws sts get-caller-identity
```

### Bedrock Access Error

**Error**: `AccessDeniedException` or `Model not found`

**Solution**: 
1. Ensure Amazon Bedrock is enabled in your AWS account
2. Enable Nova models in the AWS Bedrock console (us-east-1 region)
3. Verify IAM permissions include `bedrock:InvokeModel`

### Missing Screenshots Error

**Error**: `Screenshot file not found`

**Solution**: Ensure all screenshots referenced in run.json exist in the run directory with correct filenames.

### Malformed JSON Error

**Error**: `Invalid JSON` or `Missing required fields`

**Solution**: Validate run.json against the schema above. Ensure all required fields are present.

### Streamlit Not Found

**Warning**: `Streamlit not found`

**Solution**: Install Streamlit:
```bash
pip install streamlit
```

## Requirements

See `requirements.txt` for full list. Key dependencies:
- boto3 (AWS SDK)
- numpy (Numerical computing)
- streamlit (Dashboard)
- Pillow (Image processing)
- pytest (Testing)
- hypothesis (Property-based testing)
- python-dotenv (Environment variables)

## License

This project was created for the Amazon Nova AI Hackathon.

## Acknowledgments

- Built with Amazon Nova Lite and Nova Multimodal Embeddings
- Inspired by the need for reliable AI agent evaluation
- Created for the Amazon Nova AI Hackathon

## Contact

For questions or issues, please open an issue on the project repository.
