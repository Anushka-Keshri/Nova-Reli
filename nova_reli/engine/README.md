# NovaReli - AI Agent Reliability Evaluation Engine

**NovaReli** is a Python-based evaluation engine that analyzes AI agent execution traces and produces an explainable reliability score. Built for the Amazon Nova AI Hackathon, NovaReli leverages Amazon Nova models via AWS Bedrock for intelligent analysis, reasoning, and visual similarity scoring.

## 🎯 Overview

NovaReli evaluates AI agent runs across three key dimensions:

- **Outcome Success (40%)**: Did the agent achieve its intended final state?
- **Behavioral Correctness (30%)**: Did the agent follow the expected execution path?
- **Visual State Fidelity (30%)**: Do the screenshots match visual expectations?

These dimensions are aggregated into a single **NovaReli Score** (0-100) that represents overall agent reliability.

## 🚀 Features

- **Amazon Nova Integration**: Uses Nova 2 Lite for reasoning and Nova Multimodal Embeddings for visual analysis
- **Explainable Scores**: AI-generated explanations for every evaluation
- **Interactive Dashboard**: Beautiful Streamlit-based visualization
- **CLI Interface**: Command-line tool for automated workflows
- **Property-Based Testing**: Comprehensive test suite with 100+ test iterations
- **Nova Act Compatible**: Works with Amazon Nova Act agent traces

## 📋 Requirements

- Python 3.8 or higher
- AWS Account with Bedrock access
- AWS credentials configured
- Amazon Nova models enabled in your AWS region

## 🔧 Installation

### 1. Clone or Download the Repository

```bash
git clone <repository-url>
cd nova_reli
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

The main dependencies are:
- `boto3` - AWS SDK for Python
- `numpy` - Numerical operations
- `streamlit` - Interactive dashboard
- `Pillow` - Image processing
- `pytest` - Testing framework
- `hypothesis` - Property-based testing
- `python-dotenv` - Environment variable management

### 3. Configure AWS Credentials

NovaReli requires AWS credentials to access Amazon Bedrock and Nova models. You have three options:

#### Option 1: Environment Variables (Recommended for CI/CD)

```bash
export AWS_ACCESS_KEY_ID=your_access_key_id
export AWS_SECRET_ACCESS_KEY=your_secret_access_key
export AWS_REGION=us-east-1
```

#### Option 2: AWS Credentials File (Recommended for Local Development)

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

#### Option 3: .env File (Alternative for Local Development)

1. Copy the example environment file:
   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and add your credentials:
   ```
   AWS_ACCESS_KEY_ID=your_access_key_id
   AWS_SECRET_ACCESS_KEY=your_secret_access_key
   AWS_REGION=us-east-1
   ```

**⚠️ IMPORTANT**: Never commit your `.env` file to version control! It's already in `.gitignore`.

### 4. Required IAM Permissions

Your AWS credentials need permission to invoke Bedrock models:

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

### 5. Enable Nova Models

Ensure Amazon Nova models are enabled in your AWS Bedrock console:
1. Go to AWS Bedrock console
2. Navigate to "Model access"
3. Enable "Amazon Nova 2 Lite" and "Amazon Nova Multimodal Embeddings"

## 🎮 Usage

### Command-Line Interface (CLI)

Evaluate an agent run from the command line:

```bash
python main.py runs/run_1
```

This will:
1. Load the run data from the specified directory
2. Evaluate across all three dimensions
3. Print scores and explanations to the console
4. Launch the interactive Streamlit dashboard

**Example Output:**

```
Evaluating run: runs/run_1
============================================================

Task: Navigate to Amazon homepage and search for 'AWS Bedrock'

============================================================
EVALUATION RESULTS
============================================================

Outcome Score:     95.00 / 100  (Weight: 40%)
Behavioral Score:  88.50 / 100  (Weight: 30%)
Visual Score:      92.30 / 100  (Weight: 30%)

------------------------------------------------------------
NovaReli Score:    92.11 / 100
============================================================

EXPLANATION:
------------------------------------------------------------
The agent performed exceptionally well, achieving a high NovaReli Score
of 92.11. The outcome was nearly perfect with the correct final state...

RECOMMENDATIONS:
------------------------------------------------------------
Excellent performance! No major improvements needed...
```

### Streamlit Dashboard

Launch the dashboard directly:

```bash
streamlit run dashboard.py
```

Then enter a run directory in the sidebar (e.g., `runs/run_1`).

The dashboard displays:
- **NovaReli Score Gauge**: Color-coded overall score (green/yellow/red)
- **Dimension Breakdown**: Progress bars for each evaluation dimension
- **Screenshot Gallery**: All screenshots from the agent run
- **Expected vs Actual Comparison**: Side-by-side visual comparison (if available)
- **Nova Explanation**: AI-generated analysis of the results
- **Recommendations**: AI-generated suggestions for improvement

### Programmatic Usage

Use NovaReli in your Python code:

```python
from nova_reli.engine.engine import NovaReliEngine

# Initialize engine
engine = NovaReliEngine()

# Evaluate a run
result = engine.evaluate('runs/run_1')

# Access scores
print(f"NovaReli Score: {result['nova_reli_score']:.2f}")
print(f"Outcome: {result['dimension_scores']['Outcome']['score']:.2f}")
print(f"Behavioral: {result['dimension_scores']['Behavioral']['score']:.2f}")
print(f"Visual: {result['dimension_scores']['Visual']['score']:.2f}")

# Access explanations
print(f"Explanation: {result['explanation']}")
print(f"Recommendations: {result['recommendations']}")
```

## 📁 Run Data Format

NovaReli expects run data in the following format:

### Directory Structure

```
runs/run_1/
├── run.json          # Run metadata and trace
├── step1.png         # Screenshot from step 1
├── step2.png         # Screenshot from step 2
├── step3.png         # Screenshot from step 3
└── expected_final.png # Expected final screenshot (optional)
```

### run.json Schema

```json
{
  "task": "Description of what the agent should do",
  "expected_steps": [
    "Step 1: Navigate to homepage",
    "Step 2: Click search box",
    "Step 3: Enter search term"
  ],
  "actual_steps": [
    "Step 1: Navigate to homepage",
    "Step 2: Click search box",
    "Step 3: Enter search term"
  ],
  "screenshots": [
    "step1.png",
    "step2.png",
    "step3.png"
  ],
  "final_state": {
    "url": "https://example.com/search?q=aws+bedrock",
    "page_title": "Search Results"
  },
  "expected_final_state": {
    "url": "https://example.com/search?q=aws+bedrock",
    "page_title": "Search Results"
  },
  "expected_final_screenshot": "expected_final.png"
}
```

**Required Fields:**
- `task`: String describing the agent's task
- `expected_steps`: List of expected action descriptions
- `actual_steps`: List of actual actions the agent took
- `screenshots`: List of screenshot filenames
- `final_state`: Dictionary representing the final state achieved

**Optional Fields:**
- `expected_final_state`: Dictionary representing the desired final state
- `expected_final_screenshot`: Filename of the expected final screenshot

## 🤖 Nova Act Compatibility

NovaReli is compatible with Amazon Nova Act agent traces. If you're using Nova Act, you can convert traces to NovaReli format:

```python
def convert_nova_act_trace(nova_act_trace):
    """Convert Nova Act trace to NovaReli format."""
    return {
        "task": nova_act_trace["task_description"],
        "actual_steps": nova_act_trace["actions"],
        "expected_steps": [],  # Provide separately or generate
        "screenshots": nova_act_trace["screenshots"],
        "final_state": nova_act_trace["final_state"]
    }
```

## 📊 Understanding NovaReli Scores

### Score Ranges

- **80-100 (Green)**: Excellent performance, agent is highly reliable
- **50-79 (Yellow)**: Moderate performance, some issues detected
- **0-49 (Red)**: Poor performance, significant issues detected

### Dimension Weights

The NovaReli Score is calculated as:

```
NovaReli Score = (Outcome × 0.40) + (Behavioral × 0.30) + (Visual × 0.30)
```

### Outcome Scorer (40%)

Evaluates how well the agent achieved its intended final state:
- Compares `expected_final_state` with `actual final_state`
- Uses Amazon Nova Lite for partial credit determination
- Returns 100 if states match exactly
- Returns 0-100 based on similarity for partial matches

### Behavioral Scorer (30%)

Evaluates how closely the agent followed the expected execution path:
- Compares `expected_steps` with `actual_steps`
- Uses Longest Common Subsequence (LCS) algorithm
- Formula: `(LCS_length / max(expected_length, actual_length)) × 100`
- Identifies deviation points

### Visual Scorer (30%)

Evaluates visual similarity between expected and actual screenshots:
- Compares final screenshot with `expected_final_screenshot`
- Uses Amazon Nova Multimodal Embeddings for image analysis
- Computes cosine similarity between embeddings
- Returns 100 if no expected screenshot is provided

## 🧪 Testing

NovaReli includes a comprehensive test suite with both unit tests and property-based tests.

### Run All Tests

```bash
pytest
```

### Run with Coverage

```bash
pytest --cov=nova_reli --cov-report=html
```

### Run Property-Based Tests Only

```bash
pytest tests/test_properties.py -v
```

### Test Structure

- **Unit Tests**: Test specific examples and edge cases
- **Property-Based Tests**: Test universal properties across 100+ generated inputs
- **Integration Tests**: Test end-to-end evaluation pipeline

## 🔍 Troubleshooting

### AWS Credentials Error

**Error**: `Unable to locate credentials`

**Solution**: Ensure AWS credentials are configured using one of the three methods described in the Installation section.

### Bedrock Access Error

**Error**: `AccessDeniedException` or `Model not found`

**Solution**: 
1. Verify Nova models are enabled in AWS Bedrock console
2. Check IAM permissions include `bedrock:InvokeModel`
3. Ensure you're using a supported region (e.g., `us-east-1`)

### Missing Screenshot Error

**Error**: `Screenshot not found: step1.png`

**Solution**: Ensure all screenshots referenced in `run.json` exist in the run directory.

### Malformed JSON Error

**Error**: `Invalid data: Missing required field: task`

**Solution**: Verify `run.json` includes all required fields: `task`, `expected_steps`, `actual_steps`, `screenshots`, `final_state`.

### Streamlit Not Found

**Error**: `streamlit: command not found`

**Solution**: Install Streamlit: `pip install streamlit`

## 📚 Architecture

NovaReli follows a modular scorer architecture:

```
┌─────────────────────────────────────────┐
│         CLI / Dashboard                  │
│      (main.py / dashboard.py)            │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│        NovaReli Engine                   │
│         (engine.py)                      │
│  ┌──────────┐ ┌──────────┐ ┌─────────┐ │
│  │ Loader   │ │Aggregator│ │Reporter │ │
│  └──────────┘ └──────────┘ └─────────┘ │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│        Scorer Components                 │
│  ┌──────────┐ ┌──────────┐ ┌─────────┐ │
│  │ Outcome  │ │Behavioral│ │ Visual  │ │
│  └──────────┘ └──────────┘ └─────────┘ │
└──────────────┬──────────────────────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│        AWS Bedrock (boto3)               │
│  ┌──────────────┐ ┌──────────────────┐  │
│  │ Nova 2 Lite  │ │Nova Multimodal   │  │
│  │  (Reasoning) │ │  Embeddings      │  │
│  └──────────────┘ └──────────────────┘  │
└─────────────────────────────────────────┘
```

## 🤝 Contributing

This project was built for the Amazon Nova AI Hackathon. Contributions, issues, and feature requests are welcome!

## 📄 License

This project is provided as-is for the Amazon Nova AI Hackathon.

## 🙏 Acknowledgments

- Built with Amazon Nova models via AWS Bedrock
- Powered by Streamlit for interactive visualization
- Uses Hypothesis for property-based testing

## 📞 Support

For issues or questions:
1. Check the Troubleshooting section above
2. Review AWS Bedrock documentation
3. Verify your AWS credentials and permissions

---

**Built with ❤️ for the Amazon Nova AI Hackathon**
