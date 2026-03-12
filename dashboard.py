"""
NovaReli Streamlit Dashboard

Interactive web-based visualization for NovaReli evaluation results.
Displays scores, dimension breakdowns, screenshots, and AI-generated explanations.

Usage:
    streamlit run dashboard.py
    
The dashboard expects NOVARELI_RUN_DIR environment variable to be set.
"""

import streamlit as st
import os
import sys
from pathlib import Path
from nova_reli.engine.engine import NovaReliEngine


def get_score_color(score: float) -> str:
    """Return color based on score threshold."""
    if score >= 80:
        return "#28a745"  # Green
    elif score >= 50:
        return "#ffc107"  # Yellow
    else:
        return "#dc3545"  # Red


def display_score_gauge(score: float, title: str):
    """Display a score gauge with color coding."""
    color = get_score_color(score)
    
    st.markdown(
        f"""
        <div style="text-align: center; padding: 20px; background-color: {color}20; border-radius: 10px; border: 3px solid {color};">
            <h2 style="margin: 0; color: {color};">{title}</h2>
            <h1 style="margin: 10px 0; font-size: 4em; color: {color};">{score:.1f}</h1>
            <p style="margin: 0; font-size: 1.2em; color: {color};">out of 100</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def display_dimension_breakdown(dimension_scores: dict):
    """Display dimension scores with progress bars."""
    st.subheader("Dimension Breakdown")
    
    dimensions = [
        ("Outcome", dimension_scores['Outcome']['score'], 40),
        ("Behavioral", dimension_scores['Behavioral']['score'], 30),
        ("Visual", dimension_scores['Visual']['score'], 30)
    ]
    
    for name, score, weight in dimensions:
        col1, col2, col3 = st.columns([2, 3, 1])
        
        with col1:
            st.write(f"**{name}**")
        
        with col2:
            # Create progress bar with color
            color = get_score_color(score)
            st.markdown(
                f"""
                <div style="background-color: #e0e0e0; border-radius: 5px; height: 25px; position: relative;">
                    <div style="background-color: {color}; width: {score}%; height: 100%; border-radius: 5px;"></div>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        with col3:
            st.write(f"{score:.1f}% (×{weight}%)")


def display_screenshot_gallery(run_dir: str, screenshots: list):
    """Display screenshot gallery."""
    st.subheader("Screenshot Gallery")
    
    if not screenshots:
        st.info("No screenshots available")
        return
    
    # Display screenshots in a grid
    cols_per_row = 3
    for i in range(0, len(screenshots), cols_per_row):
        cols = st.columns(cols_per_row)
        for j, col in enumerate(cols):
            idx = i + j
            if idx < len(screenshots):
                screenshot_path = os.path.join(run_dir, screenshots[idx])
                if os.path.exists(screenshot_path):
                    with col:
                        st.image(screenshot_path, caption=f"Step {idx + 1}", use_container_width=True)


def display_screenshot_comparison(run_dir: str, expected_screenshot: str, actual_screenshot: str, similarity: float):
    """Display side-by-side screenshot comparison."""
    st.subheader("Expected vs Actual Comparison")
    
    col1, col2 = st.columns(2)
    
    expected_path = os.path.join(run_dir, expected_screenshot)
    actual_path = os.path.join(run_dir, actual_screenshot)
    
    with col1:
        st.write("**Expected Final Screenshot**")
        if os.path.exists(expected_path):
            st.image(expected_path, use_container_width=True)
        else:
            st.error(f"Screenshot not found: {expected_screenshot}")
    
    with col2:
        st.write("**Actual Final Screenshot**")
        if os.path.exists(actual_path):
            st.image(actual_path, use_container_width=True)
        else:
            st.error(f"Screenshot not found: {actual_screenshot}")
    
    # Display similarity score
    color = get_score_color(similarity * 100)
    st.markdown(
        f"""
        <div style="text-align: center; padding: 10px; background-color: {color}20; border-radius: 5px; margin-top: 10px;">
            <p style="margin: 0; font-size: 1.2em; color: {color};">
                Visual Similarity: <strong>{similarity * 100:.1f}%</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


def main():
    """Main dashboard application."""
    
    # Page configuration
    st.set_page_config(
        page_title="NovaReli Dashboard",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Title
    st.title("🤖 NovaReli - AI Agent Reliability Dashboard")
    st.markdown("*Powered by Amazon Nova AI Models*")
    
    # Get run directory from environment variable or query params
    run_dir = os.environ.get('NOVARELI_RUN_DIR')
    
    if not run_dir:
        # Try to get from query params
        query_params = st.query_params
        run_dir = query_params.get('run_dir')
    
    # Sidebar for run selection
    with st.sidebar:
        st.header("Run Selection")
        
        # Allow manual run directory input
        if not run_dir:
            run_dir = st.text_input(
                "Run Directory",
                value="runs/run_1",
                help="Enter the path to the run directory"
            )
        else:
            st.info(f"Current run: `{run_dir}`")
            if st.button("Change Run"):
                run_dir = st.text_input(
                    "New Run Directory",
                    value=run_dir,
                    help="Enter the path to the run directory"
                )
        
        st.markdown("---")
        st.markdown("### About NovaReli")
        st.markdown("""
        NovaReli evaluates AI agent reliability across three dimensions:
        
        - **Outcome (40%)**: Did the agent achieve the intended final state?
        - **Behavioral (30%)**: Did the agent follow the expected execution path?
        - **Visual (30%)**: Do the screenshots match expectations?
        
        Scores are aggregated into a single NovaReli Score (0-100).
        """)
    
    # Validate run directory
    if not run_dir:
        st.warning("Please specify a run directory to evaluate.")
        st.stop()
    
    if not os.path.exists(run_dir):
        st.error(f"Run directory does not exist: {run_dir}")
        st.stop()
    
    # Run evaluation
    with st.spinner("Running NovaReli evaluation..."):
        try:
            engine = NovaReliEngine()
            result = engine.evaluate(run_dir)
        except Exception as e:
            st.error(f"Evaluation failed: {e}")
            st.stop()
    
    # Check for errors
    if "error" in result:
        st.error(f"Evaluation error: {result['error']}")
        st.stop()
    
    # Display task
    st.markdown(f"### Task: {result['task']}")
    st.markdown("---")
    
    # Display NovaReli Score gauge
    display_score_gauge(result['nova_reli_score'], "NovaReli Score")
    
    st.markdown("---")
    
    # Display dimension breakdown
    display_dimension_breakdown(result['dimension_scores'])
    
    st.markdown("---")
    
    # Display screenshot gallery
    dimension_scores = result['dimension_scores']
    
    # Get screenshots from visual scorer details
    visual_details = dimension_scores['Visual']['details']
    
    # Load run.json to get screenshot list
    import json
    run_json_path = os.path.join(run_dir, 'run.json')
    if os.path.exists(run_json_path):
        with open(run_json_path, 'r') as f:
            run_data = json.load(f)
        
        screenshots = run_data.get('screenshots', [])
        display_screenshot_gallery(run_dir, screenshots)
        
        # Display comparison if expected screenshot exists
        if 'expected_screenshot' in visual_details and 'actual_screenshot' in visual_details:
            st.markdown("---")
            similarity = visual_details.get('similarity', 0.0)
            display_screenshot_comparison(
                run_dir,
                visual_details['expected_screenshot'],
                visual_details['actual_screenshot'],
                similarity
            )
    
    st.markdown("---")
    
    # Display explanation
    if 'explanation' in result and result['explanation']:
        with st.expander("📝 Nova Explanation", expanded=True):
            st.markdown(result['explanation'])
    
    # Display recommendations
    if 'recommendations' in result and result['recommendations']:
        with st.expander("💡 Recommendations", expanded=True):
            st.markdown(result['recommendations'])
    
    st.markdown("---")
    
    # Display detailed dimension information
    with st.expander("🔍 Detailed Dimension Information"):
        for dimension_name, dimension_data in dimension_scores.items():
            st.subheader(dimension_name)
            st.write(f"**Score:** {dimension_data['score']:.2f}")
            st.write("**Details:**")
            st.json(dimension_data['details'])


if __name__ == "__main__":
    main()
