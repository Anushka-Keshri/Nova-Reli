#!/usr/bin/env python3
"""
NovaReli CLI Entry Point

This script provides a command-line interface for evaluating AI agent runs
using the NovaReli evaluation engine. It processes execution traces and
produces reliability scores across three dimensions: Outcome, Behavioral, and Visual.

Usage:
    python main.py <run_directory>

Example:
    python main.py runs/run_1
"""

import sys
import os
import subprocess
from nova_reli.engine.engine import NovaReliEngine


def main():
    """Main CLI entry point for NovaReli evaluation."""
    
    # Check command-line arguments
    if len(sys.argv) != 2:
        print("Usage: python main.py <run_directory>", file=sys.stderr)
        print("\nExample: python main.py runs/run_1", file=sys.stderr)
        sys.exit(1)
    
    run_dir = sys.argv[1]
    
    # Validate run directory exists
    if not os.path.exists(run_dir):
        print(f"Error: Run directory does not exist: {run_dir}", file=sys.stderr)
        sys.exit(1)
    
    if not os.path.isdir(run_dir):
        print(f"Error: Path is not a directory: {run_dir}", file=sys.stderr)
        sys.exit(1)
    
    print(f"Evaluating run: {run_dir}")
    print("=" * 60)
    
    # Initialize NovaReli Engine
    try:
        engine = NovaReliEngine()
    except Exception as e:
        print(f"Error: Failed to initialize NovaReli Engine: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Run evaluation
    try:
        result = engine.evaluate(run_dir)
    except Exception as e:
        print(f"Error: Evaluation failed: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Check for errors in result
    if "error" in result:
        print(f"Error: {result['error']}", file=sys.stderr)
        sys.exit(1)
    
    # Print results to stdout
    print(f"\nTask: {result['task']}")
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    
    # Extract dimension scores
    dimension_scores = result['dimension_scores']
    outcome_score = dimension_scores['Outcome']['score']
    behavioral_score = dimension_scores['Behavioral']['score']
    visual_score = dimension_scores['Visual']['score']
    nova_reli_score = result['nova_reli_score']
    
    # Print individual dimension scores
    print(f"\nOutcome Score:    {outcome_score:6.2f} / 100  (Weight: 40%)")
    print(f"Behavioral Score: {behavioral_score:6.2f} / 100  (Weight: 30%)")
    print(f"Visual Score:     {visual_score:6.2f} / 100  (Weight: 30%)")
    print("\n" + "-" * 60)
    print(f"NovaReli Score:   {nova_reli_score:6.2f} / 100")
    print("=" * 60)
    
    # Print explanation if available
    if 'explanation' in result and result['explanation']:
        print("\nEXPLANATION:")
        print("-" * 60)
        print(result['explanation'])
    
    # Print recommendations if available
    if 'recommendations' in result and result['recommendations']:
        print("\nRECOMMENDATIONS:")
        print("-" * 60)
        print(result['recommendations'])
    
    print("\n" + "=" * 60)
    print("Launching Streamlit Dashboard...")
    print("=" * 60)
    
    # Launch Streamlit dashboard
    try:
        # Pass run directory as environment variable
        env = os.environ.copy()
        env['NOVARELI_RUN_DIR'] = run_dir
        
        # Launch Streamlit in a subprocess
        subprocess.run(
            ['streamlit', 'run', 'dashboard.py'],
            env=env,
            check=False  # Don't raise exception if user closes dashboard
        )
    except FileNotFoundError:
        print("\nWarning: Streamlit not found. Install with: pip install streamlit", file=sys.stderr)
        print("Dashboard launch skipped.", file=sys.stderr)
    except Exception as e:
        print(f"\nWarning: Failed to launch dashboard: {e}", file=sys.stderr)
        print("Dashboard launch skipped.", file=sys.stderr)


if __name__ == "__main__":
    main()
