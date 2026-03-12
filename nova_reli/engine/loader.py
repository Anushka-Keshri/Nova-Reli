"""
RunLoader module for loading and validating agent execution traces.

This module provides the RunLoader class which loads run.json files and
associated screenshot data from disk, validates the data structure, and
returns a structured dictionary for use by scorer components.
"""

import json
import os
from typing import Dict, Any


class RunLoader:
    """
    Loads agent execution traces from disk and validates data structure.
    
    The RunLoader is responsible for:
    - Loading run.json from a run directory
    - Validating required fields exist
    - Loading screenshot PNG files into memory
    - Returning structured run_data dictionary
    """
    
    def load(self, run_dir: str) -> Dict[str, Any]:
        """
        Load run data from directory.
        
        Args:
            run_dir: Path to the directory containing run.json and screenshots
        
        Returns:
            Dictionary containing:
                - task: str - Description of the agent's task
                - expected_steps: List[str] - Expected action sequence
                - actual_steps: List[str] - Actual actions taken
                - screenshots: List[str] - Screenshot filenames
                - final_state: Dict[str, Any] - Final state achieved
                - expected_final_state: Optional[Dict[str, Any]] - Expected final state
                - expected_final_screenshot: Optional[str] - Expected final screenshot filename
                - screenshot_data: Dict[str, bytes] - Loaded screenshot image data
        
        Raises:
            FileNotFoundError: If run.json or referenced screenshot files are missing
            ValueError: If run.json is malformed or missing required fields
        """
        run_json_path = os.path.join(run_dir, 'run.json')
        
        # Validate run.json exists
        if not os.path.exists(run_json_path):
            raise FileNotFoundError(f"run.json not found in {run_dir}")
        
        # Load and parse JSON
        try:
            with open(run_json_path, 'r') as f:
                run_data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Malformed JSON in {run_json_path}: {str(e)}")
        
        # Validate required fields
        required_fields = ['task', 'expected_steps', 'actual_steps', 'screenshots', 'final_state']
        missing_fields = [field for field in required_fields if field not in run_data]
        
        if missing_fields:
            raise ValueError(f"Missing required fields in run.json: {', '.join(missing_fields)}")
        
        # Load screenshot data
        screenshot_data = {}
        screenshots_to_load = run_data['screenshots'].copy()
        
        # Add expected_final_screenshot if present
        if 'expected_final_screenshot' in run_data:
            screenshots_to_load.append(run_data['expected_final_screenshot'])
        
        # Load each screenshot file
        for screenshot in screenshots_to_load:
            screenshot_path = os.path.join(run_dir, screenshot)
            
            if not os.path.exists(screenshot_path):
                raise FileNotFoundError(f"Screenshot file not found: {screenshot_path}")
            
            with open(screenshot_path, 'rb') as f:
                screenshot_data[screenshot] = f.read()
        
        # Add screenshot data to run_data
        run_data['screenshot_data'] = screenshot_data
        
        return run_data
