"""
Unit tests for RunLoader.

These tests verify specific examples and edge cases for the RunLoader class,
focusing on loading valid run data and handling various error conditions.
"""

import json
import os
import tempfile
import pytest
from nova_reli.engine.loader import RunLoader


class TestRunLoader:
    """Unit tests for the RunLoader class."""
    
    def test_load_valid_run_with_all_required_fields(self):
        """
        Test loading valid run.json with all required fields.
        
        Validates: Requirements 7.1, 7.2
        """
        loader = RunLoader()
        
        # Create temporary directory with valid run.json
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create run data with all required fields
            run_data = {
                "task": "Complete a web form",
                "expected_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "actual_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "screenshots": ["step1.png", "step2.png"],
                "final_state": {"form_submitted": True, "status": "success"}
            }
            
            # Write run.json
            run_json_path = os.path.join(temp_dir, 'run.json')
            with open(run_json_path, 'w') as f:
                json.dump(run_data, f)
            
            # Create screenshot files
            for screenshot in run_data['screenshots']:
                screenshot_path = os.path.join(temp_dir, screenshot)
                with open(screenshot_path, 'wb') as f:
                    f.write(b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR')  # PNG header
            
            # Load the run
            loaded_data = loader.load(temp_dir)
            
            # Verify all required fields are present
            assert loaded_data['task'] == "Complete a web form"
            assert loaded_data['expected_steps'] == ["Navigate to form", "Fill field 1", "Submit"]
            assert loaded_data['actual_steps'] == ["Navigate to form", "Fill field 1", "Submit"]
            assert loaded_data['screenshots'] == ["step1.png", "step2.png"]
            assert loaded_data['final_state'] == {"form_submitted": True, "status": "success"}
            
            # Verify screenshot data was loaded
            assert 'screenshot_data' in loaded_data
            assert 'step1.png' in loaded_data['screenshot_data']
            assert 'step2.png' in loaded_data['screenshot_data']
            assert len(loaded_data['screenshot_data']['step1.png']) > 0
            assert len(loaded_data['screenshot_data']['step2.png']) > 0
    
    def test_load_run_with_optional_fields(self):
        """
        Test loading run.json with optional fields present.
        
        Validates: Requirements 7.3
        """
        loader = RunLoader()
        
        # Create temporary directory with run.json including optional fields
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create run data with required and optional fields
            run_data = {
                "task": "Complete a web form",
                "expected_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "actual_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "screenshots": ["step1.png", "step2.png"],
                "final_state": {"form_submitted": True, "status": "success"},
                "expected_final_state": {"form_submitted": True, "status": "success"},
                "expected_final_screenshot": "expected_final.png"
            }
            
            # Write run.json
            run_json_path = os.path.join(temp_dir, 'run.json')
            with open(run_json_path, 'w') as f:
                json.dump(run_data, f)
            
            # Create all screenshot files (including expected_final_screenshot)
            all_screenshots = run_data['screenshots'] + [run_data['expected_final_screenshot']]
            for screenshot in all_screenshots:
                screenshot_path = os.path.join(temp_dir, screenshot)
                with open(screenshot_path, 'wb') as f:
                    f.write(b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR')  # PNG header
            
            # Load the run
            loaded_data = loader.load(temp_dir)
            
            # Verify required fields
            assert loaded_data['task'] == "Complete a web form"
            assert loaded_data['expected_steps'] == ["Navigate to form", "Fill field 1", "Submit"]
            assert loaded_data['actual_steps'] == ["Navigate to form", "Fill field 1", "Submit"]
            assert loaded_data['screenshots'] == ["step1.png", "step2.png"]
            assert loaded_data['final_state'] == {"form_submitted": True, "status": "success"}
            
            # Verify optional fields are present
            assert loaded_data['expected_final_state'] == {"form_submitted": True, "status": "success"}
            assert loaded_data['expected_final_screenshot'] == "expected_final.png"
            
            # Verify screenshot data includes expected_final_screenshot
            assert 'screenshot_data' in loaded_data
            assert 'step1.png' in loaded_data['screenshot_data']
            assert 'step2.png' in loaded_data['screenshot_data']
            assert 'expected_final.png' in loaded_data['screenshot_data']
            assert len(loaded_data['screenshot_data']['expected_final.png']) > 0
    
    def test_error_when_run_json_missing(self):
        """
        Test error when run.json is missing.
        
        Validates: Requirements 7.5
        """
        loader = RunLoader()
        
        # Create temporary directory without run.json
        with tempfile.TemporaryDirectory() as temp_dir:
            # Attempt to load from directory without run.json
            with pytest.raises(FileNotFoundError) as exc_info:
                loader.load(temp_dir)
            
            # Verify error message is descriptive
            error_msg = str(exc_info.value)
            assert "run.json" in error_msg
            assert "not found" in error_msg
            assert temp_dir in error_msg
    
    def test_error_when_required_field_task_missing(self):
        """
        Test error when required field 'task' is missing.
        
        Validates: Requirements 7.2, 7.6
        """
        loader = RunLoader()
        
        # Create temporary directory with incomplete run.json
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create run data missing 'task' field
            run_data = {
                "expected_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "actual_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "screenshots": ["step1.png"],
                "final_state": {"form_submitted": True}
            }
            
            # Write incomplete run.json
            run_json_path = os.path.join(temp_dir, 'run.json')
            with open(run_json_path, 'w') as f:
                json.dump(run_data, f)
            
            # Create screenshot file
            screenshot_path = os.path.join(temp_dir, 'step1.png')
            with open(screenshot_path, 'wb') as f:
                f.write(b'\x89PNG\r\n\x1a\n')
            
            # Attempt to load
            with pytest.raises(ValueError) as exc_info:
                loader.load(temp_dir)
            
            # Verify error message mentions missing field
            error_msg = str(exc_info.value)
            assert "task" in error_msg or "Missing required field" in error_msg
    
    def test_error_when_required_field_expected_steps_missing(self):
        """
        Test error when required field 'expected_steps' is missing.
        
        Validates: Requirements 7.2, 7.6
        """
        loader = RunLoader()
        
        # Create temporary directory with incomplete run.json
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create run data missing 'expected_steps' field
            run_data = {
                "task": "Complete a web form",
                "actual_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "screenshots": ["step1.png"],
                "final_state": {"form_submitted": True}
            }
            
            # Write incomplete run.json
            run_json_path = os.path.join(temp_dir, 'run.json')
            with open(run_json_path, 'w') as f:
                json.dump(run_data, f)
            
            # Create screenshot file
            screenshot_path = os.path.join(temp_dir, 'step1.png')
            with open(screenshot_path, 'wb') as f:
                f.write(b'\x89PNG\r\n\x1a\n')
            
            # Attempt to load
            with pytest.raises(ValueError) as exc_info:
                loader.load(temp_dir)
            
            # Verify error message mentions missing field
            error_msg = str(exc_info.value)
            assert "expected_steps" in error_msg or "Missing required field" in error_msg
    
    def test_error_when_required_field_actual_steps_missing(self):
        """
        Test error when required field 'actual_steps' is missing.
        
        Validates: Requirements 7.2, 7.6
        """
        loader = RunLoader()
        
        # Create temporary directory with incomplete run.json
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create run data missing 'actual_steps' field
            run_data = {
                "task": "Complete a web form",
                "expected_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "screenshots": ["step1.png"],
                "final_state": {"form_submitted": True}
            }
            
            # Write incomplete run.json
            run_json_path = os.path.join(temp_dir, 'run.json')
            with open(run_json_path, 'w') as f:
                json.dump(run_data, f)
            
            # Create screenshot file
            screenshot_path = os.path.join(temp_dir, 'step1.png')
            with open(screenshot_path, 'wb') as f:
                f.write(b'\x89PNG\r\n\x1a\n')
            
            # Attempt to load
            with pytest.raises(ValueError) as exc_info:
                loader.load(temp_dir)
            
            # Verify error message mentions missing field
            error_msg = str(exc_info.value)
            assert "actual_steps" in error_msg or "Missing required field" in error_msg
    
    def test_error_when_required_field_screenshots_missing(self):
        """
        Test error when required field 'screenshots' is missing.
        
        Validates: Requirements 7.2, 7.6
        """
        loader = RunLoader()
        
        # Create temporary directory with incomplete run.json
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create run data missing 'screenshots' field
            run_data = {
                "task": "Complete a web form",
                "expected_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "actual_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "final_state": {"form_submitted": True}
            }
            
            # Write incomplete run.json
            run_json_path = os.path.join(temp_dir, 'run.json')
            with open(run_json_path, 'w') as f:
                json.dump(run_data, f)
            
            # Attempt to load
            with pytest.raises(ValueError) as exc_info:
                loader.load(temp_dir)
            
            # Verify error message mentions missing field
            error_msg = str(exc_info.value)
            assert "screenshots" in error_msg or "Missing required field" in error_msg
    
    def test_error_when_required_field_final_state_missing(self):
        """
        Test error when required field 'final_state' is missing.
        
        Validates: Requirements 7.2, 7.6
        """
        loader = RunLoader()
        
        # Create temporary directory with incomplete run.json
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create run data missing 'final_state' field
            run_data = {
                "task": "Complete a web form",
                "expected_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "actual_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "screenshots": ["step1.png"]
            }
            
            # Write incomplete run.json
            run_json_path = os.path.join(temp_dir, 'run.json')
            with open(run_json_path, 'w') as f:
                json.dump(run_data, f)
            
            # Create screenshot file
            screenshot_path = os.path.join(temp_dir, 'step1.png')
            with open(screenshot_path, 'wb') as f:
                f.write(b'\x89PNG\r\n\x1a\n')
            
            # Attempt to load
            with pytest.raises(ValueError) as exc_info:
                loader.load(temp_dir)
            
            # Verify error message mentions missing field
            error_msg = str(exc_info.value)
            assert "final_state" in error_msg or "Missing required field" in error_msg
    
    def test_error_when_screenshot_file_missing(self):
        """
        Test error when screenshot files are missing.
        
        Validates: Requirements 7.7
        """
        loader = RunLoader()
        
        # Create temporary directory with run.json but missing screenshot
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create run data referencing screenshots
            run_data = {
                "task": "Complete a web form",
                "expected_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "actual_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "screenshots": ["step1.png", "step2.png"],
                "final_state": {"form_submitted": True}
            }
            
            # Write run.json
            run_json_path = os.path.join(temp_dir, 'run.json')
            with open(run_json_path, 'w') as f:
                json.dump(run_data, f)
            
            # Create only step1.png, leave step2.png missing
            screenshot_path = os.path.join(temp_dir, 'step1.png')
            with open(screenshot_path, 'wb') as f:
                f.write(b'\x89PNG\r\n\x1a\n')
            
            # Attempt to load
            with pytest.raises(FileNotFoundError) as exc_info:
                loader.load(temp_dir)
            
            # Verify error message mentions the missing screenshot
            error_msg = str(exc_info.value)
            assert "step2.png" in error_msg or "Screenshot" in error_msg
    
    def test_error_when_expected_final_screenshot_missing(self):
        """
        Test error when expected_final_screenshot file is missing.
        
        Validates: Requirements 7.7
        """
        loader = RunLoader()
        
        # Create temporary directory with run.json but missing expected_final_screenshot
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create run data with expected_final_screenshot
            run_data = {
                "task": "Complete a web form",
                "expected_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "actual_steps": ["Navigate to form", "Fill field 1", "Submit"],
                "screenshots": ["step1.png"],
                "final_state": {"form_submitted": True},
                "expected_final_screenshot": "expected_final.png"
            }
            
            # Write run.json
            run_json_path = os.path.join(temp_dir, 'run.json')
            with open(run_json_path, 'w') as f:
                json.dump(run_data, f)
            
            # Create only step1.png, leave expected_final.png missing
            screenshot_path = os.path.join(temp_dir, 'step1.png')
            with open(screenshot_path, 'wb') as f:
                f.write(b'\x89PNG\r\n\x1a\n')
            
            # Attempt to load
            with pytest.raises(FileNotFoundError) as exc_info:
                loader.load(temp_dir)
            
            # Verify error message mentions the missing screenshot
            error_msg = str(exc_info.value)
            assert "expected_final.png" in error_msg or "Screenshot" in error_msg
