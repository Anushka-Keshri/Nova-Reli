"""
Unit tests for the NovaReli CLI (main.py).

These tests verify that the CLI correctly handles command-line arguments,
validates run directories, executes evaluations, and formats output.
"""

import sys
import os
import subprocess
from unittest.mock import patch, MagicMock, call
import pytest


class TestCLI:
    """Test suite for the NovaReli CLI."""
    
    def test_cli_with_no_arguments(self, capsys):
        """Test CLI exits with error when no arguments provided."""
        with patch.object(sys, 'argv', ['main.py']):
            with pytest.raises(SystemExit) as exc_info:
                # Import and run main
                from main import main
                main()
            
            assert exc_info.value.code == 1
            captured = capsys.readouterr()
            assert "Usage: python main.py <run_directory>" in captured.err
    
    def test_cli_with_nonexistent_directory(self, capsys):
        """Test CLI exits with error when run directory doesn't exist."""
        with patch.object(sys, 'argv', ['main.py', 'nonexistent_dir']):
            with pytest.raises(SystemExit) as exc_info:
                from main import main
                main()
            
            assert exc_info.value.code == 1
            captured = capsys.readouterr()
            assert "Run directory does not exist" in captured.err
    
    def test_cli_with_file_instead_of_directory(self, tmp_path, capsys):
        """Test CLI exits with error when path is a file, not a directory."""
        # Create a file instead of a directory
        test_file = tmp_path / "test_file.txt"
        test_file.write_text("test")
        
        with patch.object(sys, 'argv', ['main.py', str(test_file)]):
            with pytest.raises(SystemExit) as exc_info:
                from main import main
                main()
            
            assert exc_info.value.code == 1
            captured = capsys.readouterr()
            assert "Path is not a directory" in captured.err
    
    @patch('main.NovaReliEngine')
    @patch('subprocess.run')
    def test_cli_with_valid_run_directory(self, mock_subprocess, mock_engine_class, tmp_path, capsys):
        """Test CLI successfully evaluates a valid run directory."""
        # Create a temporary run directory
        run_dir = tmp_path / "test_run"
        run_dir.mkdir()
        
        # Mock the engine
        mock_engine = MagicMock()
        mock_engine_class.return_value = mock_engine
        
        # Mock evaluation result
        mock_result = {
            'task': 'Test task',
            'nova_reli_score': 85.5,
            'dimension_scores': {
                'Outcome': {'score': 90.0, 'details': {}},
                'Behavioral': {'score': 85.0, 'details': {}},
                'Visual': {'score': 80.0, 'details': {}}
            },
            'explanation': 'Test explanation',
            'recommendations': 'Test recommendations'
        }
        mock_engine.evaluate.return_value = mock_result
        
        # Run CLI
        with patch.object(sys, 'argv', ['main.py', str(run_dir)]):
            from main import main
            main()
        
        # Verify engine was initialized and evaluate was called
        mock_engine_class.assert_called_once()
        mock_engine.evaluate.assert_called_once_with(str(run_dir))
        
        # Verify output contains scores
        captured = capsys.readouterr()
        assert "Outcome Score:" in captured.out
        assert "Behavioral Score:" in captured.out
        assert "Visual Score:" in captured.out
        assert "NovaReli Score:" in captured.out
        assert "85.5" in captured.out
        assert "Test explanation" in captured.out
        assert "Test recommendations" in captured.out
        
        # Verify Streamlit was launched
        mock_subprocess.assert_called_once()
        call_args = mock_subprocess.call_args
        assert 'streamlit' in call_args[0][0]
        assert 'dashboard.py' in call_args[0][0]
    
    @patch('main.NovaReliEngine')
    def test_cli_with_evaluation_error(self, mock_engine_class, tmp_path, capsys):
        """Test CLI handles evaluation errors gracefully."""
        # Create a temporary run directory
        run_dir = tmp_path / "test_run"
        run_dir.mkdir()
        
        # Mock the engine to return an error
        mock_engine = MagicMock()
        mock_engine_class.return_value = mock_engine
        mock_engine.evaluate.return_value = {'error': 'Test error message'}
        
        # Run CLI
        with patch.object(sys, 'argv', ['main.py', str(run_dir)]):
            with pytest.raises(SystemExit) as exc_info:
                from main import main
                main()
            
            assert exc_info.value.code == 1
            captured = capsys.readouterr()
            assert "Test error message" in captured.err
    
    @patch('main.NovaReliEngine')
    def test_cli_with_engine_initialization_error(self, mock_engine_class, tmp_path, capsys):
        """Test CLI handles engine initialization errors."""
        # Create a temporary run directory
        run_dir = tmp_path / "test_run"
        run_dir.mkdir()
        
        # Mock the engine to raise an exception during initialization
        mock_engine_class.side_effect = Exception("AWS credentials not found")
        
        # Run CLI
        with patch.object(sys, 'argv', ['main.py', str(run_dir)]):
            with pytest.raises(SystemExit) as exc_info:
                from main import main
                main()
            
            assert exc_info.value.code == 1
            captured = capsys.readouterr()
            assert "Failed to initialize NovaReli Engine" in captured.err
            assert "AWS credentials not found" in captured.err
    
    @patch('main.NovaReliEngine')
    @patch('subprocess.run')
    def test_cli_output_format(self, mock_subprocess, mock_engine_class, tmp_path, capsys):
        """Test CLI output format includes all required scores."""
        # Create a temporary run directory
        run_dir = tmp_path / "test_run"
        run_dir.mkdir()
        
        # Mock the engine
        mock_engine = MagicMock()
        mock_engine_class.return_value = mock_engine
        
        # Mock evaluation result with specific scores
        mock_result = {
            'task': 'Navigate to homepage',
            'nova_reli_score': 92.5,
            'dimension_scores': {
                'Outcome': {'score': 95.0, 'details': {}},
                'Behavioral': {'score': 90.0, 'details': {}},
                'Visual': {'score': 92.0, 'details': {}}
            },
            'explanation': 'Excellent performance',
            'recommendations': 'Keep up the good work'
        }
        mock_engine.evaluate.return_value = mock_result
        
        # Run CLI
        with patch.object(sys, 'argv', ['main.py', str(run_dir)]):
            from main import main
            main()
        
        # Verify output format
        captured = capsys.readouterr()
        
        # Check task is displayed
        assert "Navigate to homepage" in captured.out
        
        # Check all scores are displayed with correct format
        assert "Outcome Score:" in captured.out
        assert "95.00" in captured.out
        assert "Weight: 40%" in captured.out
        
        assert "Behavioral Score:" in captured.out
        assert "90.00" in captured.out
        assert "Weight: 30%" in captured.out
        
        assert "Visual Score:" in captured.out
        assert "92.00" in captured.out
        assert "Weight: 30%" in captured.out
        
        assert "NovaReli Score:" in captured.out
        assert "92.5" in captured.out
        
        # Check explanation and recommendations are displayed
        assert "EXPLANATION:" in captured.out
        assert "Excellent performance" in captured.out
        assert "RECOMMENDATIONS:" in captured.out
        assert "Keep up the good work" in captured.out
    
    @patch('main.NovaReliEngine')
    @patch('subprocess.run', side_effect=FileNotFoundError())
    def test_cli_handles_missing_streamlit(self, mock_subprocess, mock_engine_class, tmp_path, capsys):
        """Test CLI handles missing Streamlit gracefully."""
        # Create a temporary run directory
        run_dir = tmp_path / "test_run"
        run_dir.mkdir()
        
        # Mock the engine
        mock_engine = MagicMock()
        mock_engine_class.return_value = mock_engine
        mock_engine.evaluate.return_value = {
            'task': 'Test',
            'nova_reli_score': 85.0,
            'dimension_scores': {
                'Outcome': {'score': 85.0, 'details': {}},
                'Behavioral': {'score': 85.0, 'details': {}},
                'Visual': {'score': 85.0, 'details': {}}
            },
            'explanation': 'Test',
            'recommendations': 'Test'
        }
        
        # Run CLI - should not crash even if Streamlit is missing
        with patch.object(sys, 'argv', ['main.py', str(run_dir)]):
            from main import main
            main()  # Should complete without raising exception
        
        # Verify warning message is displayed
        captured = capsys.readouterr()
        assert "Streamlit not found" in captured.err or "Dashboard launch skipped" in captured.err
