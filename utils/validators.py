"""Input validation utilities for 3D STEP Model Analysis System.

This module provides validation functions for file paths and STEP file formats.
"""

import os
from pathlib import Path
from typing import Tuple


class ValidationError(Exception):
    """Raised when validation fails."""
    pass


def validate_file_path(file_path: Path) -> None:
    """Validate that a file path exists and is readable.
    
    Args:
        file_path: Path to validate
        
    Raises:
        ValidationError: If file doesn't exist or isn't readable
    """
    if not file_path.exists():
        raise ValidationError(
            f"File not found: {file_path}\n"
            f"Please check the path in your configuration file."
        )
    
    if not file_path.is_file():
        raise ValidationError(
            f"Path is not a file: {file_path}\n"
            f"Please provide a path to a STEP file (.stp or .step)."
        )
    
    if not os.access(file_path, os.R_OK):
        raise ValidationError(
            f"File is not readable: {file_path}\n"
            f"Please check file permissions."
        )


def validate_step_file_extension(file_path: Path) -> None:
    """Validate that a file has a STEP file extension.
    
    Args:
        file_path: Path to validate
        
    Raises:
        ValidationError: If file doesn't have .stp or .step extension
    """
    valid_extensions = {'.stp', '.step'}
    extension = file_path.suffix.lower()
    
    if extension not in valid_extensions:
        raise ValidationError(
            f"Invalid file extension: {extension}\n"
            f"Expected STEP file with extension: {', '.join(valid_extensions)}\n"
            f"File: {file_path}"
        )


def validate_step_file(file_path: Path) -> None:
    """Validate a STEP file path (existence, readability, and extension).
    
    Args:
        file_path: Path to STEP file
        
    Raises:
        ValidationError: If validation fails
    """
    validate_file_path(file_path)
    validate_step_file_extension(file_path)


def detect_step_format(file_path: Path) -> Tuple[str, str]:
    """Detect STEP file format by reading the header.
    
    Args:
        file_path: Path to STEP file
        
    Returns:
        Tuple of (format, description) e.g., ('AP203', 'Configuration controlled 3D design')
        
    Note:
        This is a best-effort detection. Returns ('UNKNOWN', 'Unknown format') if detection fails.
    """
    format_map = {
        'AP203': 'Configuration controlled 3D design',
        'AP214': 'Automotive design',
        'AP242': 'Managed model-based 3D engineering'
    }
    
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            # Read first 50 lines (header is typically in first few lines)
            for i, line in enumerate(f):
                if i > 50:
                    break
                
                line_upper = line.upper()
                
                # Check for AP format identifiers
                for ap_format in format_map.keys():
                    if ap_format in line_upper:
                        return (ap_format, format_map[ap_format])
        
        return ('UNKNOWN', 'Unknown format')
    
    except Exception:
        return ('UNKNOWN', 'Unknown format')


def ensure_output_directory(output_path: Path) -> None:
    """Ensure output directory exists, create if necessary.
    
    Args:
        output_path: Path to output file
    """
    output_dir = output_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
