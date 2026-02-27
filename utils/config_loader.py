"""Configuration loader for 3D STEP Model Analysis System.

This module provides utilities for loading and validating YAML configuration files.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


class ConfigurationError(Exception):
    """Raised when configuration is invalid or missing."""
    pass


class ConfigLoader:
    """Loads and validates YAML configuration files.
    
    Attributes:
        config_path: Path to the configuration file
        config: Loaded configuration dictionary
    """
    
    def __init__(self, config_path: str = "config/default_config.yaml"):
        """Initialize the configuration loader.
        
        Args:
            config_path: Path to the YAML configuration file
            
        Raises:
            ConfigurationError: If config file doesn't exist or is invalid
        """
        self.config_path = Path(config_path).resolve()
        self.base_dir = self.config_path.parent.parent  # Assumes config is in project_root/config/
        self.config: Dict[str, Any] = {}
        self._load_config()
        self._validate_config()
    
    def _load_config(self) -> None:
        """Load configuration from YAML file.
        
        Raises:
            ConfigurationError: If file doesn't exist or YAML is invalid
        """
        if not self.config_path.exists():
            raise ConfigurationError(
                f"Configuration file not found: {self.config_path}\n"
                f"Please create a config file at {self.config_path.absolute()}"
            )
        
        try:
            with open(self.config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ConfigurationError(
                f"Invalid YAML in configuration file: {e}"
            )
        
        if self.config is None:
            self.config = {}
    
    def _validate_config(self) -> None:
        """Validate required configuration fields.
        
        Raises:
            ConfigurationError: If required fields are missing
        """
        # Check for required top-level sections
        required_sections = ['step_file', 'output', 'logging']
        for section in required_sections:
            if section not in self.config:
                raise ConfigurationError(
                    f"Missing required configuration section: '{section}'"
                )
        
        # Validate step_file section
        if 'path' not in self.config['step_file']:
            raise ConfigurationError(
                "Missing required field: 'step_file.path'"
            )
        
        # Validate output section
        if 'directory' not in self.config['output']:
            raise ConfigurationError(
                "Missing required field: 'output.directory'"
            )
        if 'filename' not in self.config['output']:
            raise ConfigurationError(
                "Missing required field: 'output.filename'"
            )
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a configuration value using dot notation.
        
        Args:
            key: Configuration key in dot notation (e.g., 'step_file.path')
            default: Default value if key doesn't exist
            
        Returns:
            Configuration value or default
            
        Examples:
            >>> config = ConfigLoader()
            >>> config.get('step_file.path')
            'data/sample_models/sample_part.stp'
            >>> config.get('output.pretty_print', True)
            True
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def get_step_file_path(self) -> Path:
        """Get the STEP file path from configuration.
        
        Returns:
            Path object for the STEP file
        """
        path_str = self.get('step_file.path')
        path = Path(path_str)
        if not path.is_absolute():
            return self.base_dir / path
        return path
    
    def get_output_path(self) -> Path:
        """Get the full output file path.
        
        Returns:
            Path object for the output JSON file
        """
        output_dir_str = self.get('output.directory', 'output')
        output_file = self.get('output.filename', 'topology_results.json')
        
        output_dir = Path(output_dir_str)
        if not output_dir.is_absolute():
            output_dir = self.base_dir / output_dir
            
        return output_dir / output_file
    
    def get_log_level(self) -> str:
        """Get the logging level from configuration.
        
        Returns:
            Log level string (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        """
        return self.get('logging.level', 'INFO').upper()
    
    def get_log_format(self) -> str:
        """Get the log format string from configuration.
        
        Returns:
            Log format string
        """
        return self.get(
            'logging.format',
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    def __repr__(self) -> str:
        """String representation of the configuration."""
        return f"ConfigLoader(config_path='{self.config_path}')"
