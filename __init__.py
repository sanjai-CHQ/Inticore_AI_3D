"""3D STEP Model Analysis System - Core package."""

__version__ = "1.0.0"
__author__ = "Inticore"
__description__ = "Deterministic CAD-based backend for extracting structured data from STEP files"

from .step_parser import StepFileParser, StepParsingError
from .topology_extractor import TopologyExtractor

__all__ = [
    'StepFileParser',
    'StepParsingError',
    'TopologyExtractor',
]
