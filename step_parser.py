"""STEP file parser using OpenCascade (OCP).

This module provides the StepFileParser class for parsing STEP/STP files
and extracting B-Rep geometry using OpenCascade Technology.
"""

from pathlib import Path
from typing import Optional

from OCP.STEPControl import STEPControl_Reader
from OCP.IFSelect import IFSelect_ReturnStatus, IFSelect_RetDone
from OCP.TopoDS import TopoDS_Shape
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer

from utils.logger import get_logger
from utils.validators import validate_step_file, detect_step_format


logger = get_logger(__name__)


class StepParsingError(Exception):
    """Raised when STEP file parsing fails."""
    pass


class StepFileParser:
    """Parser for STEP (ISO 10303) CAD files.
    
    This class uses OpenCascade Technology (OCP) to read and parse STEP files
    in AP203, AP214, and AP242 formats, extracting the B-Rep geometry representation.
    
    Attributes:
        file_path: Path to the STEP file
        shape: Parsed TopoDS_Shape object (None until parse() is called)
        step_format: Detected STEP format (e.g., 'AP203')
        step_format_description: Human-readable format description
    
    Examples:
        >>> parser = StepFileParser("data/sample_models/part.stp")
        >>> shape = parser.parse()
        >>> print(f"Parsed shape with {parser.step_format} format")
    """
    
    def __init__(self, file_path: str):
        """Initialize the STEP file parser.
        
        Args:
            file_path: Path to the STEP file (relative or absolute)
            
        Raises:
            ValidationError: If file doesn't exist or isn't a valid STEP file
        """
        self.file_path = Path(file_path)
        self.shape: Optional[TopoDS_Shape] = None
        self.step_format: str = "UNKNOWN"
        self.step_format_description: str = "Unknown format"
        
        # Validate file before attempting to parse
        logger.info(f"Initializing STEP parser for: {self.file_path}")
        validate_step_file(self.file_path)
        
        # Detect STEP format
        self.step_format, self.step_format_description = detect_step_format(self.file_path)
        logger.info(f"Detected STEP format: {self.step_format} ({self.step_format_description})")
    
    def parse(self) -> TopoDS_Shape:
        """Parse the STEP file and extract the B-Rep geometry.
        
        This method performs the following steps:
        1. Initialize OpenCascade STEP reader
        2. Read the STEP file
        3. Transfer root entities to shape
        4. Validate the resulting geometry
        
        Returns:
            TopoDS_Shape object representing the parsed geometry
            
        Raises:
            StepParsingError: If parsing fails at any stage
        """
        logger.info(f"Starting STEP file parsing: {self.file_path.name}")
        
        # Step 1: Initialize STEP reader
        reader = STEPControl_Reader()
        logger.debug("Initialized STEPControl_Reader")
        
        # Step 2: Read STEP file
        status = reader.ReadFile(str(self.file_path))
        
        if status != IFSelect_RetDone:
            error_msg = self._get_read_error_message(status)
            logger.error(f"Failed to read STEP file: {error_msg}")
            raise StepParsingError(
                f"Failed to read STEP file: {self.file_path}\n"
                f"Error: {error_msg}\n"
                f"Please verify the file is a valid STEP file and not corrupted."
            )
        
        logger.debug(f"Successfully read STEP file: {self.file_path.name}")
        
        # Step 3: Transfer root entities
        num_roots = reader.TransferRoots()
        logger.debug(f"Transferred {num_roots} root entities")
        
        if num_roots == 0:
            raise StepParsingError(
                f"No root entities found in STEP file: {self.file_path}\n"
                f"The file may be empty or contain no valid geometry."
            )
        
        # Step 4: Extract shape
        self.shape = reader.OneShape()
        
        if self.shape is None or self.shape.IsNull():
            raise StepParsingError(
                f"Failed to extract shape from STEP file: {self.file_path}\n"
                f"The file may contain invalid or unsupported geometry."
            )
        
        logger.info(f"Successfully extracted shape from STEP file")
        
        # Step 5: Validate shape
        if not self.validate_shape(self.shape):
            raise StepParsingError(
                f"Shape validation failed for: {self.file_path}\n"
                f"The geometry may be invalid or corrupted."
            )
        
        logger.info(f"Shape validation passed")
        
        return self.shape
    
    def validate_shape(self, shape: TopoDS_Shape) -> bool:
        """Validate the parsed shape for geometric integrity.
        
        This method performs the following checks:
        1. Shape is not null
        2. Shape contains at least one solid
        3. B-Rep geometry is valid (using BRepCheck_Analyzer)
        
        Args:
            shape: TopoDS_Shape to validate
            
        Returns:
            True if shape is valid, False otherwise
        """
        if shape is None or shape.IsNull():
            logger.warning("Shape is null")
            return False
        
        # Check for at least one solid
        explorer = TopExp_Explorer(shape, TopAbs_SOLID)
        if not explorer.More():
            logger.warning("Shape contains no solids")
            return False
        
        # Validate B-Rep geometry
        analyzer = BRepCheck_Analyzer(shape)
        is_valid = analyzer.IsValid()
        
        if not is_valid:
            logger.warning("B-Rep geometry validation failed")
        else:
            logger.debug("B-Rep geometry is valid")
        
        return is_valid
    
    def _get_read_error_message(self, status: IFSelect_ReturnStatus) -> str:
        """Get a human-readable error message for STEP read status.
        
        Args:
            status: IFSelect_ReturnStatus from ReadFile()
            
        Returns:
            Human-readable error message
        """
        # Map status codes to error messages
        error_messages = {
            0: "Operation completed successfully",  # IFSelect_RetDone
            1: "Warning: operation completed with warnings",  # IFSelect_RetWarn
            2: "Error: operation failed",  # IFSelect_RetError
            3: "Fatal error: operation failed critically",  # IFSelect_RetFail
            4: "Void: no operation performed",  # IFSelect_RetVoid
            5: "Stop: operation stopped by user",  # IFSelect_RetStop
        }
        
        status_code = int(status)
        return error_messages.get(status_code, f"Unknown error (status code: {status_code})")
    
    def get_file_info(self) -> dict:
        """Get information about the STEP file.
        
        Returns:
            Dictionary with file information
        """
        return {
            'file_name': self.file_path.name,
            'file_path': str(self.file_path.absolute()),
            'file_size_bytes': self.file_path.stat().st_size,
            'step_format': self.step_format,
            'step_format_description': self.step_format_description,
        }
    
    def __repr__(self) -> str:
        """String representation of the parser."""
        return f"StepFileParser(file_path='{self.file_path}')"
