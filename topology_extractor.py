"""Topology extractor for B-Rep models.

This module provides the TopologyExtractor class for extracting topological
information (solids, shells, faces, edges, vertices) from TopoDS_Shape objects.
"""

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional

from OCP.TopoDS import TopoDS_Shape
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_SOLID, TopAbs_SHELL, TopAbs_FACE, TopAbs_EDGE, TopAbs_VERTEX

from utils.logger import get_logger


logger = get_logger(__name__)


class TopologyExtractor:
    """Extracts topological information from B-Rep models.
    
    This class traverses the B-Rep hierarchy of a TopoDS_Shape and counts
    the number of topological entities at each level:
    - Solids: 3D volumes
    - Shells: Closed surfaces bounding solids
    - Faces: 2D surfaces
    - Edges: 1D curves
    - Vertices: 0D points
    
    Attributes:
        shape: TopoDS_Shape to analyze
        file_info: Optional metadata about the source file
    
    Examples:
        >>> extractor = TopologyExtractor(shape, file_info={'file_name': 'part.stp'})
        >>> topology_data = extractor.extract_topology()
        >>> print(f"Faces: {topology_data['topology']['faces']}")
    """
    
    def __init__(self, shape: TopoDS_Shape, file_info: Optional[Dict[str, Any]] = None):
        """Initialize the topology extractor.
        
        Args:
            shape: TopoDS_Shape object to analyze
            file_info: Optional dictionary with file metadata
        """
        self.shape = shape
        self.file_info = file_info or {}
        
        logger.info("Initialized TopologyExtractor")
    
    def extract_topology(self) -> Dict[str, Any]:
        """Extract complete topological information from the shape.
        
        This method counts all topological entities and returns a structured
        dictionary with metadata and topology counts.
        
        Returns:
            Dictionary with the following structure:
            {
                'metadata': {...},
                'topology': {
                    'solids': int,
                    'shells': int,
                    'faces': int,
                    'edges': int,
                    'vertices': int
                },
                'status': 'success',
                'processing_time_ms': int
            }
        """
        logger.info("Starting topology extraction")
        start_time = time.time()
        
        # Count topological entities
        topology_counts = {
            'solids': self._count_shapes(TopAbs_SOLID),
            'shells': self._count_shapes(TopAbs_SHELL),
            'faces': self._count_shapes(TopAbs_FACE),
            'edges': self._count_shapes(TopAbs_EDGE),
            'vertices': self._count_shapes(TopAbs_VERTEX),
        }
        
        logger.info(f"Topology counts: {topology_counts}")
        
        # Calculate processing time
        end_time = time.time()
        processing_time_ms = int((end_time - start_time) * 1000)
        
        # Build result dictionary
        result = {
            'metadata': self._get_metadata(),
            'topology': topology_counts,
            'status': 'success',
            'processing_time_ms': processing_time_ms,
        }
        
        logger.info(f"Topology extraction completed in {processing_time_ms}ms")
        
        return result
    
    def _count_shapes(self, shape_type) -> int:
        """Count the number of shapes of a specific type.
        
        This method uses TopExp_Explorer to traverse the B-Rep hierarchy
        and count entities of the specified type.
        
        Args:
            shape_type: TopAbs_ShapeEnum type to count (e.g., TopAbs_FACE)
            
        Returns:
            Number of shapes of the specified type
        """
        explorer = TopExp_Explorer(self.shape, shape_type)
        count = 0
        
        while explorer.More():
            count += 1
            explorer.Next()
        
        logger.debug(f"Counted {count} shapes of type {self._get_shape_type_name(shape_type)}")
        
        return count
    
    def _get_shape_type_name(self, shape_type) -> str:
        """Get human-readable name for a shape type.
        
        Args:
            shape_type: TopAbs_ShapeEnum type
            
        Returns:
            Human-readable name (e.g., 'SOLID', 'FACE')
        """
        type_map = {
            TopAbs_SOLID: 'SOLID',
            TopAbs_SHELL: 'SHELL',
            TopAbs_FACE: 'FACE',
            TopAbs_EDGE: 'EDGE',
            TopAbs_VERTEX: 'VERTEX',
        }
        return type_map.get(shape_type, 'UNKNOWN')
    
    def _get_metadata(self) -> Dict[str, Any]:
        """Generate metadata for the extraction result.
        
        Returns:
            Dictionary with metadata including file info, timestamp, and versions
        """
        import sys
        import cadquery
        
        metadata = {
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'python_version': f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            'opencascade_library': 'cadquery-ocp',
        }
        
        # Add CadQuery version
        try:
            metadata['opencascade_version'] = cadquery.__version__
        except AttributeError:
            metadata['opencascade_version'] = 'unknown'
        
        # Add file info if available
        if self.file_info:
            metadata.update({
                'file_name': self.file_info.get('file_name', 'unknown'),
                'file_path': self.file_info.get('file_path', 'unknown'),
                'step_format': self.file_info.get('step_format', 'UNKNOWN'),
            })
        
        return metadata
    
    def get_complexity_metrics(self) -> Dict[str, Any]:
        """Calculate complexity metrics based on topology.
        
        These metrics can be used for manufacturing cost estimation
        and complexity analysis in future phases.
        
        Returns:
            Dictionary with complexity metrics
        """
        topology = {
            'faces': self._count_shapes(TopAbs_FACE),
            'edges': self._count_shapes(TopAbs_EDGE),
        }
        
        # Simple complexity score (can be refined in future phases)
        # Higher face and edge counts indicate more complex geometry
        complexity_score = (topology['faces'] * 1.0) + (topology['edges'] * 0.5)
        
        return {
            'face_count': topology['faces'],
            'edge_count': topology['edges'],
            'complexity_score': complexity_score,
            'complexity_level': self._classify_complexity(complexity_score),
        }
    
    def _classify_complexity(self, score: float) -> str:
        """Classify complexity level based on score.
        
        Args:
            score: Complexity score
            
        Returns:
            Complexity level: 'simple', 'moderate', 'complex', 'very_complex'
        """
        if score < 50:
            return 'simple'
        elif score < 150:
            return 'moderate'
        elif score < 300:
            return 'complex'
        else:
            return 'very_complex'
    
    def __repr__(self) -> str:
        """String representation of the extractor."""
        file_name = self.file_info.get('file_name', 'unknown')
        return f"TopologyExtractor(file='{file_name}')"
