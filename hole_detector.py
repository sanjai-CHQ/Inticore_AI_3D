"""Hole detector for feature recognition.

This module provides the HoleDetector class for detecting and classifying hole
features from pre-classified cylinder face data. Holes are identified from
cylindrical faces and classified as through-holes, blind holes, or unknown.
"""

import math
from typing import Dict, Any, List, Optional

from utils.logger import get_logger


logger = get_logger(__name__)


class HoleDetector:
    """Detects and classifies hole features from pre-classified cylinder face data.
    
    Operates on the output of SurfaceClassifier, NOT directly on TopoDS_Shape.
    This ensures the pipeline is modular — surface classification runs once,
    feature detection runs on the structured data.
    
    Holes are identified from cylindrical faces and classified as:
    - through: cylinder penetrates the full part thickness
    - blind: cylinder terminates inside the solid
    - unknown: insufficient geometric data for classification
    
    Attributes:
        classified_faces: List of face dictionaries from SurfaceClassifier
        bounding_box: Bounding box dictionary from GeometryExtractor
        config: Configuration dictionary with thresholds
    
    Examples:
        >>> detector = HoleDetector(classified_faces, bounding_box)
        >>> result = detector.detect_holes()
        >>> print(f"Found {result['total_hole_count']} holes")
    """
    
    # Default thresholds (can be overridden from config)
    MIN_HOLE_DIAMETER: float = 0.5    # mm
    MAX_HOLE_DIAMETER: float = 500.0  # mm
    MIN_HOLE_DEPTH: float = 0.5       # mm
    AXIS_TOLERANCE: float = 0.01      # for parallel axis grouping
    THROUGH_HOLE_DEPTH_TOLERANCE: float = 0.20  # 20% tolerance
    
    # Standard metric drill sizes (mm)
    STANDARD_DRILL_SIZES = [
        1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5,
        7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 11.0, 12.0, 13.0, 14.0,
        15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 22.0, 24.0, 25.0
    ]
    
    def __init__(
        self,
        classified_faces: List[Dict[str, Any]],
        bounding_box: Dict[str, float],
        config: Optional[Dict[str, Any]] = None
    ):
        """Initialize the hole detector.
        
        Args:
            classified_faces: List of face dictionaries from SurfaceClassifier
            bounding_box: Bounding box dictionary with length, width, height
            config: Optional configuration dictionary with thresholds
        """
        self.classified_faces = classified_faces
        self.bounding_box = bounding_box
        self.config = config or {}
        self._apply_config_thresholds()
        logger.info("Initialized HoleDetector")
    
    def detect_holes(self) -> Dict[str, Any]:
        """Main entry point. Returns complete hole detection result.
        
        Returns:
            Dictionary with keys:
                total_hole_count: int
                holes: list[dict]
                hole_size_distribution: dict[str, int]
                most_common_diameter: float | None
        """
        logger.info("Starting hole detection...")
        
        # Step 1: Filter cylinder faces
        cylinder_faces = self._filter_cylinder_faces()
        logger.info(f"Cylinder faces available: {len(cylinder_faces)}")
        
        if len(cylinder_faces) == 0:
            logger.warning("No cylinder faces found — no holes to detect")
            return {
                'total_hole_count': 0,
                'holes': [],
                'hole_size_distribution': {},
                'most_common_diameter': None
            }
        
        # Step 2: Build hole records from cylinder faces
        # For Phase 3, treat each cylinder as a separate hole
        # (Grouping by axis for stepped holes is a future enhancement)
        holes = []
        hole_id = 1
        
        for face in cylinder_faces:
            hole_record = self._build_hole_record([face], hole_id)
            if hole_record:
                holes.append(hole_record)
                hole_id += 1
        
        # Step 3: Compute statistics
        total_count = len(holes)
        size_distribution = self._compute_size_distribution(holes)
        most_common_diameter = self._get_most_common_diameter(size_distribution)
        
        # Step 4: Count by type
        through_count = sum(1 for h in holes if h['type'] == 'through')
        blind_count = sum(1 for h in holes if h['type'] == 'blind')
        unknown_count = sum(1 for h in holes if h['type'] == 'unknown')
        
        # Log summary
        logger.info(f"Hole detection complete: {total_count} holes detected")
        logger.info(f"  Through holes: {through_count}")
        logger.info(f"  Blind holes: {blind_count}")
        logger.info(f"  Unknown type: {unknown_count}")
        if most_common_diameter:
            logger.info(f"  Most common diameter: {most_common_diameter}mm")
        
        result = {
            'total_hole_count': total_count,
            'holes': holes,
            'hole_size_distribution': size_distribution,
            'most_common_diameter': most_common_diameter
        }
        
        return result
    
    def _filter_cylinder_faces(self) -> List[Dict[str, Any]]:
        """Extracts cylinder faces within valid size thresholds.
        
        Returns:
            List of cylinder face dictionaries that pass size filters
        """
        cylinder_faces = []
        
        for face in self.classified_faces:
            if face['surface_type'] != 'cylinder':
                continue
            
            radius = face.get('radius')
            if radius is None:
                continue
            
            diameter = 2.0 * radius
            
            # Apply size thresholds
            if diameter < self.MIN_HOLE_DIAMETER:
                logger.debug(f"Face {face['face_index']}: diameter {diameter:.2f}mm < min threshold, skipping")
                continue
            
            if diameter > self.MAX_HOLE_DIAMETER:
                logger.debug(f"Face {face['face_index']}: diameter {diameter:.2f}mm > max threshold, skipping")
                continue
            
            cylinder_faces.append(face)
        
        filtered_count = len(self.classified_faces) - len([f for f in self.classified_faces if f['surface_type'] == 'cylinder'])
        if filtered_count > 0:
            logger.debug(f"Filtered out {filtered_count} non-cylinder faces")
        
        return cylinder_faces
    
    def _compute_depth_from_area(self, area: float, radius: float) -> float:
        """Computes hole depth using: depth = area / (2π × r).
        
        Args:
            area: Lateral surface area of cylinder in mm²
            radius: Cylinder radius in mm
        
        Returns:
            Depth in mm, rounded to 4 decimal places
        """
        if radius <= 0:
            return 0.0
        
        depth = area / (2.0 * math.pi * radius)
        return round(depth, 4)
    
    def _normalise_axis(self, axis: Dict[str, float]) -> tuple:
        """Normalises axis direction for grouping comparison.
        
        Axes (0, 0, 1) and (0, 0, -1) represent the same hole axis.
        Normalize to ensure consistent grouping.
        
        Args:
            axis: Dictionary with x, y, z components
        
        Returns:
            Tuple of (x, y, z) with primary component positive
        """
        x, y, z = axis['x'], axis['y'], axis['z']
        
        # Find the component with largest absolute value
        abs_x, abs_y, abs_z = abs(x), abs(y), abs(z)
        
        # Flip all components if primary component is negative
        if abs_z >= abs_x and abs_z >= abs_y:
            # Z is primary
            if z < 0:
                x, y, z = -x, -y, -z
        elif abs_y >= abs_x:
            # Y is primary
            if y < 0:
                x, y, z = -x, -y, -z
        else:
            # X is primary
            if x < 0:
                x, y, z = -x, -y, -z
        
        return (round(x, 3), round(y, 3), round(z, 3))
    
    def _classify_hole_type(self, depth: float, diameter: float) -> str:
        """Classifies hole as through, blind, or unknown.
        
        Uses depth-to-diameter ratio and bounding box comparison as heuristics.
        Note: Without full B-Rep topology adjacency analysis (future step),
        classification is heuristic-based.
        
        Args:
            depth: Hole depth in mm
            diameter: Hole diameter in mm
        
        Returns:
            "through", "blind", or "unknown"
        """
        if diameter <= 0:
            return "unknown"
        
        min_bbox_dim = min(
            self.bounding_box['length'],
            self.bounding_box['width'],
            self.bounding_box['height']
        )
        
        ratio = depth / diameter
        
        # If depth is within tolerance of minimum bounding dimension, likely through
        if min_bbox_dim > 0 and abs(depth - min_bbox_dim) / min_bbox_dim < self.THROUGH_HOLE_DEPTH_TOLERANCE:
            return "through"
        elif ratio >= 3.0:
            # Deep hole — likely blind (drilling depth risk)
            return "blind"
        else:
            return "unknown"
    
    def _is_standard_size(self, diameter: float) -> bool:
        """Returns True if diameter matches a standard drill size within ±0.1mm.
        
        Args:
            diameter: Hole diameter in mm
        
        Returns:
            True if matches standard size, False otherwise
        """
        tolerance = 0.1
        for standard_size in self.STANDARD_DRILL_SIZES:
            if abs(diameter - standard_size) <= tolerance:
                return True
        return False
    
    def _build_hole_record(self, face_group: List[Dict[str, Any]], hole_id: int) -> Optional[Dict[str, Any]]:
        """Builds a single hole record from a group of cylinder faces.
        
        For Phase 3, face_group contains a single face.
        Future enhancement: support grouped faces for stepped holes.
        
        Args:
            face_group: List of cylinder face dictionaries
            hole_id: Sequential hole ID
        
        Returns:
            Hole record dictionary or None if invalid
        """
        if not face_group:
            return None
        
        # For Phase 3: single face per hole
        face = face_group[0]
        
        radius = face.get('radius')
        area = face.get('area', 0.0)
        axis_direction = face.get('axis_direction')
        
        if radius is None or radius <= 0:
            return None
        
        diameter = round(2.0 * radius, 4)
        depth = self._compute_depth_from_area(area, radius)
        
        # Apply depth threshold
        if depth < self.MIN_HOLE_DEPTH:
            logger.debug(f"Hole {hole_id}: depth {depth:.2f}mm < min threshold, skipping")
            return None
        
        hole_type = self._classify_hole_type(depth, diameter)
        is_standard = self._is_standard_size(diameter)
        depth_to_diameter_ratio = round(depth / diameter, 2) if diameter > 0 else 0.0
        
        # Normalize axis direction
        normalized_axis = None
        if axis_direction:
            normalized_axis = {
                'x': axis_direction['x'],
                'y': axis_direction['y'],
                'z': axis_direction['z']
            }
        
        logger.debug(f"Hole {hole_id}: diameter={diameter:.2f}mm, depth={depth:.2f}mm, type={hole_type}")
        
        hole_record = {
            'hole_id': hole_id,
            'diameter_mm': diameter,
            'radius_mm': radius,
            'depth_mm': depth,
            'type': hole_type,
            'axis_direction': normalized_axis,
            'area_mm2': area,
            'depth_to_diameter_ratio': depth_to_diameter_ratio,
            'is_standard_size': is_standard,
            'face_indices': [face['face_index']]
        }
        
        return hole_record
    
    def _compute_size_distribution(self, holes: List[Dict[str, Any]]) -> Dict[str, int]:
        """Groups holes by diameter and counts occurrences.
        
        Args:
            holes: List of hole record dictionaries
        
        Returns:
            Dictionary mapping diameter (as string) to count
        """
        distribution = {}
        
        for hole in holes:
            diameter_str = str(hole['diameter_mm'])
            distribution[diameter_str] = distribution.get(diameter_str, 0) + 1
        
        return distribution
    
    def _get_most_common_diameter(self, distribution: Dict[str, int]) -> Optional[float]:
        """Returns the most common hole diameter.
        
        Args:
            distribution: Diameter distribution dictionary
        
        Returns:
            Most common diameter as float, or None if no holes
        """
        if not distribution:
            return None
        
        most_common_str = max(distribution.keys(), key=lambda k: distribution[k])
        return float(most_common_str)
    
    def _apply_config_thresholds(self) -> None:
        """Overrides default thresholds from config if provided."""
        if 'min_diameter_mm' in self.config:
            self.MIN_HOLE_DIAMETER = self.config['min_diameter_mm']
        if 'max_diameter_mm' in self.config:
            self.MAX_HOLE_DIAMETER = self.config['max_diameter_mm']
        if 'min_depth_mm' in self.config:
            self.MIN_HOLE_DEPTH = self.config['min_depth_mm']
        if 'axis_tolerance' in self.config:
            self.AXIS_TOLERANCE = self.config['axis_tolerance']
        if 'through_hole_depth_tolerance' in self.config:
            self.THROUGH_HOLE_DEPTH_TOLERANCE = self.config['through_hole_depth_tolerance']
        
        logger.debug(f"Hole detection thresholds: diameter={self.MIN_HOLE_DIAMETER}-{self.MAX_HOLE_DIAMETER}mm, depth>={self.MIN_HOLE_DEPTH}mm")
    
    def __repr__(self) -> str:
        """String representation of the detector."""
        return f"HoleDetector(faces={len(self.classified_faces)})"
