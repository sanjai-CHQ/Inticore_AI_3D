"""Fillet detector for feature recognition.

This module provides the FilletDetector class for detecting and classifying fillet
features from pre-classified torus face data. Fillets are identified from torus
faces and grouped by minor radius (the actual fillet radius).
"""

import math
from typing import Dict, Any, List, Optional

from OCP.TopoDS import TopoDS_Shape, TopoDS_Face, TopoDS
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Torus

from utils.logger import get_logger


logger = get_logger(__name__)


class FilletDetector:
    """Detects and classifies fillet features from pre-classified torus face data.
    
    Fillets are identified from torus faces. For each torus face:
    - The minor radius of the torus = the fillet radius
    - The major radius = distance from the fillet centre to the part edge axis
    
    Requires direct access to TopoDS_Shape for torus geometry extraction,
    as torus-specific data (minor/major radius) was not captured in Phase 2.
    
    Uses classified_faces for face index mapping and area data.
    
    Attributes:
        shape: TopoDS_Shape to analyze
        classified_faces: List of face dictionaries from SurfaceClassifier
        config: Configuration dictionary with thresholds
    
    Examples:
        >>> detector = FilletDetector(shape, classified_faces)
        >>> result = detector.detect_fillets()
        >>> print(f"Found {result['total_fillet_count']} fillet faces")
    """
    
    # Default thresholds (can be overridden from config)
    MIN_FILLET_RADIUS: float = 0.1    # mm
    MAX_FILLET_RADIUS: float = 50.0   # mm
    RADIUS_TOLERANCE: float = 0.05    # mm for grouping
    TIGHT_TOLERANCE_THRESHOLD: float = 1.0  # mm
    
    # Standard machining fillet radii (mm)
    STANDARD_FILLET_RADII = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
    
    def __init__(
        self,
        shape: TopoDS_Shape,
        classified_faces: List[Dict[str, Any]],
        config: Optional[Dict[str, Any]] = None
    ):
        """Initialize the fillet detector.
        
        Args:
            shape: TopoDS_Shape object (needed for torus geometry extraction)
            classified_faces: List of face dictionaries from SurfaceClassifier
            config: Optional configuration dictionary with thresholds
        """
        self.shape = shape
        self.classified_faces = classified_faces
        self.config = config or {}
        self._apply_config_thresholds()
        logger.info("Initialized FilletDetector")
    
    def detect_fillets(self) -> Dict[str, Any]:
        """Main entry point. Returns complete fillet detection result.
        
        Returns:
            Dictionary with keys:
                total_fillet_count: int
                unique_radii_count: int
                fillets: list[dict]
                radius_distribution: dict[str, int]
                smallest_radius: float | None
                largest_radius: float | None
                requires_tight_tolerance: bool
        """
        logger.info("Starting fillet detection...")
        
        # Step 1: Get torus face indices
        torus_face_indices = self._get_torus_face_indices()
        logger.info(f"Torus faces available: {len(torus_face_indices)}")
        
        if len(torus_face_indices) == 0:
            logger.warning("No torus faces found — no fillets to detect")
            return {
                'total_fillet_count': 0,
                'unique_radii_count': 0,
                'fillets': [],
                'radius_distribution': {},
                'smallest_radius': None,
                'largest_radius': None,
                'requires_tight_tolerance': False
            }
        
        # Step 2: Extract torus geometry
        logger.debug(f"Extracting torus geometry for {len(torus_face_indices)} faces...")
        torus_data = self._extract_torus_geometry(torus_face_indices)
        
        # Step 3: Filter and classify fillets
        fillet_faces = []
        for torus_face in torus_data:
            minor_radius = torus_face['minor_radius']
            area = torus_face['area']
            
            if self._classify_fillet(minor_radius, area):
                fillet_faces.append(torus_face)
        
        logger.debug(f"Classified {len(fillet_faces)} torus faces as fillets")
        
        if len(fillet_faces) == 0:
            logger.warning("No valid fillets found after filtering")
            return {
                'total_fillet_count': 0,
                'unique_radii_count': 0,
                'fillets': [],
                'radius_distribution': {},
                'smallest_radius': None,
                'largest_radius': None,
                'requires_tight_tolerance': False
            }
        
        # Step 4: Group by radius
        radius_groups = self._group_by_radius(fillet_faces)
        
        # Step 5: Build fillet records
        fillets = []
        fillet_id = 1
        
        for radius, faces in sorted(radius_groups.items()):
            fillet_record = self._build_fillet_record(radius, faces, fillet_id)
            if fillet_record:
                fillets.append(fillet_record)
                fillet_id += 1
        
        # Step 6: Compute statistics
        total_count = sum(f['count'] for f in fillets)
        unique_radii_count = len(fillets)
        radius_distribution = {str(f['radius_mm']): f['count'] for f in fillets}
        
        radii = [f['radius_mm'] for f in fillets]
        smallest_radius = min(radii) if radii else None
        largest_radius = max(radii) if radii else None
        requires_tight_tolerance = any(f['requires_tight_tolerance'] for f in fillets)
        
        # Log summary
        logger.info(f"Fillet detection complete: {total_count} fillet faces across {unique_radii_count} unique radii")
        if smallest_radius:
            logger.info(f"  Smallest radius: {smallest_radius}mm")
        if largest_radius:
            logger.info(f"  Largest radius: {largest_radius}mm")
        logger.info(f"  Tight tolerance required: {requires_tight_tolerance}")
        
        result = {
            'total_fillet_count': total_count,
            'unique_radii_count': unique_radii_count,
            'fillets': fillets,
            'radius_distribution': radius_distribution,
            'smallest_radius': smallest_radius,
            'largest_radius': largest_radius,
            'requires_tight_tolerance': requires_tight_tolerance
        }
        
        return result
    
    def _get_torus_face_indices(self) -> List[int]:
        """Extracts face indices of all torus faces from classified_faces.
        
        Returns:
            List of face indices for torus faces
        """
        torus_indices = []
        
        for face in self.classified_faces:
            if face['surface_type'] == 'torus':
                torus_indices.append(face['face_index'])
        
        return torus_indices
    
    def _extract_torus_geometry(self, torus_face_indices: List[int]) -> List[Dict[str, Any]]:
        """Traverses TopoDS_Shape to extract minor and major radius for each torus face.
        
        Only processes faces at the specified indices.
        
        Args:
            torus_face_indices: List of face indices to process
        
        Returns:
            List of torus geometry dictionaries with minor_radius, major_radius, area
        """
        torus_data = []
        explorer = TopExp_Explorer(self.shape, TopAbs_FACE)
        
        current_index = 0
        torus_indices_set = set(torus_face_indices)
        
        while explorer.More():
            if current_index in torus_indices_set:
                face_shape = explorer.Current()
                face = TopoDS.Face_s(face_shape)  # OCP cast pattern
                
                try:
                    adaptor = BRepAdaptor_Surface(face)
                    
                    if adaptor.GetType() == GeomAbs_Torus:
                        torus = adaptor.Torus()  # Returns gp_Torus
                        minor_radius = round(torus.MinorRadius(), 4)
                        major_radius = round(torus.MajorRadius(), 4)
                        
                        # Get area from classified_faces
                        area = 0.0
                        for classified_face in self.classified_faces:
                            if classified_face['face_index'] == current_index:
                                area = classified_face.get('area', 0.0)
                                break
                        
                        torus_data.append({
                            'face_index': current_index,
                            'minor_radius': minor_radius,  # This is the fillet radius
                            'major_radius': major_radius,
                            'area': area
                        })
                        
                        logger.debug(f"Face {current_index}: torus minor_r={minor_radius}mm, major_r={major_radius}mm")
                    else:
                        logger.warning(f"Face {current_index} marked as torus but GetType() != GeomAbs_Torus")
                
                except Exception as e:
                    logger.warning(f"Failed to extract torus geometry for face {current_index}: {e}")
            
            explorer.Next()
            current_index += 1
        
        return torus_data
    
    def _classify_fillet(self, minor_radius: float, area: float) -> bool:
        """Returns True if this torus face is a fillet, False otherwise.
        
        Applies size filters and area consistency check.
        
        Args:
            minor_radius: Torus minor radius (fillet radius) in mm
            area: Face area in mm²
        
        Returns:
            True if classified as fillet, False otherwise
        """
        # Rule 1: Radius size filter
        if minor_radius < self.MIN_FILLET_RADIUS:
            logger.debug(f"Torus minor_radius {minor_radius}mm < min threshold, skipping")
            return False
        
        if minor_radius > self.MAX_FILLET_RADIUS:
            logger.debug(f"Torus minor_radius {minor_radius}mm > max threshold, skipping")
            return False
        
        # For Phase 3, accept all torus faces that pass size filter
        # Future enhancement: add area consistency check
        return True
    
    def _group_by_radius(self, fillet_faces: List[Dict[str, Any]]) -> Dict[float, List[Dict[str, Any]]]:
        """Groups fillet faces by minor radius within RADIUS_TOLERANCE.
        
        Args:
            fillet_faces: List of fillet face dictionaries
        
        Returns:
            Dictionary mapping radius to list of face records
        """
        groups = {}
        
        for face in fillet_faces:
            radius = face['minor_radius']
            placed = False
            
            # Try to place in existing group
            for existing_radius in groups:
                if abs(radius - existing_radius) <= self.RADIUS_TOLERANCE:
                    groups[existing_radius].append(face)
                    placed = True
                    break
            
            # Create new group if not placed
            if not placed:
                groups[radius] = [face]
        
        return groups
    
    def _compute_edge_length(self, area: float, minor_radius: float) -> float:
        """Approximates total fillet edge length from face area.
        
        For a quarter-torus fillet: area ≈ 2π × major_radius × (π/2 × minor_radius)
        This is a rough approximation for edge length estimation.
        
        Args:
            area: Face area in mm²
            minor_radius: Fillet radius in mm
        
        Returns:
            Estimated edge length in mm, rounded to 4 decimal places
        """
        if minor_radius <= 0:
            return 0.0
        
        # Simplified approximation: edge_length ≈ area / (π/2 × minor_radius)
        edge_length = area / ((math.pi / 2.0) * minor_radius)
        return round(edge_length, 4)
    
    def _is_standard_radius(self, radius: float) -> bool:
        """Returns True if radius matches a standard machining fillet size.
        
        Args:
            radius: Fillet radius in mm
        
        Returns:
            True if matches standard size, False otherwise
        """
        tolerance = 0.05
        for standard_radius in self.STANDARD_FILLET_RADII:
            if abs(radius - standard_radius) <= tolerance:
                return True
        return False
    
    def _build_fillet_record(
        self,
        radius: float,
        faces: List[Dict[str, Any]],
        fillet_id: int
    ) -> Optional[Dict[str, Any]]:
        """Builds a single fillet group record.
        
        Args:
            radius: Fillet radius (minor radius of torus)
            faces: List of fillet face dictionaries with this radius
            fillet_id: Sequential fillet ID
        
        Returns:
            Fillet record dictionary or None if invalid
        """
        if not faces:
            return None
        
        count = len(faces)
        total_area = sum(f['area'] for f in faces)
        total_edge_length = self._compute_edge_length(total_area, radius)
        is_standard = self._is_standard_radius(radius)
        requires_tight_tolerance = radius < self.TIGHT_TOLERANCE_THRESHOLD
        tool_radius_required = radius
        face_indices = [f['face_index'] for f in faces]
        
        # Log per-radius group
        logger.info(f"Fillet R{radius:.2f}mm: {count} faces, estimated edge length {total_edge_length:.2f}mm")
        if requires_tight_tolerance:
            logger.warning(f"Fillet R{radius:.2f}mm requires precision tooling (radius < {self.TIGHT_TOLERANCE_THRESHOLD}mm)")
        
        fillet_record = {
            'fillet_id': fillet_id,
            'radius_mm': radius,
            'count': count,
            'total_edge_length_mm': total_edge_length,
            'is_standard_radius': is_standard,
            'requires_tight_tolerance': requires_tight_tolerance,
            'tool_radius_required_mm': tool_radius_required,
            'face_indices': face_indices
        }
        
        return fillet_record
    
    def _apply_config_thresholds(self) -> None:
        """Overrides default thresholds from config if provided."""
        if 'min_radius_mm' in self.config:
            self.MIN_FILLET_RADIUS = self.config['min_radius_mm']
        if 'max_radius_mm' in self.config:
            self.MAX_FILLET_RADIUS = self.config['max_radius_mm']
        if 'radius_grouping_tolerance' in self.config:
            self.RADIUS_TOLERANCE = self.config['radius_grouping_tolerance']
        if 'tight_tolerance_threshold' in self.config:
            self.TIGHT_TOLERANCE_THRESHOLD = self.config['tight_tolerance_threshold']
        
        logger.debug(f"Fillet detection thresholds: radius={self.MIN_FILLET_RADIUS}-{self.MAX_FILLET_RADIUS}mm, grouping_tolerance={self.RADIUS_TOLERANCE}mm")
    
    def __repr__(self) -> str:
        """String representation of the detector."""
        return f"FilletDetector(faces={len(self.classified_faces)})"
