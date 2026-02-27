"""Surface classifier for B-Rep face analysis.

This module provides the SurfaceClassifier class for classifying faces in a
B-Rep model by their underlying surface geometry type (plane, cylinder, cone, etc.).
This is the foundation for the Feature Recognition Engine.
"""

from typing import Dict, Any, List, Optional

from OCP.TopoDS import TopoDS_Shape, TopoDS_Face, TopoDS
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import (
    GeomAbs_Plane,
    GeomAbs_Cylinder,
    GeomAbs_Cone,
    GeomAbs_Sphere,
    GeomAbs_Torus,
    GeomAbs_BezierSurface,
    GeomAbs_BSplineSurface,
    GeomAbs_SurfaceOfRevolution,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_OffsetSurface,
    GeomAbs_OtherSurface,
)
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp

from utils.logger import get_logger


logger = get_logger(__name__)


class SurfaceClassifier:
    """Classifies faces in a B-Rep model by surface geometry type.
    
    This class is the foundational layer for the Feature Recognition Engine.
    It iterates over all faces in a B-Rep model and classifies each face by
    its underlying surface type:
    
    - Plane: Flat machined face, datum surface
    - Cylinder: Hole, boss, pin, fillet candidate
    - Cone: Countersink, chamfer
    - Sphere: Dome, ball-end feature
    - Torus: O-ring groove, toroidal feature
    - Bezier: Sculpted/organic surface
    - BSpline: Complex freeform surface
    - Revolution: Turned/revolved feature
    - Extrusion: Extruded profile
    - Offset: Offset/shelled face
    - Other: Unknown/unsupported
    
    For cylinder faces, additional metadata (radius, axis direction) is extracted
    for use in future hole detection algorithms.
    
    Attributes:
        shape: TopoDS_Shape to analyze
        classified_faces: List of classified face dictionaries
    
    Examples:
        >>> classifier = SurfaceClassifier(shape)
        >>> result = classifier.classify_all_faces()
        >>> print(f"Found {result['surface_type_counts']['cylinder']} cylinder faces")
    """
    
    # Mapping from OpenCascade surface type constants to human-readable labels
    SURFACE_TYPE_MAP = {
        GeomAbs_Plane: "plane",
        GeomAbs_Cylinder: "cylinder",
        GeomAbs_Cone: "cone",
        GeomAbs_Sphere: "sphere",
        GeomAbs_Torus: "torus",
        GeomAbs_BezierSurface: "bezier",
        GeomAbs_BSplineSurface: "bspline",
        GeomAbs_SurfaceOfRevolution: "revolution",
        GeomAbs_SurfaceOfExtrusion: "extrusion",
        GeomAbs_OffsetSurface: "offset",
        GeomAbs_OtherSurface: "other",
    }
    
    def __init__(self, shape: TopoDS_Shape):
        """Initialize the surface classifier.
        
        Args:
            shape: TopoDS_Shape object to analyze
        """
        self.shape = shape
        self.classified_faces: List[Dict[str, Any]] = []
        logger.info("Initialized SurfaceClassifier")
    
    def classify_all_faces(self) -> Dict[str, Any]:
        """Classify all faces in the shape by surface type.
        
        This is the main entry point for the classifier. It:
        1. Iterates over all faces using TopExp_Explorer
        2. Classifies each face by surface type
        3. Extracts additional metadata for specific surface types (e.g., cylinder radius)
        4. Computes face area for each face
        5. Aggregates surface type counts
        
        Returns:
            Dictionary with the following structure:
            {
                'total_faces_analysed': int,
                'surface_type_counts': {
                    'plane': int,
                    'cylinder': int,
                    ...
                },
                'classified_faces': [
                    {
                        'face_index': int,
                        'surface_type': str,
                        'radius': float | None,
                        'axis_direction': {'x': float, 'y': float, 'z': float} | None,
                        'area': float
                    },
                    ...
                ]
            }
        
        Raises:
            ValueError: If no faces are found in the shape
        """
        logger.info("Starting surface classification")
        
        # Clear any previous classification data
        self.classified_faces = []
        
        # Iterate over all faces
        explorer = TopExp_Explorer(self.shape, TopAbs_FACE)
        face_index = 0
        
        while explorer.More():
            # Get the current face and cast it to TopoDS_Face
            face_shape = explorer.Current()
            face = TopoDS.Face_s(face_shape)
            
            try:
                # Classify this face
                face_data = self._classify_face(face, face_index)
                self.classified_faces.append(face_data)
                
            except Exception as e:
                # Handle per-face exceptions gracefully
                logger.warning(
                    f"Failed to classify face {face_index}: {e}. "
                    f"Marking as 'other' and continuing."
                )
                # Add a fallback entry
                self.classified_faces.append({
                    'face_index': face_index,
                    'surface_type': 'other',
                    'radius': None,
                    'axis_direction': None,
                    'area': 0.0,
                })
            
            face_index += 1
            explorer.Next()
        
        # Validate that we found at least one face
        total_faces = len(self.classified_faces)
        if total_faces == 0:
            logger.error("No faces found in shape")
            raise ValueError(
                "No faces found in the shape. "
                "The shape may be empty or contain no valid geometry."
            )
        
        # Count surface types
        surface_type_counts = self._count_surface_types()
        
        # Check if all faces are classified as "other" (possible degenerate model)
        if surface_type_counts.get('other', 0) == total_faces:
            logger.warning(
                f"All {total_faces} faces classified as 'other'. "
                f"This may indicate a degenerate or unsupported geometry."
            )
        
        # Log summary
        logger.info(f"Surface classification complete: {total_faces} faces analysed")
        logger.info(f"  Planes: {surface_type_counts.get('plane', 0)}")
        logger.info(f"  Cylinders: {surface_type_counts.get('cylinder', 0)}")
        logger.info(f"  Cones: {surface_type_counts.get('cone', 0)}")
        logger.info(f"  Spheres: {surface_type_counts.get('sphere', 0)}")
        logger.info(f"  Torus: {surface_type_counts.get('torus', 0)}")
        logger.info(f"  B-Splines: {surface_type_counts.get('bspline', 0)}")
        logger.info(f"  Bezier: {surface_type_counts.get('bezier', 0)}")
        logger.info(f"  Other: {surface_type_counts.get('other', 0)}")
        
        result = {
            'total_faces_analysed': total_faces,
            'surface_type_counts': surface_type_counts,
            'classified_faces': self.classified_faces,
        }
        
        return result
    
    def _classify_face(self, face: TopoDS_Face, face_index: int) -> Dict[str, Any]:
        """Classify a single face by its surface type.
        
        Args:
            face: TopoDS_Face to classify
            face_index: Sequential index of this face
        
        Returns:
            Dictionary with face classification data
        """
        # Create surface adaptor for this face
        adaptor = BRepAdaptor_Surface(face)
        surface_type_enum = adaptor.GetType()
        
        # Map to human-readable label
        surface_type = self.SURFACE_TYPE_MAP.get(surface_type_enum, "other")
        
        # Initialize metadata fields
        radius = None
        axis_direction = None
        
        # Extract additional metadata for specific surface types
        if surface_type == "cylinder":
            radius, axis_direction = self._extract_cylinder_metadata(adaptor)
        elif surface_type == "cone":
            # For cones, extract radius at apex (can be extended in future)
            try:
                cone = adaptor.Cone()
                radius = round(cone.RefRadius(), 4)
            except Exception as e:
                logger.debug(f"Could not extract cone radius for face {face_index}: {e}")
        
        # Compute face area
        area = self._compute_face_area(face)
        
        face_data = {
            'face_index': face_index,
            'surface_type': surface_type,
            'radius': radius,
            'axis_direction': axis_direction,
            'area': area,
        }
        
        logger.debug(f"Face {face_index}: {surface_type}, area={area:.4f} mm²")
        
        return face_data
    
    def _extract_cylinder_metadata(self, adaptor: BRepAdaptor_Surface) -> tuple:
        """Extract radius and axis direction from a cylindrical surface.
        
        This metadata is critical for future hole detection algorithms.
        
        Args:
            adaptor: BRepAdaptor_Surface for a cylinder face
        
        Returns:
            Tuple of (radius, axis_direction) where:
                - radius: float (mm), rounded to 4 decimal places
                - axis_direction: dict with x, y, z components
        """
        try:
            cylinder = adaptor.Cylinder()
            radius = round(cylinder.Radius(), 4)
            
            axis = cylinder.Axis().Direction()
            axis_direction = {
                'x': round(axis.X(), 4),
                'y': round(axis.Y(), 4),
                'z': round(axis.Z(), 4),
            }
            
            return radius, axis_direction
            
        except Exception as e:
            logger.debug(f"Could not extract cylinder metadata: {e}")
            return None, None
    
    def _compute_face_area(self, face: TopoDS_Face) -> float:
        """Compute the area of a single face.
        
        Args:
            face: TopoDS_Face to measure
        
        Returns:
            Face area in mm², rounded to 4 decimal places
        """
        try:
            props = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, props)
            area = props.Mass()  # Mass() returns area for surface properties
            return round(area, 4)
        except Exception as e:
            logger.debug(f"Could not compute face area: {e}")
            return 0.0
    
    def _count_surface_types(self) -> Dict[str, int]:
        """Aggregate surface type counts from classified faces.
        
        Returns:
            Dictionary mapping surface type labels to counts
        """
        # Initialize counts for all known surface types
        counts = {label: 0 for label in self.SURFACE_TYPE_MAP.values()}
        
        # Count occurrences
        for face_data in self.classified_faces:
            surface_type = face_data['surface_type']
            counts[surface_type] = counts.get(surface_type, 0) + 1
        
        return counts
    
    def __repr__(self) -> str:
        """String representation of the classifier."""
        return f"SurfaceClassifier(faces_classified={len(self.classified_faces)})"
