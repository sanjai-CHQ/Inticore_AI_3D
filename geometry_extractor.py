"""Geometric property extractor for B-Rep models.

This module provides the GeometryExtractor class for computing global geometric
properties (volume, surface area, center of gravity) and bounding box information
from TopoDS_Shape objects.
"""

from typing import Dict, Any, Optional, List

from OCP.TopoDS import TopoDS_Shape, TopoDS
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_SOLID, TopAbs_FACE
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.ShapeFix import ShapeFix_Shape, ShapeFix_Solid
from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
from OCP.gp import gp_Pnt

from utils.logger import get_logger


logger = get_logger(__name__)


class GeometryExtractor:
    """Extracts geometric properties with industrial-grade precision.
    
    This class implements high-precision methods for computing physical properties,
    including shape healing, numerical stabilization via system point, and
    error-compensated summation.
    
    Attributes:
        INTEGRATION_TOLERANCE: Relative precision for Gauss quadrature (1e-9)
        SEWING_TOLERANCE: Tolerance for closing micro-gaps (1e-3 mm)
    """
    
    INTEGRATION_TOLERANCE = 1e-9
    SEWING_TOLERANCE = 1e-3
    
    def __init__(self, shape: TopoDS_Shape, heal: bool = True):
        """Initialize the high-precision geometry extractor.
        
        Args:
            shape: TopoDS_Shape object to analyze
            heal: Whether to apply the shape healing pipeline (default: True)
        """
        self.original_shape = shape
        if heal:
            logger.info("Applying shape healing pipeline for precision")
            self.shape = self._heal_shape(shape)
        else:
            self.shape = shape
            
        self._system_point = self._compute_system_point()
        logger.info(f"Initialized GeometryExtractor with system point: {self._system_point.X():.2f}, {self._system_point.Y():.2f}, {self._system_point.Z():.2f}")
    
    def _heal_shape(self, shape: TopoDS_Shape) -> TopoDS_Shape:
        """Apply a healing pipeline to ensure a watertight solid for measurement.
        
        Steps:
        1. Sewing to close micro-gaps between faces
        2. Fix shape topology and orientation
        3. Fix solid integrity
        """
        try:
            # 1. Sew gaps
            sewer = BRepBuilderAPI_Sewing(self.SEWING_TOLERANCE)
            sewer.Add(shape)
            sewer.Perform()
            sewn = sewer.SewedShape()
            
            # 2. General shape fix
            fixer = ShapeFix_Shape(sewn)
            fixer.SetPrecision(1e-6)
            fixer.SetMinTolerance(1e-8)
            fixer.SetMaxTolerance(1e-3)
            fixer.Perform()
            fixed = fixer.Shape()
            
            # 3. Fix solid orientation
            solid_fixer = ShapeFix_Solid(fixed)
            solid_fixer.Perform()
            result = solid_fixer.Solid()
            
            # Use fixed shape if valid, else fall back to original
            analyzer = BRepCheck_Analyzer(result, True)
            if analyzer.IsValid():
                logger.info("Shape healing successful")
                return result
            else:
                logger.warning("Shape healing produced invalid geometry, falling back to original")
                return shape
        except Exception as e:
            logger.error(f"Shape healing failed: {e}")
            return shape

    def _compute_system_point(self) -> gp_Pnt:
        """Compute the bounding box center as a system point for numerical stability.
        
        Placing the origin near the centroid of the model reduces coordinate magnitudes
        and minimizes catastrophic cancellation during the Gauss divergence integration.
        """
        bbox = Bnd_Box()
        BRepBndLib.Add_s(self.shape, bbox)
        
        if bbox.IsVoid():
            return gp_Pnt(0, 0, 0)
            
        xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()
        return gp_Pnt(
            (xmin + xmax) / 2.0,
            (ymin + ymax) / 2.0,
            (zmin + zmax) / 2.0
        )

    def extract_properties(self) -> Dict[str, Any]:
        """Extract all geometric properties with high precision.
        
        Returns:
            Dictionary with global properties and a 'solids' list.
        """
        logger.info("Starting high-precision geometric property extraction")
        
        # Compute global properties for the entire shape
        result = self._extract_for_shape(self.shape)
        
        # Extract individual solids
        solids = []
        explorer = TopExp_Explorer(self.shape, TopAbs_SOLID)
        solid_idx = 1
        
        while explorer.More():
            solid_shape = explorer.Current()
            try:
                solid_props = self._extract_for_shape(solid_shape)
                solid_props['solid_id'] = solid_idx
                solids.append(solid_props)
                logger.info(f"  Solid {solid_idx}: Volume={solid_props['volume_mm3']:.6f} mm³")
            except ValueError as e:
                logger.warning(f"  Solid {solid_idx}: Extraction failed: {e}")
            
            solid_idx += 1
            explorer.Next()
            
        result['solids'] = solids
        result['solid_count'] = len(solids)
        
        logger.info(f"Extraction completed: {len(solids)} solids measured")
        return result

    def _extract_for_shape(self, shape: TopoDS_Shape) -> Dict[str, Any]:
        """Helper to extract properties for a specific shape component."""
        return {
            'volume_mm3': self._compute_volume(shape),
            'surface_area_mm2': self._compute_surface_area(shape),
            'center_of_gravity': self._compute_center_of_gravity(shape),
            'bounding_box': self._compute_bounding_box(shape),
        }
    
    def _compute_volume(self, shape: TopoDS_Shape) -> float:
        """Compute volume using system point and tight integration tolerance."""
        props = GProp_GProps(self._system_point)
        # Use tighter tolerance and OnlyClosed=True to ensure solid property extraction
        BRepGProp.VolumeProperties_s(shape, props, self.INTEGRATION_TOLERANCE, True)
        volume = props.Mass()
        
        if volume <= 0:
            logger.error(f"Invalid volume computed: {volume} mm³")
            raise ValueError(f"Volume computation failed: got {volume} mm³. Shape may be open or degenerate.")
        
        logger.debug(f"Computed volume: {volume:.8f} mm³")
        return volume
    
    def _compute_surface_area(self, shape: TopoDS_Shape) -> float:
        """Compute surface area using per-face integration and Kahan summation."""
        face_areas = []
        explorer = TopExp_Explorer(shape, TopAbs_FACE)
        
        while explorer.More():
            face = TopoDS.Face_s(explorer.Current())
            props = GProp_GProps(self._system_point)
            BRepGProp.SurfaceProperties_s(face, props, self.INTEGRATION_TOLERANCE)
            face_areas.append(props.Mass())
            explorer.Next()
        
        total_area = self._kahan_sum(face_areas)
        logger.debug(f"Computed surface area: {total_area:.8f} mm²")
        return total_area
    
    def _kahan_sum(self, values: List[float]) -> float:
        """Implement Kahan compensated summation to reduce floating-point accumulation error."""
        total = 0.0
        compensation = 0.0
        for v in values:
            y = v - compensation
            t = total + y
            compensation = (t - total) - y
            total = t
        return total

    def _compute_center_of_gravity(self, shape: TopoDS_Shape) -> Dict[str, float]:
        """Compute center of gravity with higher precision."""
        props = GProp_GProps(self._system_point)
        BRepGProp.VolumeProperties_s(shape, props, self.INTEGRATION_TOLERANCE, True)
        cog = props.CentreOfMass()
        
        return {
            'x': cog.X(),
            'y': cog.Y(),
            'z': cog.Z(),
        }
    
    def _compute_bounding_box(self, shape: TopoDS_Shape) -> Dict[str, Any]:
        """Compute axis-aligned bounding box with raw precision."""
        bbox = Bnd_Box()
        BRepBndLib.Add_s(shape, bbox)
        
        if bbox.IsVoid():
            return {'length': 0, 'width': 0, 'height': 0, 'max_dimension': 0, 'aspect_ratio': None}
            
        xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()
        
        length = xmax - xmin
        width = ymax - ymin
        height = zmax - zmin
        
        dimensions = [length, width, height]
        max_dim = max(dimensions)
        min_dim = min(dimensions)
        
        aspect_ratio = max_dim / min_dim if min_dim > 1e-9 else None
        
        return {
            'length': length,
            'width': width,
            'height': height,
            'max_dimension': max_dim,
            'aspect_ratio': aspect_ratio,
        }
    
    def __repr__(self) -> str:
        return f"GeometryExtractor(shape={self.shape})"
