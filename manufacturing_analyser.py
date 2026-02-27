"""Manufacturing heuristics engine for production analysis.

This module provides the ManufacturingAnalyser class for transforming geometric
and feature data into actionable manufacturing intelligence. This is a PURE
COMPUTATION module — no OCP, no geometry access, no file I/O.

All inputs come from the structured pipeline result dictionary assembled by main.py.
"""

import math
from typing import Dict, Any, List, Optional

from utils.logger import get_logger


logger = get_logger(__name__)


class ManufacturingAnalyser:
    """Manufacturing Heuristics Engine — Phase 4, Step 7.
    
    Transforms all prior pipeline outputs into manufacturing intelligence.
    This is a PURE COMPUTATION module — no OCP, no file I/O, no geometry.
    All inputs come from the structured pipeline result dict.
    
    Produces:
        - Complexity score (0.0 to 1.0)
        - Complexity band (very_simple to very_complex)
        - Manufacturing type suggestion with confidence
        - Manufacturability flags (info / warning / critical)
        - Cost driver summary (flat dict for cost engine consumption)
    
    Attributes:
        result: Complete pipeline result dictionary
        config: Configuration dictionary with weights and thresholds
    
    Examples:
        >>> analyser = ManufacturingAnalyser(pipeline_result, config)
        >>> analysis = analyser.analyse()
        >>> print(f"Complexity: {analysis['complexity_score']:.4f}")
    """
    
    # Default complexity weights (must sum to 1.0)
    WEIGHT_FACE_FACTOR: float = 0.30
    WEIGHT_HOLE_FACTOR: float = 0.30
    WEIGHT_FILLET_FACTOR: float = 0.20
    WEIGHT_CURVATURE_FACTOR: float = 0.20
    
    # Default normalisation reference values
    FACE_COUNT_MAX: int = 500
    HOLE_COUNT_MAX: int = 50
    FILLET_FACE_COUNT_MAX: int = 50
    
    # Complexity band thresholds
    BAND_VERY_SIMPLE_MAX: float = 0.20
    BAND_SIMPLE_MAX: float = 0.40
    BAND_MODERATE_MAX: float = 0.60
    BAND_COMPLEX_MAX: float = 0.80
    # anything above BAND_COMPLEX_MAX = very_complex
    
    def __init__(self, pipeline_result: Dict[str, Any], config: Optional[Dict[str, Any]] = None):
        """Initialize the manufacturing analyser.
        
        Args:
            pipeline_result: The complete result dict assembled by main.py
                             containing all prior phase outputs.
            config: Optional config overrides for weights/thresholds.
        """
        self.result = pipeline_result
        self.config = config or {}
        self._apply_config_overrides()
        logger.info("Initialized ManufacturingAnalyser")
    
    def analyse(self) -> Dict[str, Any]:
        """Main entry point. Runs all four sub-analyses and returns
        the complete manufacturing_analysis dict.
        
        Returns:
            dict with keys:
                complexity_score, complexity_band,
                manufacturing_type, manufacturability_flags,
                cost_driver_summary
        """
        logger.info("Starting manufacturing analysis...")
        
        # 7.1: Compute complexity score
        complexity_score = self._compute_complexity_score()
        complexity_band = self._get_complexity_band(complexity_score)
        
        # 7.2: Infer manufacturing type
        mfg_type = self._infer_manufacturing_type()
        
        # 7.3: Evaluate manufacturability flags
        flags = self._evaluate_manufacturability_flags(complexity_score)
        
        # 7.4: Build cost driver summary
        cost_drivers = self._build_cost_driver_summary(complexity_score, flags)
        
        logger.info(f"Manufacturing analysis complete")
        logger.info(f"  Complexity: {complexity_score:.4f} ({complexity_band})")
        logger.info(f"  Process: {mfg_type['suggested_process']} (confidence: {mfg_type['confidence']})")
        logger.info(f"  Flags: {len(flags)} total")
        
        return {
            "complexity_score": complexity_score,
            "complexity_band": complexity_band,
            "manufacturing_type": mfg_type,
            "manufacturability_flags": flags,
            "cost_driver_summary": cost_drivers
        }
    
    def _compute_complexity_score(self) -> float:
        """Computes weighted complexity score from all four factors.
        
        Returns:
            Complexity score in range [0.0, 1.0], rounded to 4 decimal places
        """
        face_factor = self._compute_face_factor()
        hole_factor = self._compute_hole_factor()
        fillet_factor = self._compute_fillet_factor()
        curvature_factor = self._compute_curvature_factor()
        
        logger.debug(f"  Face factor:      {face_factor:.4f}")
        logger.debug(f"  Hole factor:      {hole_factor:.4f}")
        logger.debug(f"  Fillet factor:    {fillet_factor:.4f}")
        logger.debug(f"  Curvature factor: {curvature_factor:.4f}")
        
        complexity_score = (
            (self.WEIGHT_FACE_FACTOR * face_factor) +
            (self.WEIGHT_HOLE_FACTOR * hole_factor) +
            (self.WEIGHT_FILLET_FACTOR * fillet_factor) +
            (self.WEIGHT_CURVATURE_FACTOR * curvature_factor)
        )
        
        # Clamp to [0.0, 1.0]
        complexity_score = max(0.0, min(1.0, complexity_score))
        complexity_score = round(complexity_score, 4)
        
        return complexity_score
    
    def _compute_face_factor(self) -> float:
        """Face count normalised to [0.0, 1.0].
        
        Returns:
            Normalised face factor
        """
        face_count = self.result.get("topology", {}).get("faces", 0)
        face_factor = min(face_count / self.FACE_COUNT_MAX, 1.0)
        return face_factor
    
    def _compute_hole_factor(self) -> float:
        """Hole count + diversity normalised to [0.0, 1.0].
        
        Returns:
            Normalised hole factor with diversity bonus
        """
        holes_data = self.result.get("features", {}).get("holes", {})
        hole_count = holes_data.get("total_hole_count", 0)
        hole_size_dist = holes_data.get("hole_size_distribution", {})
        unique_diameters = len(hole_size_dist)
        
        # Base hole factor: 0 holes = 0.0, HOLE_COUNT_MAX+ holes = 1.0
        base_hole_factor = min(hole_count / self.HOLE_COUNT_MAX, 1.0)
        
        # Diversity penalty: more unique diameters = more tool changes
        diversity_bonus = min((unique_diameters - 1) * 0.1, 0.3) if unique_diameters > 0 else 0.0
        
        hole_factor = min(base_hole_factor + diversity_bonus, 1.0)
        return hole_factor
    
    def _compute_fillet_factor(self) -> float:
        """Fillet count + radii + tight tolerance normalised to [0.0, 1.0].
        
        Returns:
            Normalised fillet factor with radii and tolerance bonuses
        """
        fillets_data = self.result.get("features", {}).get("fillets", {})
        fillet_face_count = fillets_data.get("total_fillet_count", 0)
        unique_radii_count = fillets_data.get("unique_radii_count", 0)
        has_tight_tol = fillets_data.get("requires_tight_tolerance", False)
        
        # Base fillet factor: 0 fillets = 0.0, FILLET_FACE_COUNT_MAX+ = 1.0
        base_fillet_factor = min(fillet_face_count / self.FILLET_FACE_COUNT_MAX, 1.0)
        
        # Unique radii penalty: each unique radius = another tool setup
        radii_bonus = min((unique_radii_count - 1) * 0.1, 0.3) if unique_radii_count > 0 else 0.0
        
        # Tight tolerance penalty
        tight_penalty = 0.2 if has_tight_tol else 0.0
        
        fillet_factor = min(base_fillet_factor + radii_bonus + tight_penalty, 1.0)
        return fillet_factor
    
    def _compute_curvature_factor(self) -> float:
        """Proportion of non-prismatic surfaces.
        
        Returns:
            Curvature factor (proportion of freeform faces)
        """
        surface_data = self.result.get("surface_classification", {})
        surface_counts = surface_data.get("surface_type_counts", {})
        total_faces = surface_data.get("total_faces_analysed", 0)
        
        # Non-prismatic surfaces: bspline, bezier, sphere, revolution, extrusion
        freeform_count = (
            surface_counts.get("bspline", 0) +
            surface_counts.get("bezier", 0) +
            surface_counts.get("sphere", 0) +
            surface_counts.get("revolution", 0) +
            surface_counts.get("extrusion", 0)
        )
        
        curvature_factor = round(freeform_count / total_faces, 4) if total_faces > 0 else 0.0
        return curvature_factor
    
    def _get_complexity_band(self, score: float) -> str:
        """Maps score to named band: very_simple / simple / moderate / complex / very_complex.
        
        Args:
            score: Complexity score in range [0.0, 1.0]
        
        Returns:
            Complexity band label
        """
        if score <= self.BAND_VERY_SIMPLE_MAX:
            return "very_simple"
        elif score <= self.BAND_SIMPLE_MAX:
            return "simple"
        elif score <= self.BAND_MODERATE_MAX:
            return "moderate"
        elif score <= self.BAND_COMPLEX_MAX:
            return "complex"
        else:
            return "very_complex"
    
    def _infer_manufacturing_type(self) -> Dict[str, Any]:
        """Priority-ordered rule engine. Returns first matching rule.
        
        Rules: Sheet Metal, Casting, CNC Turning, CNC Multi-Axis, CNC 3-Axis, Manual.
        
        Returns:
            dict with keys: suggested_process, rule_matched, confidence
        """
        topology = self.result.get("topology", {})
        surface_counts = self.result.get("surface_classification", {}).get("surface_type_counts", {})
        bbox = self.result.get("global_properties", {}).get("bounding_box", {})
        holes_data = self.result.get("features", {}).get("holes", {})
        fillets_data = self.result.get("features", {}).get("fillets", {})
        
        total_faces = topology.get("faces", 0)
        aspect_ratio = bbox.get("aspect_ratio", 1.0)
        hole_count = holes_data.get("total_hole_count", 0)
        fillet_count = fillets_data.get("total_fillet_count", 0)
        
        freeform_count = (
            surface_counts.get("bspline", 0) +
            surface_counts.get("bezier", 0)
        )
        
        # RULE 1: Sheet Metal
        if (total_faces < 50 and
            aspect_ratio > 5.0 and
            freeform_count == 0 and
            surface_counts.get("cylinder", 0) < 5):
            return {
                "suggested_process": "Sheet Metal Fabrication",
                "rule_matched": "RULE_1_SHEET_METAL",
                "confidence": "high"
            }
        
        # RULE 2: Casting / Forging
        if (freeform_count > 30 and
            fillet_count > 20 and
            surface_counts.get("plane", 0) < (total_faces * 0.25) and
            hole_count < 15):
            return {
                "suggested_process": "Casting / Forging",
                "rule_matched": "RULE_2_CASTING",
                "confidence": "high"
            }
        
        # RULE 3: CNC Turning / Lathe
        if (surface_counts.get("cylinder", 0) > (total_faces * 0.40) and
            aspect_ratio > 2.5 and
            surface_counts.get("plane", 0) < 10):
            return {
                "suggested_process": "CNC Turning (Lathe)",
                "rule_matched": "RULE_3_CNC_TURNING",
                "confidence": "high"
            }
        
        # RULE 4: CNC Machining (Multi-Axis)
        if ((freeform_count > (total_faces * 0.25) or
             fillets_data.get("unique_radii_count", 0) > 5 or
             hole_count > 30) and
            surface_counts.get("plane", 0) > 5):
            return {
                "suggested_process": "CNC Machining (Multi-Axis)",
                "rule_matched": "RULE_4_CNC_MULTIAXIS",
                "confidence": "high"
            }
        
        # RULE 5: CNC Machining (3-Axis) — default fallback
        if surface_counts.get("plane", 0) > 5:
            return {
                "suggested_process": "CNC Machining (3-Axis)",
                "rule_matched": "RULE_5_CNC_3AXIS",
                "confidence": "medium"
            }
        
        # RULE 6: Manual / Unknown
        return {
            "suggested_process": "Manual Review Required",
            "rule_matched": "RULE_6_MANUAL_REVIEW",
            "confidence": "low"
        }
    
    def _evaluate_manufacturability_flags(self, complexity_score: float) -> List[Dict[str, Any]]:
        """Evaluates all flag conditions independently.
        
        Args:
            complexity_score: Computed complexity score
        
        Returns:
            List of triggered flags (may be empty list)
        """
        flags = []
        
        topology = self.result.get("topology", {})
        geo = self.result.get("global_properties", {})
        bbox = geo.get("bounding_box", {})
        surface_data = self.result.get("surface_classification", {})
        surface_counts = surface_data.get("surface_type_counts", {})
        holes_data = self.result.get("features", {}).get("holes", {})
        fillets_data = self.result.get("features", {}).get("fillets", {})
        
        # Get thresholds from config
        high_aspect_ratio_threshold = self.config.get("flag_high_aspect_ratio_threshold", 8.0)
        large_volume_threshold = self.config.get("flag_large_volume_threshold", 500000)
        high_surface_area_threshold = self.config.get("flag_high_surface_area_threshold", 200000)
        high_face_count_threshold = self.config.get("flag_high_face_count_threshold", 400)
        high_hole_count_threshold = self.config.get("flag_high_hole_count_threshold", 30)
        many_hole_sizes_threshold = self.config.get("flag_many_hole_sizes_threshold", 4)
        many_fillet_radii_threshold = self.config.get("flag_many_fillet_radii_threshold", 3)
        
        # === GEOMETRY FLAGS ===
        
        # HIGH_ASPECT_RATIO
        aspect_ratio = bbox.get("aspect_ratio", 0)
        if aspect_ratio > high_aspect_ratio_threshold:
            flags.append({
                "code": "HIGH_ASPECT_RATIO",
                "severity": "warning",
                "message": f"High aspect ratio ({aspect_ratio:.2f}:1). "
                          f"Part may require special fixturing to prevent deflection.",
                "data": {"aspect_ratio": aspect_ratio}
            })
        
        # LARGE_VOLUME
        volume = geo.get("volume_mm3", 0)
        if volume > large_volume_threshold:
            flags.append({
                "code": "LARGE_VOLUME",
                "severity": "info",
                "message": f"Large part volume ({volume:,.0f} mm³). "
                          f"Consider material cost and raw stock availability.",
                "data": {"volume_mm3": volume}
            })
        
        # HIGH_SURFACE_AREA
        surface_area = geo.get("surface_area_mm2", 0)
        if surface_area > high_surface_area_threshold:
            flags.append({
                "code": "HIGH_SURFACE_AREA",
                "severity": "info",
                "message": f"Large surface area ({surface_area:,.0f} mm²). "
                          f"Finishing and coating operations will be significant.",
                "data": {"surface_area_mm2": surface_area}
            })
        
        # HIGH_FACE_COUNT
        face_count = topology.get("faces", 0)
        if face_count > high_face_count_threshold:
            flags.append({
                "code": "HIGH_FACE_COUNT",
                "severity": "warning",
                "message": f"High geometric complexity ({face_count} faces). "
                          f"CAM programming time will be significant.",
                "data": {"face_count": face_count}
            })
        
        # FREEFORM_SURFACES_PRESENT
        bspline_count = surface_counts.get("bspline", 0)
        bezier_count = surface_counts.get("bezier", 0)
        if (bspline_count + bezier_count) > 0:
            flags.append({
                "code": "FREEFORM_SURFACES_PRESENT",
                "severity": "info",
                "message": f"Freeform surfaces detected "
                          f"({bspline_count} B-Spline, {bezier_count} Bezier). "
                          f"Requires multi-axis CNC or casting process.",
                "data": {
                    "bspline_count": bspline_count,
                    "bezier_count": bezier_count
                }
            })
        
        # === HOLE FLAGS ===
        
        # HIGH_HOLE_COUNT
        hole_count = holes_data.get("total_hole_count", 0)
        if hole_count > high_hole_count_threshold:
            flags.append({
                "code": "HIGH_HOLE_COUNT",
                "severity": "warning",
                "message": f"High number of holes ({hole_count}). "
                          f"Significant drilling/boring cycle time.",
                "data": {"hole_count": hole_count}
            })
        
        # MANY_HOLE_SIZES
        hole_size_dist = holes_data.get("hole_size_distribution", {})
        unique_hole_sizes = len(hole_size_dist)
        if unique_hole_sizes > many_hole_sizes_threshold:
            flags.append({
                "code": "MANY_HOLE_SIZES",
                "severity": "warning",
                "message": f"Multiple hole diameters detected "
                          f"({unique_hole_sizes} unique sizes). "
                          f"Requires multiple tool changes — increases setup time.",
                "data": {
                    "unique_diameters": unique_hole_sizes,
                    "sizes_mm": list(hole_size_dist.keys())
                }
            })
        
        # NON_STANDARD_HOLES
        holes_list = holes_data.get("holes", [])
        non_standard_holes = [
            h["diameter_mm"]
            for h in holes_list
            if not h.get("is_standard_size", True)
        ]
        if non_standard_holes:
            flags.append({
                "code": "NON_STANDARD_HOLES",
                "severity": "warning",
                "message": "Non-standard hole diameter(s) detected. "
                          "Custom drill bits or reaming operations may be required.",
                "data": {
                    "non_standard_diameters": non_standard_holes
                }
            })
        
        # === FILLET FLAGS ===
        
        # TIGHT_TOLERANCE_FILLETS
        requires_tight_tol = fillets_data.get("requires_tight_tolerance", False)
        smallest_radius = fillets_data.get("smallest_radius")
        if requires_tight_tol and smallest_radius is not None:
            flags.append({
                "code": "TIGHT_TOLERANCE_FILLETS",
                "severity": "critical",
                "message": f"Tight tolerance fillet(s) detected "
                          f"(smallest radius: {smallest_radius}mm). "
                          f"Requires precision ball-end tooling and reduced feed rates.",
                "data": {"smallest_radius_mm": smallest_radius}
            })
        
        # MANY_FILLET_RADII
        unique_radii_count = fillets_data.get("unique_radii_count", 0)
        if unique_radii_count > many_fillet_radii_threshold:
            radius_dist = fillets_data.get("radius_distribution", {})
            flags.append({
                "code": "MANY_FILLET_RADII",
                "severity": "warning",
                "message": f"Multiple fillet radii detected "
                          f"({unique_radii_count} unique radii). "
                          f"Requires {unique_radii_count} different ball-end mill sizes.",
                "data": {
                    "unique_radii_count": unique_radii_count,
                    "radii_mm": list(radius_dist.keys())
                }
            })
        
        # === COMPLEXITY FLAGS ===
        
        # VERY_COMPLEX_PART
        if complexity_score >= 0.80:
            flags.append({
                "code": "VERY_COMPLEX_PART",
                "severity": "critical",
                "message": f"Very high complexity score ({complexity_score:.4f}). "
                          f"This part requires experienced machinist and careful process planning. "
                          f"Extended lead time recommended.",
                "data": {"complexity_score": complexity_score}
            })
        
        # MULTI_SOLID_ASSEMBLY
        solid_count = topology.get("solids", 0)
        if solid_count > 1:
            flags.append({
                "code": "MULTI_SOLID_ASSEMBLY",
                "severity": "info",
                "message": f"Multiple solid bodies detected ({solid_count} solids). "
                          f"This may be an assembly, not a single machined part. "
                          f"Verify file contains a single-part model.",
                "data": {"solid_count": solid_count}
            })
        
        # Log each flag at its severity level
        for flag in flags:
            severity = flag["severity"]
            if severity == "critical":
                logger.error(f"FLAG [{flag['code']}]: {flag['message']}")
            elif severity == "warning":
                logger.warning(f"FLAG [{flag['code']}]: {flag['message']}")
            else:  # info
                logger.info(f"FLAG [{flag['code']}]: {flag['message']}")
        
        return flags
    
    def _build_cost_driver_summary(
        self,
        complexity_score: float,
        flags: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Assembles the flat cost driver dict from existing pipeline data
        plus the newly computed complexity_score and flag counts.
        
        Args:
            complexity_score: Computed complexity score
            flags: List of triggered flags
        
        Returns:
            Cost driver summary dictionary
        """
        geo = self.result.get("global_properties", {})
        bbox = geo.get("bounding_box", {})
        topology = self.result.get("topology", {})
        surface_counts = self.result.get("surface_classification", {}).get("surface_type_counts", {})
        holes_data = self.result.get("features", {}).get("holes", {})
        fillets_data = self.result.get("features", {}).get("fillets", {})
        
        volume = geo.get("volume_mm3", 0)
        bbox_volume = bbox.get("length", 0) * bbox.get("width", 0) * bbox.get("height", 0)
        material_utilisation = round((volume / bbox_volume) * 100, 2) if bbox_volume > 0 else 0.0
        
        # Count flags by severity
        flag_count_critical = sum(1 for f in flags if f["severity"] == "critical")
        flag_count_warning = sum(1 for f in flags if f["severity"] == "warning")
        flag_count_info = sum(1 for f in flags if f["severity"] == "info")
        
        return {
            # Material cost drivers
            "volume_mm3": volume,
            "bounding_box_volume_mm3": round(bbox_volume, 4),
            "material_utilisation_pct": material_utilisation,
            
            # Machining time drivers
            "total_faces": topology.get("faces", 0),
            "planar_faces": surface_counts.get("plane", 0),
            "cylindrical_faces": surface_counts.get("cylinder", 0),
            "freeform_faces": surface_counts.get("bspline", 0) + surface_counts.get("bezier", 0),
            "surface_area_mm2": geo.get("surface_area_mm2", 0),
            
            # Drilling / boring drivers
            "total_holes": holes_data.get("total_hole_count", 0),
            "unique_hole_diameters": len(holes_data.get("hole_size_distribution", {})),
            "most_common_hole_dia_mm": holes_data.get("most_common_diameter"),
            "hole_size_distribution": holes_data.get("hole_size_distribution", {}),
            
            # Finishing / radius tooling drivers
            "total_fillet_faces": fillets_data.get("total_fillet_count", 0),
            "unique_fillet_radii": fillets_data.get("unique_radii_count", 0),
            "smallest_fillet_mm": fillets_data.get("smallest_radius"),
            "largest_fillet_mm": fillets_data.get("largest_radius"),
            "tight_tolerance_fillets": fillets_data.get("requires_tight_tolerance", False),
            
            # Risk / complexity drivers
            "complexity_score": complexity_score,
            "aspect_ratio": bbox.get("aspect_ratio"),
            "flag_count_critical": flag_count_critical,
            "flag_count_warning": flag_count_warning,
            "flag_count_info": flag_count_info
        }
    
    def _apply_config_overrides(self) -> None:
        """Allows config to override default weights and thresholds.
        All weights must still sum to 1.0 after override.
        """
        # Override weights
        if "weight_face_factor" in self.config:
            self.WEIGHT_FACE_FACTOR = self.config["weight_face_factor"]
        if "weight_hole_factor" in self.config:
            self.WEIGHT_HOLE_FACTOR = self.config["weight_hole_factor"]
        if "weight_fillet_factor" in self.config:
            self.WEIGHT_FILLET_FACTOR = self.config["weight_fillet_factor"]
        if "weight_curvature_factor" in self.config:
            self.WEIGHT_CURVATURE_FACTOR = self.config["weight_curvature_factor"]
        
        # Validate weights sum to 1.0
        weight_sum = (
            self.WEIGHT_FACE_FACTOR +
            self.WEIGHT_HOLE_FACTOR +
            self.WEIGHT_FILLET_FACTOR +
            self.WEIGHT_CURVATURE_FACTOR
        )
        
        if not math.isclose(weight_sum, 1.0, abs_tol=0.001):
            raise ValueError(
                f"Complexity weights must sum to 1.0, got {weight_sum:.4f}. "
                f"Check manufacturing_analysis config section."
            )
        
        # Override normalisation values
        if "face_count_max" in self.config:
            self.FACE_COUNT_MAX = self.config["face_count_max"]
        if "hole_count_max" in self.config:
            self.HOLE_COUNT_MAX = self.config["hole_count_max"]
        if "fillet_face_count_max" in self.config:
            self.FILLET_FACE_COUNT_MAX = self.config["fillet_face_count_max"]
        
        # Override band thresholds
        if "band_very_simple_max" in self.config:
            self.BAND_VERY_SIMPLE_MAX = self.config["band_very_simple_max"]
        if "band_simple_max" in self.config:
            self.BAND_SIMPLE_MAX = self.config["band_simple_max"]
        if "band_moderate_max" in self.config:
            self.BAND_MODERATE_MAX = self.config["band_moderate_max"]
        if "band_complex_max" in self.config:
            self.BAND_COMPLEX_MAX = self.config["band_complex_max"]
        
        logger.debug(f"Manufacturing analysis config applied: weights sum={weight_sum:.4f}")
    
    def __repr__(self) -> str:
        """String representation of the analyser."""
        return f"ManufacturingAnalyser()"
