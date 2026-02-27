"""Main entry point for 3D STEP Model Analysis System.

This script orchestrates the complete pipeline:
1. Load configuration
2. Parse STEP file
3. Extract topology
4. Compute geometric properties
5. Classify surface types
6. Detect hole features
7. Detect fillet features
8. Manufacturing analysis
9. Generate JSON output
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, Any, List

from utils.config_loader import ConfigLoader, ConfigurationError
from utils.logger import setup_logger
from utils.validators import ValidationError, ensure_output_directory
from step_parser import StepFileParser, StepParsingError
from topology_extractor import TopologyExtractor
from geometry_extractor import GeometryExtractor
from surface_classifier import SurfaceClassifier
from hole_detector import HoleDetector
from fillet_detector import FilletDetector
from manufacturing_analyser import ManufacturingAnalyser
# Add project root to sys.path to allow importing from api
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from api.services.response_builder import ResponseBuilder


def _validate_final_output(result: Dict[str, Any]) -> List[str]:
    """Validates assembled output for completeness and consistency.
    
    Args:
        result: Complete result dictionary
    
    Returns:
        List of validation error messages (empty if valid)
    """
    errors = []
    
    # Check required top-level keys
    required_keys = [
        "metadata", "topology", "global_properties",
        "surface_classification", "features",
        "manufacturing_analysis", "status", "processing_time_ms"
    ]
    for key in required_keys:
        if key not in result:
            errors.append(f"Missing required top-level key: '{key}'")
    
    # Face count consistency
    topo_faces = result.get("topology", {}).get("faces", 0)
    surf_faces = result.get("surface_classification", {}).get("total_faces_analysed", 0)
    if topo_faces != surf_faces:
        errors.append(f"Face count mismatch: topology={topo_faces}, surface_classification={surf_faces}")
    
    # Complexity score bounds
    mfg = result.get("manufacturing_analysis", {})
    score = mfg.get("complexity_score", -1)
    if not (0.0 <= score <= 1.0):
        errors.append(f"Complexity score out of bounds [0.0, 1.0]: {score}")
    
    # Volume sanity check
    volume = result.get("global_properties", {}).get("volume_mm3", 0)
    if volume <= 0:
        errors.append(f"Invalid volume: {volume} mm³")
    
    return errors


def _print_final_summary(
    step_file_path: Path,
    output_path: Path,
    result: Dict[str, Any],
    phase_timings: Dict[str, int],
    total_processing_time_ms: int
) -> None:
    """Prints comprehensive final summary to console.
    
    Args:
        step_file_path: Input STEP file path
        output_path: Output JSON file path
        result: Complete result dictionary
        phase_timings: Phase timing breakdown
        total_processing_time_ms: Total processing time
    """
    logger = setup_logger(__name__, level="INFO")
    
    geo = result.get("global_properties", {})
    bbox = geo.get("bounding_box", {})
    topo = result.get("topology", {})
    mfg = result.get("manufacturing_analysis", {})
    flags = mfg.get("manufacturability_flags", [])
    
    # Group flags by severity
    critical_flags = [f for f in flags if f["severity"] == "critical"]
    warning_flags = [f for f in flags if f["severity"] == "warning"]
    info_flags = [f for f in flags if f["severity"] == "info"]
    
    logger.info("=" * 80)
    logger.info("3D STEP Model Analysis System - COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Input:  {step_file_path.name} ({result['metadata']['file_size_bytes']:,} bytes)")
    logger.info(f"Output: {output_path}")
    logger.info("-" * 80)
    logger.info("ANALYSIS SUMMARY")
    logger.info("-" * 80)
    logger.info(f"  Geometry:     {geo['volume_mm3']:,.0f} mm³ volume | {geo['surface_area_mm2']:,.0f} mm² surface area")
    logger.info(f"  Bounding Box: {bbox['length']:.1f} × {bbox['width']:.1f} × {bbox['height']:.1f} mm | Aspect Ratio: {bbox['aspect_ratio']:.2f}")
    
    holes_data = result.get("features", {}).get("holes", {})
    fillets_data = result.get("features", {}).get("fillets", {})
    logger.info(f"  Topology:     {topo['faces']} faces | {topo['edges']} edges | {holes_data['total_hole_count']} holes | {fillets_data['total_fillet_count']} fillet faces")
    
    mfg_type = mfg.get("manufacturing_type", {})
    logger.info(f"  Complexity:   {mfg['complexity_score']:.4f} ({mfg['complexity_band']}) → {mfg_type['suggested_process']} [{mfg_type['confidence'].upper()} confidence]")
    
    # Print flags grouped by severity
    if flags:
        logger.info("-" * 80)
        logger.info(f"MANUFACTURABILITY FLAGS ({len(flags)} total)")
        
        if critical_flags:
            for flag in critical_flags:
                logger.info(f"  [CRITICAL] {flag['code']}: {flag['message']}")
        
        if warning_flags:
            for flag in warning_flags:
                logger.info(f"  [WARNING]  {flag['code']}: {flag['message']}")
        
        if info_flags:
            for flag in info_flags:
                logger.info(f"  [INFO]     {flag['code']}: {flag['message']}")
    
    # Print phase timings
    logger.info("-" * 80)
    logger.info("PHASE TIMINGS")
    logger.info(f"  Phase 1 (Parsing):                 {phase_timings.get('phase_1_parsing_ms', 0):>5}ms")
    logger.info(f"  Phase 2 (Topology):                {phase_timings.get('phase_2_topology_ms', 0):>5}ms")
    logger.info(f"  Phase 3 (Geometry):                {phase_timings.get('phase_3_geometry_ms', 0):>5}ms")
    logger.info(f"  Phase 4 (Surface Classification):  {phase_timings.get('phase_4_surface_classification_ms', 0):>5}ms")
    logger.info(f"  Phase 5 (Hole Detection):          {phase_timings.get('phase_5_hole_detection_ms', 0):>5}ms")
    logger.info(f"  Phase 6 (Fillet Detection):        {phase_timings.get('phase_6_fillet_detection_ms', 0):>5}ms")
    logger.info(f"  Phase 7 (Manufacturing Analysis):  {phase_timings.get('phase_7_manufacturing_analysis_ms', 0):>5}ms")
    logger.info(f"  Total:                             {total_processing_time_ms:>5}ms")
    logger.info("=" * 80)


def run_pipeline(file_path: str, config: Any = None) -> Dict[str, Any]:
    """Run the complete 7-phase 3D STEP analysis pipeline.
    
    This function is the core pipeline logic extracted for programmatic invocation
    (e.g., from FastAPI). It runs all 7 phases and returns the complete result dict.
    
    Args:
        file_path: Absolute path to the STEP file on disk
        config: Optional ConfigLoader instance. If None, loads default config.
    
    Returns:
        Complete result dictionary with all pipeline phases populated
        
    Raises:
        ValidationError: If file validation fails
        StepParsingError: If STEP parsing fails
        Exception: Any other pipeline error
    """
    from pathlib import Path
    
    overall_start_time = time.time()
    phase_timings = {}
    
    # Load config if not provided
    if config is None:
        project_root = Path(__file__).resolve().parent.parent
        config_path = project_root / "config" / "default_config.yaml"
        config = ConfigLoader(str(config_path))
    
    # Get logger (use existing or create new)
    logger = setup_logger(
        __name__,
        level=config.get_log_level() if hasattr(config, 'get_log_level') else "INFO"
    )
    
    try:
        # Phase 1: Parse STEP file
        phase1_start = time.time()
        parser = StepFileParser(str(file_path))
        shape = parser.parse()
        file_info = parser.get_file_info()
        phase_timings['phase_1_parsing_ms'] = int((time.time() - phase1_start) * 1000)
        
        # Phase 2: Extract topology
        phase2_start = time.time()
        extractor = TopologyExtractor(shape, file_info=file_info)
        topology_data = extractor.extract_topology()
        phase_timings['phase_2_topology_ms'] = int((time.time() - phase2_start) * 1000)
        
        # Phase 3: Compute geometric properties
        phase3_start = time.time()
        geometry_extractor = GeometryExtractor(shape)
        geometry_data = geometry_extractor.extract_properties()
        phase_timings['phase_3_geometry_ms'] = int((time.time() - phase3_start) * 1000)
        
        # Phase 4: Classify surfaces
        phase4_start = time.time()
        surface_classifier = SurfaceClassifier(shape)
        surface_data = surface_classifier.classify_all_faces()
        phase_timings['phase_4_surface_classification_ms'] = int((time.time() - phase4_start) * 1000)
        
        # Phase 5: Detect holes
        phase5_start = time.time()
        hole_config = config.get('hole_detection', {}) if hasattr(config, 'get') else {}
        hole_detector = HoleDetector(
            classified_faces=surface_data['classified_faces'],
            bounding_box=geometry_data['bounding_box'],
            config=hole_config
        )
        holes_data = hole_detector.detect_holes()
        phase_timings['phase_5_hole_detection_ms'] = int((time.time() - phase5_start) * 1000)
        
        # Phase 6: Detect fillets
        phase6_start = time.time()
        fillet_config = config.get('fillet_detection', {}) if hasattr(config, 'get') else {}
        fillet_detector = FilletDetector(
            shape=shape,
            classified_faces=surface_data['classified_faces'],
            config=fillet_config
        )
        fillets_data = fillet_detector.detect_fillets()
        phase_timings['phase_6_fillet_detection_ms'] = int((time.time() - phase6_start) * 1000)
        
        # Phase 7: Manufacturing Analysis
        phase7_start = time.time()
        mfg_config = config.get('manufacturing_analysis', {}) if hasattr(config, 'get') else {}
        manufacturing_analyser = ManufacturingAnalyser(
            pipeline_result={
                'metadata': topology_data['metadata'],
                'topology': topology_data['topology'],
                'global_properties': geometry_data,
                'surface_classification': surface_data,
                'features': {
                    'holes': holes_data,
                    'fillets': fillets_data
                }
            },
            config=mfg_config
        )
        manufacturing_analysis = manufacturing_analyser.analyse()
        phase_timings['phase_7_manufacturing_analysis_ms'] = int((time.time() - phase7_start) * 1000)
        
        # Calculate total processing time
        overall_end_time = time.time()
        total_processing_time_ms = int((overall_end_time - overall_start_time) * 1000)
        
        # Enhance metadata
        enhanced_metadata = {
            **topology_data['metadata'],
            'system_version': config.get('output.system_version', '1.0.0') if hasattr(config, 'get') else '1.0.0',
            'file_size_bytes': os.path.getsize(file_path),
            'units': 'mm'
        }
        
        # Build complete result dictionary
        result = {
            'metadata': enhanced_metadata,
            'topology': topology_data['topology'],
            'global_properties': geometry_data,
            'surface_classification': surface_data,
            'features': {
                'holes': holes_data,
                'fillets': fillets_data
            },
            'manufacturing_analysis': manufacturing_analysis,
            'status': 'success',
            'error': None,
            'processing_time_ms': total_processing_time_ms,
            'phase_timings': phase_timings
        }
        
        return result
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        # Return error result instead of raising
        return {
            'metadata': {},
            'topology': {},
            'global_properties': {},
            'surface_classification': {},
            'features': {},
            'manufacturing_analysis': {},
            'status': 'error',
            'error': {
                'type': type(e).__name__,
                'message': str(e)
            },
            'processing_time_ms': int((time.time() - overall_start_time) * 1000),
            'phase_timings': phase_timings
        }


def main() -> int:
    """CLI entry point for 3D STEP Model Analysis System.
    
    Preserves existing command-line behavior: loads config, runs pipeline,
    writes output to file, prints summary.
    
    Returns:
        Exit code: 0 (success), 1 (parsing error), 2 (config error), 3 (validation error)
    """
    # Initialize logger
    logger = setup_logger(__name__, level="INFO")
    
    try:
        # Load configuration
        logger.info("=" * 80)
        logger.info("3D STEP Model Analysis System - Starting")
        logger.info("=" * 80)
        
        try:
            # Resolve project root (parent of src directory)
            project_root = Path(__file__).resolve().parent.parent
            config_path = project_root / "config" / "default_config.yaml"
            
            config = ConfigLoader(str(config_path))
            logger.info(f"Configuration loaded from: {config.config_path}")
        except ConfigurationError as e:
            logger.error(f"Configuration error: {e}")
            return 2
        
        # Reconfigure logger with settings from config
        logger = setup_logger(
            __name__,
            level=config.get_log_level(),
            log_format=config.get_log_format(),
            log_file=config.get('logging.file'),
            console=config.get('logging.console', True)
        )
        
        # Get file paths from config
        step_file_path = config.get_step_file_path()
        output_path = config.get_output_path()
        
        logger.info(f"Input STEP file: {step_file_path}")
        logger.info(f"Output JSON file: {output_path}")
        
        # Run the pipeline
        result = run_pipeline(str(step_file_path), config)
        
        # Check for errors
        if result['status'] == 'error':
            error_info = result.get('error', {})
            logger.error(f"Pipeline error: {error_info.get('type')}: {error_info.get('message')}")
            return 1
        
        # Validate output
        validation_errors = _validate_final_output(result)
        if validation_errors:
            logger.warning(f"Output validation found {len(validation_errors)} issue(s):")
            for error in validation_errors:
                logger.warning(f"  - {error}")
            result['status'] = 'partial_success'
        
        # Optionally strip classified_faces to reduce file size
        if not config.get('output.include_classified_faces', True):
            if 'classified_faces' in result.get('surface_classification', {}):
                del result['surface_classification']['classified_faces']
                logger.info("Stripped classified_faces from output (config: include_classified_faces=false)")
        
        # Save output
        logger.info("-" * 80)
        logger.info("Saving Results")
        logger.info("-" * 80)
        
        ensure_output_directory(output_path)
        
        indent = config.get('output.indent_json', 2)
        with open(output_path, 'w') as f:
            json.dump(result, f, indent=indent)
        
        logger.info(f"✓ Results saved to: {output_path}")
        
        # Save structured estimation data
        try:
            logger.info("Generating structured estimation data...")
            from datetime import datetime, timezone
            
            # Build clean API-style response
            # Note: file_url is not truly applicable in CLI, but we use file path
            estimation_data = ResponseBuilder.build(
                full_result=result,
                job_id=result.get("job_id", "cli-job"),
                file_url=str(step_file_path),
                started_at=datetime.now(timezone.utc) # Approximate
            )
            
            estimation_filename = config.get("output.estimation_filename", "estimation_data.json")
            estimation_path = Path(output_path).parent / estimation_filename
            
            with open(estimation_path, "w") as f:
                json.dump(estimation_data, f, indent=indent)
            
            logger.info(f"✓ Structured estimation data saved to: {estimation_path}")
        except Exception as est_err:
            logger.warning(f"Failed to generate structured estimation data: {est_err}")
        
        # Print final summary
        _print_final_summary(
            step_file_path=step_file_path,
            output_path=output_path,
            result=result,
            phase_timings=result.get('phase_timings', {}),
            total_processing_time_ms=result['processing_time_ms']
        )
        
        return 0
    
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
