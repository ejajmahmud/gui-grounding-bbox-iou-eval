"""GUI Grounding BBox IoU Eval: evaluates computer-use GUI localization and DPI drift."""
from .core import (
    COMMON_DPI_SCALES,
    GroundingEvalError,
    GroundingEvalReport,
    GroundingSample,
    SampleEvalResult,
    compute_giou,
    compute_iou,
    evaluate_grounding_samples,
    normalize_bbox,
)

__version__ = "0.1.0"
__all__ = [
    "COMMON_DPI_SCALES",
    "GroundingEvalError",
    "GroundingEvalReport",
    "GroundingSample",
    "SampleEvalResult",
    "compute_giou",
    "compute_iou",
    "evaluate_grounding_samples",
    "normalize_bbox",
]
