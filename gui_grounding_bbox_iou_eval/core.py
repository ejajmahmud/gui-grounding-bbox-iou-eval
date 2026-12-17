"""Core coordinate normalizer, IoU/GIoU scorer, and HiDPI drift detector."""
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


BBox = Tuple[float, float, float, float]
COMMON_DPI_SCALES: Tuple[float, ...] = (1.25, 1.5, 1.75, 2.0, 2.5, 3.0)


class GroundingEvalError(ValueError):
    """Raised when bounding boxes, screen dimensions, or coordinate spaces are invalid."""


@dataclass(frozen=True)
class GroundingSample:
    """Single GUI grounding evaluation item comparing predicted vs ground-truth box/point."""

    sample_id: str
    element_type: str
    gt_bbox: BBox
    pred_bbox: Optional[BBox] = None
    pred_point: Optional[Tuple[float, float]] = None
    screen_size: Tuple[int, int] = (1920, 1080)
    gt_space: str = "pixels"      # "unit" [0,1], "qwen1000" [0,1000], "pixels"
    pred_space: str = "pixels"    # "unit" [0,1], "qwen1000" [0,1000], "pixels"


@dataclass(frozen=True)
class SampleEvalResult:
    """Detailed geometric evaluation for one GUI grounding prediction."""

    sample_id: str
    element_type: str
    iou: float
    giou: float
    center_hit: bool
    center_l1_distance: float
    suspected_dpi_scale: Optional[float]
    dpi_corrected_iou: Optional[float]

    def to_dict(self) -> Dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "element_type": self.element_type,
            "iou": self.iou,
            "giou": self.giou,
            "center_hit": self.center_hit,
            "center_l1_distance": self.center_l1_distance,
            "suspected_dpi_scale": self.suspected_dpi_scale,
            "dpi_corrected_iou": self.dpi_corrected_iou,
        }


@dataclass(frozen=True)
class GroundingEvalReport:
    """Aggregate OSWorld/computer-use grounding benchmark scorecard."""

    total_samples: int
    mean_iou: float
    mean_giou: float
    center_hit_rate: float
    pass_at_iou_50: float
    dpi_mismatch_count: int
    by_element_type: Dict[str, Dict[str, float]]
    results: Tuple[SampleEvalResult, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_samples": self.total_samples,
            "mean_iou": self.mean_iou,
            "mean_giou": self.mean_giou,
            "center_hit_rate": self.center_hit_rate,
            "pass_at_iou_50": self.pass_at_iou_50,
            "dpi_mismatch_count": self.dpi_mismatch_count,
            "by_element_type": self.by_element_type,
            "results": [r.to_dict() for r in self.results],
        }


def _validate_screen(screen_size: Tuple[int, int]) -> Tuple[int, int]:
    w, h = screen_size
    if w <= 0 or h <= 0:
        raise GroundingEvalError(f"screen_size dimensions must be positive, got {screen_size}")
    return w, h


def normalize_bbox(
    bbox: BBox,
    space: str,
    screen_size: Tuple[int, int],
) -> BBox:
    """Normalize a bounding box (x1, y1, x2, y2) into [0.0, 1.0] unit coordinates."""
    if len(bbox) != 4:
        raise GroundingEvalError(f"BBox must have 4 elements, got {bbox}")
    x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if x2 < x1 or y2 < y1:
        raise GroundingEvalError(f"Invalid bbox ordering (x2<x1 or y2<y1): {bbox}")

    w, h = _validate_screen(screen_size)
    if space == "unit":
        return (x1, y1, x2, y2)
    if space == "qwen1000":
        return (x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0)
    if space == "pixels":
        return (x1 / w, y1 / h, x2 / w, y2 / h)
    raise GroundingEvalError(f"Unsupported coordinate space: {space}")


def _normalize_point(
    pt: Tuple[float, float],
    space: str,
    screen_size: Tuple[int, int],
) -> Tuple[float, float]:
    w, h = _validate_screen(screen_size)
    x, y = float(pt[0]), float(pt[1])
    if space == "unit":
        return (x, y)
    if space == "qwen1000":
        return (x / 1000.0, y / 1000.0)
    if space == "pixels":
        return (x / w, y / h)
    raise GroundingEvalError(f"Unsupported coordinate space: {space}")


def _area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def compute_iou(a: BBox, b: BBox) -> float:
    """Compute Intersection-over-Union in [0.0, 1.0] for two normalized bboxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = _area(a) + _area(b) - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def compute_giou(a: BBox, b: BBox) -> float:
    """Compute Generalized IoU in [-1.0, 1.0] for two normalized bboxes."""
    iou = compute_iou(a, b)
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = _area(a) + _area(b) - inter

    cx1 = min(a[0], b[0])
    cy1 = min(a[1], b[1])
    cx2 = max(a[2], b[2])
    cy2 = max(a[3], b[3])
    enclosing = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    if enclosing <= 0.0:
        return iou
    return iou - ((enclosing - union) / enclosing)


def _center(b: BBox) -> Tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def _point_in_box(pt: Tuple[float, float], b: BBox) -> bool:
    return (b[0] <= pt[0] <= b[2]) and (b[1] <= pt[1] <= b[3])


def _scale_box(b: BBox, factor: float) -> BBox:
    return (b[0] * factor, b[1] * factor, b[2] * factor, b[3] * factor)


def _probe_dpi_mismatch(gt_norm: BBox, pred_norm: BBox, base_iou: float) -> Tuple[Optional[float], Optional[float]]:
    """Probe whether scaling predicted coordinates by a standard HiDPI factor fixes localization."""
    if base_iou >= 0.5:
        return None, None
    best_scale: Optional[float] = None
    best_iou = base_iou
    for scale in COMMON_DPI_SCALES:
        for candidate_factor in (scale, 1.0 / scale):
            cand_box = _scale_box(pred_norm, candidate_factor)
            cand_iou = compute_iou(gt_norm, cand_box)
            if cand_iou >= 0.5 and cand_iou > best_iou + 0.25:
                best_iou = cand_iou
                best_scale = round(candidate_factor, 4)
    if best_scale is None:
        return None, None
    return best_scale, round(best_iou, 4)


def evaluate_grounding_samples(
    samples: Sequence[GroundingSample],
    iou_pass_threshold: float = 0.5,
) -> GroundingEvalReport:
    """Evaluate a batch of GUI grounding samples for IoU, GIoU, center-hit, and DPI drift."""
    if not samples:
        raise GroundingEvalError("At least one GroundingSample is required")
    if not (0.0 <= iou_pass_threshold <= 1.0):
        raise GroundingEvalError("iou_pass_threshold must be in [0.0, 1.0]")

    results: List[SampleEvalResult] = []
    by_type_acc: Dict[str, List[SampleEvalResult]] = {}
    dpi_mismatches = 0

    for s in samples:
        if s.pred_bbox is None and s.pred_point is None:
            raise GroundingEvalError(f"Sample '{s.sample_id}' must supply pred_bbox or pred_point")
        gt_norm = normalize_bbox(s.gt_bbox, s.gt_space, s.screen_size)
        gt_cx, gt_cy = _center(gt_norm)

        if s.pred_bbox is not None:
            pred_norm = normalize_bbox(s.pred_bbox, s.pred_space, s.screen_size)
            pred_pt = _center(pred_norm)
            iou = compute_iou(gt_norm, pred_norm)
            giou = compute_giou(gt_norm, pred_norm)
            dpi_scale, dpi_iou = _probe_dpi_mismatch(gt_norm, pred_norm, iou)
            if dpi_scale is not None:
                dpi_mismatches += 1
        else:
            assert s.pred_point is not None
            pred_pt = _normalize_point(s.pred_point, s.pred_space, s.screen_size)
            hit = _point_in_box(pred_pt, gt_norm)
            iou = 1.0 if hit else 0.0
            giou = iou
            dpi_scale, dpi_iou = None, None
            if not hit:
                for scale in COMMON_DPI_SCALES:
                    for factor in (scale, 1.0 / scale):
                        scaled_pt = (pred_pt[0] * factor, pred_pt[1] * factor)
                        if _point_in_box(scaled_pt, gt_norm):
                            dpi_scale = round(factor, 4)
                            dpi_iou = 1.0
                            dpi_mismatches += 1
                            break
                    if dpi_scale is not None:
                        break

        center_hit = _point_in_box(pred_pt, gt_norm)
        l1_dist = abs(pred_pt[0] - gt_cx) + abs(pred_pt[1] - gt_cy)
        res = SampleEvalResult(
            sample_id=s.sample_id,
            element_type=s.element_type,
            iou=round(iou, 4),
            giou=round(giou, 4),
            center_hit=center_hit,
            center_l1_distance=round(l1_dist, 4),
            suspected_dpi_scale=dpi_scale,
            dpi_corrected_iou=dpi_iou,
        )
        results.append(res)
        by_type_acc.setdefault(s.element_type, []).append(res)

    n = len(results)
    mean_iou = round(sum(r.iou for r in results) / n, 4)
    mean_giou = round(sum(r.giou for r in results) / n, 4)
    center_hit_rate = round(sum(1 for r in results if r.center_hit) / n, 4)
    pass_50 = round(sum(1 for r in results if r.iou >= iou_pass_threshold) / n, 4)

    by_type: Dict[str, Dict[str, float]] = {}
    for etype, items in sorted(by_type_acc.items()):
        m = len(items)
        by_type[etype] = {
            "count": float(m),
            "mean_iou": round(sum(r.iou for r in items) / m, 4),
            "center_hit_rate": round(sum(1 for r in items if r.center_hit) / m, 4),
        }

    return GroundingEvalReport(
        total_samples=n,
        mean_iou=mean_iou,
        mean_giou=mean_giou,
        center_hit_rate=center_hit_rate,
        pass_at_iou_50=pass_50,
        dpi_mismatch_count=dpi_mismatches,
        by_element_type=by_type,
        results=tuple(results),
    )
