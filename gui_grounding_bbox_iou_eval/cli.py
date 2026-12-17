"""CLI entrypoint for gui-grounding-bbox-iou-eval."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import GroundingEvalError, GroundingSample, evaluate_grounding_samples


def _demo_samples() -> List[Dict[str, Any]]:
    return [
        {
            "sample_id": "osw-save-btn",
            "element_type": "button",
            "gt_bbox": [800, 900, 920, 950],
            "pred_bbox": [805, 902, 918, 948],
            "screen_size": [1920, 1080],
            "gt_space": "pixels",
            "pred_space": "pixels",
        },
        {
            "sample_id": "osw-retina-input",
            "element_type": "input",
            "gt_bbox": [400, 200, 800, 260],
            "pred_bbox": [200, 100, 400, 130],
            "screen_size": [1920, 1080],
            "gt_space": "pixels",
            "pred_space": "pixels",
        },
        {
            "sample_id": "osw-qwen-icon",
            "element_type": "icon",
            "gt_bbox": [0.1, 0.2, 0.15, 0.25],
            "pred_point": [125, 225],
            "screen_size": [1920, 1080],
            "gt_space": "unit",
            "pred_space": "qwen1000",
        },
    ]


def _to_samples(items: List[Dict[str, Any]]) -> List[GroundingSample]:
    samples: List[GroundingSample] = []
    for item in items:
        gt = tuple(float(x) for x in item["gt_bbox"])
        pb = tuple(float(x) for x in item["pred_bbox"]) if item.get("pred_bbox") is not None else None
        pp = tuple(float(x) for x in item["pred_point"]) if item.get("pred_point") is not None else None
        sc = tuple(int(x) for x in item.get("screen_size", [1920, 1080]))
        samples.append(
            GroundingSample(
                sample_id=str(item["sample_id"]),
                element_type=str(item.get("element_type", "widget")),
                gt_bbox=gt,  # type: ignore[arg-type]
                pred_bbox=pb,  # type: ignore[arg-type]
                pred_point=pp,  # type: ignore[arg-type]
                screen_size=sc,  # type: ignore[arg-type]
                gt_space=str(item.get("gt_space", "pixels")),
                pred_space=str(item.get("pred_space", "pixels")),
            )
        )
    return samples


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gui-grounding-bbox-iou-eval",
        description="Evaluate GUI grounding predictions with normalized IoU, center-hit, and DPI checks.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in OSWorld grounding eval demo")
    parser.add_argument("--input", type=str, help="Path to JSON file containing grounding samples")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="Pass@IoU threshold [0-1]")
    args = parser.parse_args(argv)

    try:
        if args.demo:
            raw = _demo_samples()
        elif args.input:
            raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        else:
            parser.error("Provide --input <samples.json> or --demo")
            return 2
        if not isinstance(raw, list):
            raise GroundingEvalError("Input JSON must be a list of grounding samples")
        report = evaluate_grounding_samples(_to_samples(raw), iou_pass_threshold=args.iou_threshold)
    except (OSError, KeyError, TypeError, ValueError, GroundingEvalError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
