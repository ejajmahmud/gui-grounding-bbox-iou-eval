"""Unit tests for gui-grounding-bbox-iou-eval."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from gui_grounding_bbox_iou_eval import (
    GroundingEvalError,
    GroundingSample,
    compute_giou,
    compute_iou,
    evaluate_grounding_samples,
    normalize_bbox,
)
from gui_grounding_bbox_iou_eval.cli import main as cli_main


class TestGuiGroundingBboxIouEval(unittest.TestCase):
    def test_iou_and_giou_exact_and_disjoint(self) -> None:
        a = (0.1, 0.1, 0.3, 0.3)
        self.assertAlmostEqual(compute_iou(a, a), 1.0)
        self.assertAlmostEqual(compute_giou(a, a), 1.0)
        b = (0.6, 0.6, 0.8, 0.8)
        self.assertAlmostEqual(compute_iou(a, b), 0.0)
        self.assertLess(compute_giou(a, b), 0.0)

    def test_mixed_coordinate_spaces_normalize_equivalently(self) -> None:
        unit = normalize_bbox((0.1, 0.2, 0.3, 0.4), "unit", (1000, 1000))
        qwen = normalize_bbox((100, 200, 300, 400), "qwen1000", (1920, 1080))
        px = normalize_bbox((192, 216, 576, 432), "pixels", (1920, 1080))
        self.assertEqual(unit, qwen)
        for u, p in zip(unit, px):
            self.assertAlmostEqual(u, p, places=5)

    def test_detects_2x_retina_dpi_mismatch(self) -> None:
        sample = GroundingSample(
            sample_id="s1",
            element_type="button",
            gt_bbox=(400, 200, 600, 280),
            pred_bbox=(200, 100, 300, 140),
            screen_size=(1920, 1080),
        )
        rep = evaluate_grounding_samples([sample])
        self.assertEqual(rep.dpi_mismatch_count, 1)
        self.assertEqual(rep.results[0].suspected_dpi_scale, 2.0)
        self.assertAlmostEqual(rep.results[0].dpi_corrected_iou or 0.0, 1.0)

    def test_point_prediction_hit_rate(self) -> None:
        sample = GroundingSample(
            sample_id="pt1",
            element_type="icon",
            gt_bbox=(0.2, 0.2, 0.4, 0.4),
            pred_point=(300, 300),
            gt_space="unit",
            pred_space="qwen1000",
        )
        rep = evaluate_grounding_samples([sample])
        self.assertTrue(rep.results[0].center_hit)
        self.assertEqual(rep.center_hit_rate, 1.0)

    def test_invalid_bbox_and_missing_prediction_raise(self) -> None:
        with self.assertRaises(GroundingEvalError):
            normalize_bbox((0.5, 0.2, 0.1, 0.4), "unit", (100, 100))
        with self.assertRaises(GroundingEvalError):
            evaluate_grounding_samples([GroundingSample("bad", "button", (0, 0, 10, 10))])

    def test_cli_demo_and_input(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["total_samples"], 3)
        self.assertEqual(out["dpi_mismatch_count"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "samples.json"
            p.write_text(
                json.dumps([{"sample_id": "x1", "gt_bbox": [0, 0, 100, 100], "pred_bbox": [0, 0, 100, 100]}]),
                encoding="utf-8",
            )
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            self.assertAlmostEqual(json.loads(buf2.getvalue())["mean_iou"], 1.0)
