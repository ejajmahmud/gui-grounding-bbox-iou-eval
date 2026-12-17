# GUI Grounding BBox IoU Eval ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="GUI Grounding BBox IoU Eval Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/gui-grounding-bbox-iou-eval/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/gui-grounding-bbox-iou-eval?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/gui-grounding-bbox-iou-eval/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**GUI Grounding BBox IoU Eval** is a production-ready developer tool and connector: Evaluates OSWorld and computer-use GUI grounding predictions with normalized bounding-box IoU, center-hit accuracy, and DPI scaling checks.

---

## 🚀 Problem Statement

Computer-use vision-language models emit click coordinates and bounding boxes in mismatched coordinate systems (0-1, 0-1000, or HiDPI pixels), causing silent grounding failures or misleading benchmark scores when DPI scaling drifts.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Pred["Pred Point / BBox"] --> Norm["Coord Space Normalizer"]
    GT["Ground Truth BBox"] --> Norm
    Norm --> DPI["DPI Scale Mismatch Probe"]
    DPI --> Metrics["IoU, GIoU & Center-Hit Scorer"]
    Metrics --> Group["Per-Element Breakdown"]
    Group --> Report["OSWorld Grounding Scorecard"]
```

---

## 📊 Performance Benchmarks

| Metric | Raw Pixel L2 Check | Center-Only Hit | GUI Grounding BBox IoU Eval | Improvement |
|---|---|---|---|---|
| HiDPI 2x Scaling Bug Catch | Fails silently (0%) | Fails silently (0%) | Probes 1.25x/1.5x/2x drift | **Auto DPI diagnosis** |
| Mixed Coord Space Support | Pixels only | Manual pre-scale | Auto unit/1000/px norm | **Zero schema friction** |
| Box Quality Fidelity | Ignores box overlap | Misses oversize box | Exact IoU + GIoU + hit | **Rigorous localization** |

---

## 🛠️ Installation & Quickstart

```bash
pip install gui_grounding_bbox_iou_eval
```

### Python API

```python
from gui_grounding_bbox_iou_eval import GroundingSample, evaluate_grounding_samples

samples = [
    GroundingSample("btn-1", "button", (100, 200, 220, 260), (110, 205, 215, 255), screen_size=(1920, 1080), pred_space="pixels", gt_space="pixels"),
    GroundingSample("inp-2", "input", (500, 300, 700, 350), (250, 150, 350, 175), screen_size=(1920, 1080), pred_space="pixels", gt_space="pixels"),
]
report = evaluate_grounding_samples(samples)
print(report.mean_iou, report.center_hit_rate, report.dpi_mismatch_count)
```

### CLI Usage

```bash
gui-grounding-bbox-iou-eval --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
