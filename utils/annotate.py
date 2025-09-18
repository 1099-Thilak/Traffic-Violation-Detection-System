from typing import Dict, List, Tuple

import cv2
import numpy as np

from detectors.violation_detector import Detection, ViolationEvent


COLORS = {
	"car": (0, 165, 255),
	"motorcycle": (255, 140, 0),
	"bus": (0, 255, 0),
	"truck": (0, 255, 255),
	"person": (255, 0, 0),
	"traffic light": (0, 0, 255),
	"default": (200, 200, 200),
	"violation": (0, 0, 255),
}


def draw_detections(img: np.ndarray, detections: List[Detection], violations: List[ViolationEvent]) -> np.ndarray:
	canvas = img.copy()
	for d in detections:
		color = COLORS.get(d.cls, COLORS["default"])
		x1, y1, x2, y2 = d.bbox
		cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
		label = f"{d.cls} {d.score:.2f}"
		cv2.putText(canvas, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

	for v in violations:
		x1, y1, x2, y2 = v.bbox
		cv2.rectangle(canvas, (x1, y1), (x2, y2), COLORS["violation"], 2)
		cv2.putText(canvas, v.type, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["violation"], 2, cv2.LINE_AA)
	return canvas


def put_metrics_panel(img: np.ndarray, metrics: Dict[str, float], label: str) -> np.ndarray:
	canvas = img.copy()
	overlay = canvas.copy()
	panel_w = 260
	panel_h = 110
	cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (30, 30, 30), -1)
	alpha = 0.5
	canvas = cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0)

	cv2.putText(canvas, f"Pollution: {label}", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
	cv2.putText(canvas, f"Brightness: {metrics['brightness']:.2f}", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
	cv2.putText(canvas, f"Contrast: {metrics['contrast']:.2f}", (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
	cv2.putText(canvas, f"Radiance: {metrics['radiance']:.4f}", (10, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
	return canvas
