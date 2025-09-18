from typing import Dict, Optional, Tuple

import cv2
import numpy as np


def _safe_crop(img: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
	x1, y1, x2, y2 = bbox
	h, w = img.shape[:2]
	x1 = max(0, min(w - 1, x1))
	y1 = max(0, min(h - 1, y1))
	x2 = max(0, min(w, x2))
	y2 = max(0, min(h, y2))
	crop = img[y1:y2, x1:x2]
	return crop if crop.size > 0 else img


def _estimate_exhaust_region(vehicle_bbox: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
	x1, y1, x2, y2 = vehicle_bbox
	w = x2 - x1
	h = y2 - y1
	# Rear-right third of the vehicle bbox as exhaust proxy
	return (x1 + int(0.6 * w), y1 + int(0.5 * h), int(0.35 * w), int(0.45 * h))


def compute_pollution_metrics(frame_bgr: np.ndarray, vehicle_bbox: Optional[Tuple[int, int, int, int]] = None) -> Dict[str, float]:
	roi = frame_bgr
	if vehicle_bbox is not None:
		x, y, w, h = vehicle_bbox[0], vehicle_bbox[1], vehicle_bbox[2] - vehicle_bbox[0], vehicle_bbox[3] - vehicle_bbox[1]
		# Convert to exhaust region within vehicle bbox
		exh_x, exh_y, exh_w, exh_h = _estimate_exhaust_region((vehicle_bbox[0], vehicle_bbox[1], vehicle_bbox[2], vehicle_bbox[3]))
		roi = _safe_crop(frame_bgr, (exh_x, exh_y, exh_x + exh_w, exh_y + exh_h))
	else:
		# Fallback: bottom-right quadrant
		h, w = frame_bgr.shape[:2]
		roi = frame_bgr[int(0.5 * h): h, int(0.5 * w): w]

	gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
	brightness = float(np.mean(gray))
	contrast = float(np.std(gray))
	radiance = float(np.sum(gray) / (255.0 * gray.size + 1e-6))
	return {"brightness": brightness, "contrast": contrast, "radiance": radiance}


def classify_pollution(metrics: Dict[str, float]) -> str:
	b = metrics["brightness"]
	c = metrics["contrast"]
	if b < 60 and c > 40:
		return "High"
	elif 60 <= b <= 120:
		return "Moderate"
	elif b > 120:
		return "Low"
	else:
		# Fallback bucket
		return "Moderate"
