from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
	bbox: Tuple[int, int, int, int]
	cls: str
	score: float


@dataclass
class ViolationEvent:
	type: str
	bbox: Tuple[int, int, int, int]
	meta: Dict


COCO_CLASS_NAMES = [
	"person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
	"fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
	"elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee",
	"skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
	"bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange",
	"broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed",
	"dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
	"toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
]


class ObjectTracker:
	def __init__(self):
		self.next_id = 1
		self.prev_centroids = {}  # id -> (x, y)

	def update(self, detections: List[Detection]) -> Dict[int, Detection]:
		# Very naive centroid-based assignment
		assigned: Dict[int, Detection] = {}
		for det in detections:
			cx = (det.bbox[0] + det.bbox[2]) // 2
			cy = (det.bbox[1] + det.bbox[3]) // 2
			best_id = None
			best_dist = 1e9
			for tid, (px, py) in self.prev_centroids.items():
				d = (cx - px) ** 2 + (cy - py) ** 2
				if d < best_dist:
					best_dist = d
					best_id = tid
			if best_id is None or best_dist > 2000:
				best_id = self.next_id
				self.next_id += 1
			assigned[best_id] = det
			self.prev_centroids[best_id] = (cx, cy)
		return assigned


class ViolationDetector:
	def __init__(self, yolo_model_path: str = "yolov8n.pt"):
		self.model = YOLO(yolo_model_path)
		self.tracker = ObjectTracker()

	def _run_yolo(self, frame_bgr: np.ndarray) -> List[Detection]:
		res = self.model.predict(source=frame_bgr, imgsz=640, conf=0.25, verbose=False)[0]
		dets: List[Detection] = []
		for box, cls_id, conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()):
			x1, y1, x2, y2 = box.astype(int)
			cls_name = COCO_CLASS_NAMES[int(cls_id)] if int(cls_id) < len(COCO_CLASS_NAMES) else str(int(cls_id))
			dets.append(Detection(bbox=(x1, y1, x2, y2), cls=cls_name, score=float(conf)))
		return dets

	def _estimate_speeds(self, tracked: Dict[int, Detection], fps: float, px_to_meter: float) -> Dict[int, float]:
		speeds: Dict[int, float] = {}
		for tid, det in tracked.items():
			cx = (det.bbox[0] + det.bbox[2]) / 2.0
			cy = (det.bbox[1] + det.bbox[3]) / 2.0
			if tid in self.tracker.prev_centroids:
				px_prev, py_prev = self.tracker.prev_centroids[tid]
				d_px = np.hypot(cx - px_prev, cy - py_prev)
				m_per_s = d_px * px_to_meter * fps
				kmh = m_per_s * 3.6
				speeds[tid] = kmh
		return speeds

	@staticmethod
	def _detect_red_light(frame_bgr: np.ndarray, roi: Tuple[int, int, int, int]) -> bool:
		x, y, w, h = roi
		roi_img = frame_bgr[max(0, y): y + h, max(0, x): x + w]
		if roi_img.size == 0:
			return False
		hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
		mask1 = cv2.inRange(hsv, (0, 70, 50), (10, 255, 255))
		mask2 = cv2.inRange(hsv, (170, 70, 50), (180, 255, 255))
		red_ratio = (np.count_nonzero(mask1) + np.count_nonzero(mask2)) / (roi_img.shape[0] * roi_img.shape[1] + 1e-6)
		return red_ratio > 0.02

	def _check_seatbelt_naive(self, frame_bgr: np.ndarray, car_bbox: Tuple[int, int, int, int]) -> Optional[bool]:
		# Heuristic: detect a strong diagonal line from shoulder to hip region in front-left area
		x1, y1, x2, y2 = car_bbox
		w = x2 - x1
		h = y2 - y1
		if w <= 0 or h <= 0:
			return None
		roi = frame_bgr[y1 + int(0.2 * h): y1 + int(0.7 * h), x1 + int(0.05 * w): x1 + int(0.45 * w)]
		if roi.size == 0:
			return None
		gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
		edges = cv2.Canny(gray, 80, 160)
		lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30, minLineLength=int(0.2 * min(w, h)), maxLineGap=10)
		if lines is None:
			return False
		angles = []
		for l in lines:
			xa, ya, xb, yb = l[0]
			ang = np.degrees(np.arctan2((yb - ya), (xb - xa) + 1e-6))
			angles.append(abs(ang))
		# Seatbelt diagonal often around 30-60 degrees
		return any(25 <= a <= 70 for a in angles)

	def analyze_detections(self, frame_bgr: np.ndarray, dets: List[Detection], fps: float, speed_limit_kmh: float,
							px_to_meter: float, stop_line_y: int, red_light_on: bool) -> Dict:
		# Track and speed
		tracked = self.tracker.update([d for d in dets if d.cls in ("car", "motorcycle", "bus", "truck", "bicycle")])
		speeds = self._estimate_speeds(tracked, fps=fps, px_to_meter=px_to_meter)

		violation_events: List[ViolationEvent] = []
		primary_vehicle_bbox = None
		for tid, det in tracked.items():
			if primary_vehicle_bbox is None:
				primary_vehicle_bbox = det.bbox
			sp = speeds.get(tid)
			if sp is not None and sp > speed_limit_kmh:
				violation_events.append(ViolationEvent(type="Overspeeding", bbox=det.bbox, meta={"speed_kmh": sp}))

		# Signal jump: if red and any vehicle centroid is below stop line
		if red_light_on:
			for det in tracked.values():
				cx = (det.bbox[0] + det.bbox[2]) // 2
				cy = (det.bbox[1] + det.bbox[3]) // 2
				if cy > stop_line_y:
					violation_events.append(ViolationEvent(type="Red Light Jump", bbox=det.bbox, meta={}))

		# Seatbelt heuristic for cars
		for det in dets:
			if det.cls == "car":
				belt = self._check_seatbelt_naive(frame_bgr, det.bbox)
				if belt is False:
					violation_events.append(ViolationEvent(type="Seat Belt Violation", bbox=det.bbox, meta={}))

		# No-helmet placeholder: if motorcycle and person nearby but no helmet class available -> unknown
		# This demo does not include a helmet model; could be integrated later

		return {
			"detections": dets,
			"violation_events": violation_events,
			"primary_vehicle_bbox": primary_vehicle_bbox,
			"speeds": speeds,
		}

	def detect_and_analyze_frame(self, frame_bgr: np.ndarray, fps: float, speed_limit_kmh: float, px_to_meter: float,
								 stop_line_y: int, traffic_light_roi_str: str) -> Dict:
		# parse ROI
		try:
			x, y, w, h = [int(v.strip()) for v in traffic_light_roi_str.split(',')]
		except Exception:
			x, y, w, h = 20, 20, 80, 150
		red_light_on = self._detect_red_light(frame_bgr, (x, y, w, h))

		dets = self._run_yolo(frame_bgr)
		return self.analyze_detections(frame_bgr, dets, fps, speed_limit_kmh, px_to_meter, stop_line_y, red_light_on)

	def detect_and_analyze_image(self, image_bgr: np.ndarray, speed_limit_kmh: float, px_to_meter: float,
								 stop_line_y: int, traffic_light_roi_str: str) -> Dict:
		# image: assume fps ~ 30 for speed calc placeholder, but it won't matter for single frame
		return self.detect_and_analyze_frame(image_bgr, fps=30.0, speed_limit_kmh=speed_limit_kmh, px_to_meter=px_to_meter,
											stop_line_y=stop_line_y, traffic_light_roi_str=traffic_light_roi_str)
