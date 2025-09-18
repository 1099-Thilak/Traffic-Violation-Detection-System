import os
import tempfile
import time
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from utils.annotate import draw_detections, put_metrics_panel
from utils.video_io import VideoWriterSafe, iter_video_frames
from detectors.pollution import compute_pollution_metrics, classify_pollution
from detectors.violation_detector import ViolationDetector, ViolationEvent


st.set_page_config(page_title="Smart Traffic Violation & Pollution Detection", layout="wide")


def load_image(file) -> np.ndarray:
	image = Image.open(file).convert("RGB")
	return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def np_image_to_bytes(img_bgr: np.ndarray) -> bytes:
	img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
	pil_img = Image.fromarray(img_rgb)
	buf = tempfile.SpooledTemporaryFile()
	pil_img.save(buf, format="PNG")
	buf.seek(0)
	return buf.read()


@st.cache_resource(show_spinner=False)
def get_detector(yolo_model: str = "yolov8n.pt") -> ViolationDetector:
	return ViolationDetector(yolo_model_path=yolo_model)


# Sidebar Controls
with st.sidebar:
	st.header("Controls")
	mode = st.radio("Input type", ["Video", "Image"], index=0)

	st.subheader("Upload or Path")
	uploaded_file = st.file_uploader("Upload file", type=["mp4", "avi", "mov", "mkv", "jpg", "jpeg", "png"]) 
	path_input = st.text_input("Or enter a file path (e.g., C:/Users/Name/Videos/test.mp4)")

	st.subheader("Detection Settings")
	yolo_model = st.text_input("YOLO model (ultralytics)", value="yolov8n.pt")

	st.markdown("Speed estimation (overspeeding)")
	speed_limit_kmh = st.number_input("Speed limit (km/h)", min_value=10, max_value=200, value=60)
	px_to_meter = st.number_input("Pixel-to-meter ratio (m/px)", min_value=0.001, max_value=1.0, value=0.02, format="%.3f")

	st.markdown("Signal jump settings")
	stop_line_y = st.number_input("Stop line Y (pixels)", min_value=0, value=350)
	traffic_light_roi = st.text_input("Traffic light ROI x,y,w,h", value="20,20,80,150")

	st.subheader("Output")
	annotate_check = st.checkbox("Show annotations", value=True)
	save_video_check = st.checkbox("Enable analyzed video download", value=True)


left_col, right_col = st.columns(2)


if mode == "Image":
	st.title("Smart Traffic Violation & Pollution Detection - Image")
	input_image: Optional[np.ndarray] = None
	file_name = None
	if uploaded_file is not None:
		input_image = load_image(uploaded_file)
		file_name = uploaded_file.name
	elif path_input and os.path.exists(path_input):
		input_image = cv2.imread(path_input)
		file_name = os.path.basename(path_input)

	if input_image is None:
		st.info("Upload an image or enter a valid image path.")
		st.stop()

	detector = get_detector(yolo_model)
	results = detector.detect_and_analyze_image(input_image, speed_limit_kmh=speed_limit_kmh, px_to_meter=px_to_meter,
													stop_line_y=stop_line_y,
													traffic_light_roi_str=traffic_light_roi)

	pollution_metrics = compute_pollution_metrics(input_image, vehicle_bbox=results.get("primary_vehicle_bbox"))
	pollution_label = classify_pollution(pollution_metrics)

	annotated = input_image.copy()
	if annotate_check:
		annotated = draw_detections(annotated, results.get("detections", []), results.get("violation_events", []))
		annotated = put_metrics_panel(annotated, pollution_metrics, pollution_label)

	with left_col:
		st.subheader("Original")
		st.image(cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB), caption=file_name, use_column_width=True)
	with right_col:
		st.subheader("Analyzed")
		st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Violations + Pollution: {pollution_label}", use_column_width=True)

	st.markdown("---")
	st.subheader("Details")
	st.write({
		"Traffic Violations": [e.type for e in results.get("violation_events", [])] or ["None"],
		"Pollution": pollution_label,
		"Brightness": round(pollution_metrics["brightness"], 2),
		"Contrast": round(pollution_metrics["contrast"], 2),
		"Radiance": round(pollution_metrics["radiance"], 4),
	})

	if save_video_check:
		st.download_button("Download analyzed image", data=np_image_to_bytes(annotated), file_name=(file_name or "image") + "_analyzed.png", mime="image/png")

else:
	st.title("Smart Traffic Violation & Pollution Detection - Video")
	video_path = None
	if uploaded_file is not None and uploaded_file.type.startswith("video"):
		with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
			tmp.write(uploaded_file.read())
			video_path = tmp.name
	elif path_input and os.path.exists(path_input):
		video_path = path_input

	if not video_path:
		st.info("Upload a video or enter a valid video path.")
		st.stop()

	detector = get_detector(yolo_model)

	progress = st.progress(0)
	status_txt = st.empty()

	output_path = None
	if save_video_check:
		output_path = os.path.join(tempfile.gettempdir(), f"analyzed_{int(time.time())}.mp4")

	violation_summary: Dict[str, int] = {}

	with VideoWriterSafe(video_path, output_path) as writer:
		frame_count = 0
		for idx, (frame_bgr, fps) in enumerate(iter_video_frames(video_path)):
			frame_count += 1
			results = detector.detect_and_analyze_frame(frame_bgr, fps=fps, speed_limit_kmh=speed_limit_kmh, px_to_meter=px_to_meter,
																	stop_line_y=stop_line_y,
																	traffic_light_roi_str=traffic_light_roi)

			pollution_metrics = compute_pollution_metrics(frame_bgr, vehicle_bbox=results.get("primary_vehicle_bbox"))
			pollution_label = classify_pollution(pollution_metrics)

			annotated = frame_bgr.copy()
			if annotate_check:
				annotated = draw_detections(annotated, results.get("detections", []), results.get("violation_events", []))
				annotated = put_metrics_panel(annotated, pollution_metrics, pollution_label)

			if save_video_check and writer.is_open:
				writer.write(annotated)

			for e in results.get("violation_events", []):
				violation_summary[e.type] = violation_summary.get(e.type, 0) + 1

			if idx % 10 == 0:
				progress.progress(min(100, int((idx % 100) + 1)))
				status_txt.text(f"Processing frame {frame_count}")

	st.markdown("---")
	st.subheader("Results Summary")
	st.write({
		"Violations Detected": violation_summary or {"None": 0},
	})

	if save_video_check and output_path and os.path.exists(output_path):
		with open(output_path, "rb") as f:
			st.download_button("Download analyzed video", data=f.read(), file_name=os.path.basename(output_path), mime="video/mp4")
