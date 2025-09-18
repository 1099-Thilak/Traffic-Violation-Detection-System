from contextlib import contextmanager
from typing import Generator, Tuple, Optional

import cv2


def iter_video_frames(path: str) -> Generator[Tuple[object, float], None, None]:
	cap = cv2.VideoCapture(path)
	if not cap.isOpened():
		raise RuntimeError(f"Failed to open video: {path}")
	fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
	try:
		while True:
			ok, frame = cap.read()
			if not ok:
				break
			yield frame, fps
	finally:
		cap.release()


class VideoWriterSafe:
	def __init__(self, input_path: str, output_path: Optional[str]):
		self.output_path = output_path
		self.is_open = False
		self.writer = None
		self.input_path = input_path

	def __enter__(self):
		if self.output_path is None:
			return self
		cap = cv2.VideoCapture(self.input_path)
		w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
		h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
		fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
		cap.release()
		fourcc = cv2.VideoWriter_fourcc(*"mp4v")
		self.writer = cv2.VideoWriter(self.output_path, fourcc, fps, (w, h))
		self.is_open = True
		return self

	def write(self, frame):
		if self.is_open and self.writer is not None:
			self.writer.write(frame)

	def __exit__(self, exc_type, exc, tb):
		if self.is_open and self.writer is not None:
			self.writer.release()
		self.is_open = False
		return False
