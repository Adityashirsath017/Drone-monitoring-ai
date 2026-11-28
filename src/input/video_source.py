"""Video input: recorded file, local camera, or network stream (FR-01..FR-04, FR-22).

Source strings:
  * "data/raw/demo_eo.mp4"   recorded video file (relative to project root)
  * "camera:0"               local camera index 0
  * "0"                      camera index 0 (shorthand)
  * "rtsp://..." / "http://..."  network stream

All errors are raised as SourceError with a human-readable message
(FR-02, FR-21) instead of an OpenCV traceback.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2

from ..utils.config import PROJECT_ROOT


class SourceError(RuntimeError):
    """Raised when a video source cannot be opened or read."""


def parse_source(source: str | int) -> tuple[str, str | int]:
    """Return (kind, value): kind is 'file', 'camera' or 'stream'."""
    if isinstance(source, int):
        return "camera", source
    text = str(source).strip()
    if text.lower().startswith("camera:"):
        try:
            return "camera", int(text.split(":", 1)[1])
        except ValueError:
            raise SourceError(f"invalid camera source '{source}': expected camera:<index>")
    if text.isdigit():
        return "camera", int(text)
    if text.startswith(("rtsp://", "http://", "https://")):
        return "stream", text
    return "file", text


class VideoSource:
    """Sequential frame reader with metadata and timestamps."""

    def __init__(self, source: str | int):
        self.raw_source = source
        self.kind, self.value = parse_source(source)
        self.cap: cv2.VideoCapture | None = None
        self.metadata: dict = {}
        self.frame_index = 0
        self._start_time = 0.0

    # ------------------------------------------------------------ lifecycle
    def open(self) -> dict:
        """Open the source and return its metadata.

        Raises SourceError with an actionable message on failure.
        """
        if self.kind == "file":
            path = Path(str(self.value))
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            if not path.exists():
                raise SourceError(
                    f"video file not found: {path}. "
                    "Check the 'video.source' setting in configs/config.yaml "
                    "or pick another file in the dashboard."
                )
            target: str | int = str(path)
        elif self.kind == "camera":
            target = int(self.value)
        else:
            target = str(self.value)
        cap = cv2.VideoCapture(target)
        if not cap.isOpened():
            if self.kind == "camera":
                hint = ("No camera is available at this index. Connect a USB "
                        "camera and try again, or select a recorded video file.")
            elif self.kind == "stream":
                hint = "Check the stream URL and network connection."
            else:
                hint = "The file may use an unsupported codec."
            raise SourceError(f"could not open video source '{self.raw_source}'. {hint}")
        self.cap = cap
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.metadata = {
            "source": str(self.raw_source),
            "source_type": self.kind,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(fps) if fps and fps > 0 else 20.0,
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fourcc": int(cap.get(cv2.CAP_PROP_FOURCC)),
        }
        self.frame_index = 0
        self._start_time = time.perf_counter()
        return dict(self.metadata)

    def read(self) -> tuple[bool, object | None, int, float]:
        """Read the next frame.

        Returns (ok, frame, frame_index, timestamp_ms). timestamp_ms is
        the presentation time from the source when available, otherwise
        wall-clock time since open().
        """
        if self.cap is None:
            raise SourceError("video source is not open; call open() first")
        ok, frame = self.cap.read()
        if not ok:
            return False, None, self.frame_index, 0.0
        ts = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        if ts is None or ts <= 0:
            ts = (time.perf_counter() - self._start_time) * 1000.0
        idx = self.frame_index
        self.frame_index += 1
        return True, frame, idx, float(ts)

    def seek_start(self) -> None:
        """Rewind a file source to frame 0 (used for demo looping)."""
        if self.cap is not None and self.kind == "file":
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.frame_index = 0

    def seek(self, frame_no: int) -> None:
        """Jump a file source to an absolute frame index."""
        if self.cap is not None and self.kind == "file":
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_no))
            self.frame_index = int(frame_no)

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "VideoSource":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.release()
