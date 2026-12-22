"""Standalone A service: one capture owner, detection for C, JPEG frames for D."""
from __future__ import annotations

import argparse
import ipaddress
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from time import monotonic, perf_counter, time_ns
from urllib.parse import unquote, urlparse

from camera_service.camera import Frame, FrameError, FrameStore
from camera_service.frame_source import CaptureWorker
from waste_vision.detector import Detector, FailedBackend, MockBackend, ModelError, UnavailableBackend

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "data/a_blocks/weights/best.pt"
DEFAULT_JJT_LOG_DIR = Path(__file__).resolve().parents[1] / "data/a_blocks/jjt_requests"
JJT_PROTOCOL = "jjt-detect/1"
JJT_MAX_JPEG_BYTES = 16 * 1024 * 1024
JJT_MIN_SCORE = 0.5
JJT_MAX_DETECTIONS = 20
JJT_FRAME_ID = re.compile(r"^[0-9a-f]{32}$")
JJT_LABELS = {"block_blue", "block_green", "block_red", "block_yellow"}


def _jjt_point(point, width: int, height: int) -> list[float] | None:
    """Keep protocol points strictly inside [0,width) x [0,height)."""
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        return None
    try:
        u, v = float(point[0]), float(point[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    if not (-0.01 <= u < width and -0.01 <= v < height):
        return None
    u = round(min(max(u, 0.0), width - 0.001), 3)
    v = round(min(max(v, 0.0), height - 0.001), 3)
    if not (0 <= u < width and 0 <= v < height):
        return None
    return [u, v]


def _jjt_corners(quad, width: int, height: int) -> list[list[float]] | None:
    """Accept only an ordered convex top-face quadrilateral."""
    if not isinstance(quad, (list, tuple)) or len(quad) != 4:
        return None
    corners = [_jjt_point(point, width, height) for point in quad]
    if any(point is None for point in corners):
        return None
    area = 0.0
    for index in range(4):
        x1, y1 = corners[index]
        x2, y2 = corners[(index + 1) % 4]
        area += x1 * y2 - x2 * y1
    if abs(area) / 2 < 1.0:
        return None
    signs = []
    for index in range(4):
        x1, y1 = corners[index]
        x2, y2 = corners[(index + 1) % 4]
        x3, y3 = corners[(index + 2) % 4]
        cross = (x2 - x1) * (y3 - y2) - (y2 - y1) * (x3 - x2)
        if abs(cross) < 1e-9:
            return None
        signs.append(cross > 0)
    return corners if len(set(signs)) == 1 else None


def _jjt_rotated_bbox(rect, width: int, height: int):
    """Convert a medium-quality top-face rotated rectangle to protocol bbox + angle."""
    if not isinstance(rect, (list, tuple)) or len(rect) != 4:
        return None
    points = []
    for point in rect:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return None
        try:
            u, v = float(point[0]), float(point[1])
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(u) and math.isfinite(v)):
            return None
        if not (-0.01 <= u <= width + 0.01 and -0.01 <= v <= height + 0.01):
            return None
        points.append((min(max(u, 0.0), float(width)), min(max(v, 0.0), float(height))))
    xs, ys = zip(*points)
    left, top, right, bottom = min(xs), min(ys), max(xs), max(ys)
    if right - left < 4 or bottom - top < 4:
        return None
    (x1, y1), (x2, y2) = points[:2]
    angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
    angle = (angle + 90.0) % 180.0 - 90.0
    return ([round(left, 3), round(top, 3), round(right, 3), round(bottom, 3)],
            round(angle, 3))


class VisionService:
    def __init__(self, frames: FrameStore, detector: Detector, worker: CaptureWorker | None = None):
        self.frames, self.detector, self.worker = frames, detector, worker
        self._requests: dict[str, tuple[str, dict | Exception]] = {}
        self._lock = Lock()
        self._started_at = monotonic()
        self._top_face_filter = None
        if detector.top_face_locator is not None and (worker is None or worker.mode != "image"):
            from waste_vision.top_face import TopFaceMedianFilter
            self._top_face_filter = TopFaceMedianFilter()

    def detect(self, request_id: str, frame_id: str) -> dict:
        if not request_id or not frame_id:
            raise ValueError("request_id and frame_id are required")
        with self._lock:
            prior = self._requests.get(request_id)
            if prior:
                if prior[0] != frame_id:
                    raise ValueError("request_id reused with different frame_id")
                if isinstance(prior[1], Exception):
                    raise prior[1]
                return prior[1]
            started = perf_counter()
            try:
                frame = self.frames.get(frame_id)  # latest resolved exactly once
                inference_started_at = time_ns() // 1_000_000
                try:
                    result = self.detector.detect(frame)
                finally:
                    inference_finished_at = time_ns() // 1_000_000
                age_ms = self.frames.check_at_inference_finish(
                    frame, inference_started_at, inference_finished_at)
            except (FrameError, ModelError) as exc:
                if frame_id == "latest" and self._top_face_filter is not None:
                    self._top_face_filter.reset()
                self._requests[request_id] = (frame_id, exc)
                raise
            if frame_id == "latest" and self._top_face_filter is not None:
                self._top_face_filter.apply(result)
            result.update(request_id=request_id,
                          inference_started_at=inference_started_at,
                          inference_finished_at=inference_finished_at,
                          frame_age_at_finish_ms=age_ms,
                          frame_valid_until=(frame.captured_at + self.frames.max_age_ms
                                             if self.frames.max_age_ms else None),
                          processing_ms=round((perf_counter() - started) * 1000, 3))
            self._requests[request_id] = (frame_id, result)
            return result

    def readiness(self) -> tuple[int, dict]:
        backend = self.detector.backend
        model_ready = not isinstance(backend, (UnavailableBackend, FailedBackend)) and bool(
            getattr(backend, "ready", True))
        try:
            frame = self.frames.get("latest")
            camera_ready, latest = True, frame.metadata()
            camera_error = None
        except FrameError as exc:
            camera_ready, latest = False, None
            camera_error = exc.code
        ready = model_ready and camera_ready
        return (200 if ready else 503), {
            "status": "ready" if ready else "not_ready",
            "model_ready": model_ready, "camera_ready": camera_ready,
            "simulated": bool(getattr(backend, "is_simulated", False)),
            "warmup_ms": getattr(backend, "warmup_ms", None),
            "model_sha256": getattr(backend, "weights_sha256", None),
            "model_parameters": ({"imgsz": backend.imgsz,
                                  "confidence": backend.confidence, "nms_iou": backend.nms_iou,
                                  "target_confidence": self.detector.threshold,
                                  "device": backend.device} if hasattr(backend, "weights_sha256") else None),
            "top_face_config_sha256": getattr(self.detector.top_face_locator, "config_sha256", None),
            "top_face_config_version": getattr(self.detector.top_face_locator, "version", None),
            "top_face_algorithm_version": getattr(self.detector.top_face_locator,
                                                  "algorithm_version", None),
            "frame_timestamp_semantics": ("computer_file_publication_time"
                                          if self.worker and self.worker.mode == "image" else
                                          "computer_decoded_frame_publication_time"),
            "upstream_exposure_timestamp_available": False,
            "capture_mode": self.worker.mode if self.worker else None,
            "latest_frame": latest,
            "camera_error": camera_error or (self.worker.error if self.worker else None),
        }

    def _jjt_model_name(self) -> str:
        weights = getattr(self.detector.backend, "weights", None)
        return Path(weights).name if weights else type(self.detector.backend).__name__

    def _jjt_ready(self) -> bool:
        backend = self.detector.backend
        model_ready = (not isinstance(backend, (UnavailableBackend, FailedBackend))
                       and bool(getattr(backend, "ready", False))
                       and not bool(getattr(backend, "is_simulated", False)))
        return model_ready and self.detector.top_face_locator is not None

    def jjt_health(self) -> tuple[int, dict]:
        backend, locator = self.detector.backend, self.detector.top_face_locator
        parameters = None
        if all(hasattr(backend, name) for name in ("imgsz", "confidence", "nms_iou")):
            parameters = {"imgsz": backend.imgsz, "conf": backend.confidence,
                          "iou": backend.nms_iou, "min_score": JJT_MIN_SCORE}
        weights = getattr(backend, "weights", None)
        ready = self._jjt_ready()
        return (200 if ready else 503), {
            "protocol": JJT_PROTOCOL,
            "ready": ready,
            "model": self._jjt_model_name(),
            "detector": f"{type(backend).__module__}:{type(backend).__name__}",
            "weights": str(weights) if weights else None,
            "model_sha256": getattr(backend, "weights_sha256", None),
            "algorithm": getattr(locator, "algorithm_version", None),
            "parameters": parameters,
            "load_ms": getattr(backend, "warmup_ms", None),
            "uptime_s": round(monotonic() - self._started_at, 3),
        }

    def jjt_detect(self, frame_id: str, jpeg: bytes, width: int, height: int,
                   diagnostics: dict | None = None) -> dict:
        """Detect one request-supplied JPEG; never use or modify the cached camera frame."""
        if not JJT_FRAME_ID.fullmatch(frame_id or ""):
            raise ValueError("X-Frame-Id must be 32 lowercase hexadecimal characters")
        if not self._jjt_ready():
            raise ModelError("MODEL_UNAVAILABLE", "model or top-face locator is not ready")
        frame = Frame(frame_id, "request", time_ns() // 1_000_000, width, height,
                      "raw_camera", "jpeg", bytes(jpeg))
        started = perf_counter()
        with self._lock:
            result = self.detector.detect(frame)
        detections = []
        target_diagnostics = []
        for target in result["targets"]:
            face = target.get("top_face") or {}
            quality = face.get("quality") if isinstance(face.get("quality"), dict) else {}
            raw_score = target.get("confidence")
            try:
                score = float(raw_score)
                score_finite = math.isfinite(score)
            except (TypeError, ValueError):
                score, score_finite = 0.0, False
            entry = {
                "target_id": target.get("target_id"),
                "label": target.get("raw_label"),
                "score": score if score_finite else None,
                "bbox": target.get("bbox"),
                "target_status": target.get("target_status"),
                "top_face_status": face.get("status"),
                "top_face_reason": face.get("reason"),
                "top_face_quality": quality.get("level"),
                "top_face_method": face.get("method"),
                "top_face_quad": face.get("quad"),
                "top_face_rotated_rect": face.get("rotated_rect"),
                "top_face_candidate_point": face.get("candidate_point"),
                "output": None,
                "kept": False,
                "drop_reason": None,
            }
            target_diagnostics.append(entry)
            if not score_finite:
                entry["drop_reason"] = "invalid_score"
                continue
            if not (JJT_MIN_SCORE <= score <= 1):
                entry["drop_reason"] = f"score_below_{JJT_MIN_SCORE}"
                continue
            label = target.get("raw_label")
            if label not in JJT_LABELS:
                entry["drop_reason"] = "unknown_label"
                continue
            if face.get("status") != "candidate":
                reason = face.get("reason")
                entry["drop_reason"] = (f"top_face_{face.get('status')}"
                                        + (f":{reason}" if reason else ""))
                continue
            candidate = face.get("candidate_point")
            center = _jjt_point([candidate.get("x"), candidate.get("y")] if isinstance(candidate, dict)
                                else None, width, height)
            if center is None:
                entry["drop_reason"] = "invalid_top_face_center"
                continue
            corners = _jjt_corners(face.get("quad"), width, height)
            if corners is not None:
                entry["kept"] = True
                entry["output"] = "corners"
                detections.append({"corners": corners, "center": center,
                                   "score": score, "label": label})
                continue
            rotated = _jjt_rotated_bbox(face.get("rotated_rect"), width, height)
            if rotated is not None:
                bbox, angle_deg = rotated
                entry["kept"] = True
                entry["output"] = "bbox"
                detections.append({"bbox": bbox, "angle_deg": angle_deg, "center": center,
                                   "score": score, "label": label})
                continue
            entry["drop_reason"] = ("invalid_top_face_quad" if face.get("quad") is not None
                                    else "top_face_no_quad_or_rotated_rect")
        detections.sort(key=lambda item: item["score"], reverse=True)
        detections = detections[:JJT_MAX_DETECTIONS]
        if diagnostics is not None:
            diagnostics.update({
                "model_sha256": getattr(self.detector.backend, "weights_sha256", None),
                "algorithm": getattr(self.detector.top_face_locator, "algorithm_version", None),
                "raw_target_count": len(result["targets"]),
                "kept_count": len(detections),
                "targets": target_diagnostics,
            })
        return {"protocol": JJT_PROTOCOL, "frame_id": frame_id,
                "model": self._jjt_model_name(),
                "ms": round((perf_counter() - started) * 1000, 1),
                "detections": detections}


def handler_for(service: VisionService, request_log_dir: Path | None = None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _json(self, status: int, value: dict, close: bool = False):
            data = json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if close:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
            if close:
                self.close_connection = True

        def _error(self, status: int, code: str, message: str, request_id: str = "",
                   retryable: bool = False, details: dict | None = None):
            self._json(status, {"code": code, "message": message,
                                "retryable": retryable, "request_id": request_id,
                                **(details or {})})

        def _jjt_error(self, status: int, message: str):
            return self._json(status, {"protocol": JJT_PROTOCOL, "error": message}, close=True)

        def _write_jjt_log(self, received_at, frame_id, width, height, body, result, diagnostics):
            if request_log_dir is None:
                return
            try:
                directory = Path(request_log_dir) / received_at.strftime("%Y-%m-%d")
                directory.mkdir(parents=True, exist_ok=True)
                stem = f"{received_at.strftime('%H%M%S_%f')}_{frame_id}"
                (directory / (stem + ".jpg")).write_bytes(body)
                record = {
                    "received_at": received_at.astimezone(timezone.utc).isoformat(),
                    "peer": self.client_address[0],
                    "frame_id": frame_id,
                    "image_width": width,
                    "image_height": height,
                    "jpeg_bytes": len(body),
                    "jpeg_sha256": sha256(body).hexdigest(),
                    "result": result,
                    "diagnostics": diagnostics,
                }
                (directory / (stem + ".json")).write_text(
                    json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception as exc:
                print(f"jjt request log failed: {type(exc).__name__}: {exc}",
                      file=sys.stderr, flush=True)

        def _not_found(self):
            path = urlparse(self.path).path
            if path.startswith("/api/v1/"):
                return self._error(404, "NOT_FOUND", "unknown endpoint")
            return self._jjt_error(404, "no such endpoint")

        def _jjt_detect(self):
            started = perf_counter()
            received_at = datetime.now().astimezone()
            content_type = self.headers.get("Content-Type", "")
            if content_type.split(";", 1)[0].strip().lower() != "image/jpeg":
                return self._jjt_error(415, "Content-Type must be image/jpeg")
            frame_id = self.headers.get("X-Frame-Id", "")
            if not JJT_FRAME_ID.fullmatch(frame_id):
                return self._jjt_error(400, "X-Frame-Id must be 32 lowercase hexadecimal characters")
            length_header = self.headers.get("Content-Length")
            if length_header is None:
                return self._jjt_error(411, "Content-Length is required")
            try:
                size = int(length_header)
            except (TypeError, ValueError):
                return self._jjt_error(400, "invalid Content-Length")
            if size > JJT_MAX_JPEG_BYTES:
                return self._jjt_error(413, "JPEG body exceeds 16 MiB")
            if size <= 0:
                return self._jjt_error(400, "JPEG body is empty")
            width_header = self.headers.get("X-Image-Width")
            height_header = self.headers.get("X-Image-Height")
            if width_header is None or height_header is None:
                return self._jjt_error(400, "X-Image-Width and X-Image-Height are required")
            try:
                width, height = int(width_header), int(height_header)
            except (TypeError, ValueError):
                return self._jjt_error(400, "X-Image-Width and X-Image-Height must be integers")
            if not (0 < width <= 4096 and 0 < height <= 4096):
                return self._jjt_error(400, "X-Image-Width and X-Image-Height are out of range")
            body = self.rfile.read(size)
            if len(body) != size:
                return self._jjt_error(400, "JPEG body was not received completely")
            try:
                import cv2
                import numpy as np
                if not body.startswith(b"\xff\xd8"):
                    raise ValueError("body is not a JPEG image")
                image = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("body is not a decodable JPEG image")
                actual_width, actual_height = int(image.shape[1]), int(image.shape[0])
            except Exception as exc:
                return self._jjt_error(400, str(exc) or "body is not a decodable JPEG image")
            if (actual_width, actual_height) != (width, height):
                return self._jjt_error(
                    400, f"JPEG size {actual_width}x{actual_height} does not match headers {width}x{height}")
            diagnostics = {}
            try:
                result = service.jjt_detect(frame_id, body, width, height, diagnostics=diagnostics)
                result["ms"] = round((perf_counter() - started) * 1000, 1)
            except ValueError as exc:
                return self._jjt_error(400, str(exc))
            except Exception as exc:
                return self._jjt_error(500, f"{type(exc).__name__}: {exc}")
            self._write_jjt_log(received_at, frame_id, width, height, body, result, diagnostics)
            return self._json(200, result)

        def do_POST(self):
            path = urlparse(self.path).path
            if path == "/detect":
                return self._jjt_detect()
            if path == "/health":
                return self._jjt_error(405, "method not allowed")
            if path != "/api/v1/detect":
                return self._not_found()
            request_id = ""
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384:
                    raise ValueError("invalid request size")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("request must be a JSON object")
                request_id, frame_id = body["request_id"], body["frame_id"]
                if not isinstance(request_id, str) or not isinstance(frame_id, str):
                    raise ValueError("request_id and frame_id must be strings")
                result = service.detect(request_id, frame_id)
                return self._json(200, result)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                return self._error(400, "BAD_REQUEST", str(exc), request_id)
            except FrameError as exc:
                return self._error(410 if exc.code == "FRAME_EXPIRED" else 503,
                                   exc.code, str(exc), request_id, exc.retryable, exc.details)
            except ModelError as exc:
                return self._error(503, exc.code, str(exc), request_id, True)

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/health":
                status, payload = service.jjt_health()
                return self._json(status, payload)
            if path == "/detect":
                return self._jjt_error(405, "method not allowed")
            if path == "/api/v1/ready":
                status, payload = service.readiness()
                return self._json(status, payload)
            if not path.startswith("/api/v1/frames/"):
                return self._not_found()
            suffix = unquote(path[len("/api/v1/frames/"):])
            metadata = suffix.endswith("/meta")
            frame_id = suffix[:-5] if metadata else suffix
            try:
                frame = service.frames.get(frame_id)
            except FrameError as exc:
                return self._error(410 if exc.code == "FRAME_EXPIRED" else 503,
                                   exc.code, str(exc), retryable=exc.retryable)
            if metadata:
                return self._json(200, frame.metadata())
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(frame.jpeg)))
            self.send_header("X-Frame-Id", frame.frame_id)
            self.send_header("X-Captured-At", str(frame.captured_at))
            self.send_header("X-Camera-Id", frame.camera_id)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(frame.jpeg)

        def do_PUT(self):
            path = urlparse(self.path).path
            if path in ("/health", "/detect"):
                return self._jjt_error(405, "method not allowed")
            return self._not_found()

        def do_DELETE(self):
            path = urlparse(self.path).path
            if path in ("/health", "/detect"):
                return self._jjt_error(405, "method not allowed")
            return self._not_found()

    return Handler


def main():
    parser = argparse.ArgumentParser(description="A camera and vision service")
    parser.add_argument("--mode", choices=["image", "video", "camera"], required=True)
    parser.add_argument("--source", required=True,
                        help="image/video path, camera index, or camera HTTP MJPEG URL")
    parser.add_argument("--camera-id", default="cam1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1",
                        help="loopback or an explicit RFC1918 LAN IPv4; never a wildcard/public bind")
    parser.add_argument("--backend", choices=["none", "mock", "yolov8", "yolov8n"], default="yolov8",
                        help="default: yolov8; use none for camera-only or yolov8n for legacy runs")
    parser.add_argument("--weights", help="override the deployed .pt; also via BLOCK_VISION_WEIGHTS")
    parser.add_argument("--model-conf", type=float, default=0.25)
    parser.add_argument("--target-conf", type=float,
                        help="target status threshold (yolov8: 0.35, legacy yolov8n: 0.50)")
    parser.add_argument("--device", help="YOLO device: auto, cpu, or cuda:0 (yolov8 defaults to auto)")
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--top-face", action="store_true",
                        help="experimental colored top-face localization; raw-camera pixels")
    parser.add_argument("--top-face-config", default="configs/a_top_face_hsv.json")
    parser.add_argument("--fixture", help="JSON fixture; required for mock")
    parser.add_argument("--mapping", default="configs/a_category_mapping.json")
    parser.add_argument("--max-age-ms", type=int, default=500)
    parser.add_argument("--jjt-log-dir", type=Path, default=DEFAULT_JJT_LOG_DIR,
                        help="save each valid jjt /detect JPEG and diagnostic JSON under this directory")
    parser.add_argument("--no-jjt-log", action="store_true",
                        help="disable per-request jjt-detect diagnostic logging")
    args = parser.parse_args()
    try:
        host = ipaddress.IPv4Address(args.host)
    except ipaddress.AddressValueError:
        parser.error("--host must be an IPv4 address")
    private_lan = any(host in ipaddress.IPv4Network(network) for network in
                      ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
    if host != ipaddress.IPv4Address("127.0.0.1") and not private_lan:
        parser.error("--host must be 127.0.0.1 or a private LAN address; wildcard/public bind refused")
    if args.backend == "mock" and not args.fixture:
        parser.error("--fixture is required with --backend mock")
    real_backend = args.backend in {"yolov8", "yolov8n"}
    weights = (args.weights or os.environ.get("BLOCK_VISION_WEIGHTS")) if real_backend else None
    if args.backend == "yolov8" and not weights:
        weights = DEFAULT_WEIGHTS
    if real_backend and not weights:
        parser.error("legacy yolov8n requires --weights or BLOCK_VISION_WEIGHTS")
    if not real_backend and (args.weights or args.top_face or args.device):
        parser.error("--weights, --top-face and --device require --backend yolov8 (or yolov8n)")
    target_conf = args.target_conf
    if target_conf is None:
        target_conf = 0.35 if args.backend == "yolov8" else 0.50
    if not 0 <= target_conf <= 1:
        parser.error("--target-conf must be between 0 and 1")
    frames = FrameStore(args.camera_id, max_age_ms=0 if args.mode == "image" else args.max_age_ms)
    if args.backend == "mock":
        try:
            backend = MockBackend(args.fixture)
        except (OSError, ValueError, ModelError) as exc:
            backend = FailedBackend(f"mock fixture cannot load: {exc}")
    elif real_backend:
        # Import the heavy inference runtime only for the explicit real backend.
        os.environ.setdefault("YOLO_CONFIG_DIR", str(Path("data/a_blocks/cache/ultralytics").resolve()))
        from waste_vision.yolov8_backend import YoloV8Backend
        device = args.device or os.environ.get("BLOCK_VISION_DEVICE") or (
            "auto" if args.backend == "yolov8" else "cpu")
        try:
            backend = YoloV8Backend(weights, imgsz=args.imgsz, confidence=args.model_conf,
                                    nms_iou=args.nms_iou, device=device)
            print(f"YOLO startup warmup: {backend.warmup():.3f} ms", flush=True)
        except (ModelError, ValueError) as exc:
            parser.error(f"real model startup failed: {getattr(exc, 'code', type(exc).__name__)}: {exc}")
    else:
        backend = UnavailableBackend()
    top_face_locator = None
    if args.top_face:
        from waste_vision.top_face import TopFaceLocator
        try:
            top_face_locator = TopFaceLocator(args.top_face_config)
        except (OSError, ValueError, KeyError, ImportError) as exc:
            parser.error(f"top-face config cannot load: {exc}")
    detector = Detector(backend, args.mapping, threshold=target_conf, top_face_locator=top_face_locator)
    worker = CaptureWorker(frames, args.mode, args.source)
    worker.start()
    request_log_dir = None if args.no_jjt_log else args.jjt_log_dir
    httpd = ThreadingHTTPServer((str(host), args.port),
                                handler_for(VisionService(frames, detector, worker), request_log_dir))
    print(f"A service at http://{host}:{args.port}; mode={args.mode}; backend={args.backend}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        worker.stop()


if __name__ == "__main__":
    main()
