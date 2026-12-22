"""Protocol checks for the Mac-facing jjt-detect/1 endpoints on the A service."""
from __future__ import annotations

import json
import tempfile
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from camera_service.camera import FrameStore
from camera_service.service import (JJT_MAX_JPEG_BYTES, JJT_MAX_DETECTIONS,
                                    JJT_PROTOCOL, VisionService, handler_for)
from waste_vision.detector import Detector, ModelError

FRAME_ID = "0123456789abcdef0123456789abcdef"
MAPPING = Path("configs/a_category_mapping.json")


def jpeg_bytes() -> bytes:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[:] = (20, 40, 60)
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("failed to encode test JPEG")
    return encoded.tobytes()


JPEG = jpeg_bytes()


class FakeBackend:
    is_simulated = False
    box_coordinate_space = "raw_camera"
    ready = True
    weights = Path("best.pt")
    weights_sha256 = "test-model-sha256"
    imgsz = 640
    confidence = 0.25
    nms_iou = 0.5
    device = "cpu"
    warmup_ms = 12.5

    def __init__(self, rows):
        self.rows = rows
        self.seen = []

    def infer(self, frame):
        self.seen.append((frame.frame_id, frame.jpeg, frame.image_width, frame.image_height))
        return self.rows


class FakeLocator:
    algorithm_version = "test-top-face-v1"
    config_sha256 = "test-config-sha256"

    def __init__(self, faces):
        self.faces = faces
        self.calls = []

    def locate(self, jpeg, width, height, targets):
        self.calls.append((jpeg, width, height, list(targets)))
        return [dict(face) for face in self.faces], 1.0


def candidate(quad, center):
    return {"status": "candidate", "quad": quad,
            "candidate_point": {"x": center[0], "y": center[1]}, "quality": {"level": "high"}}


def make_service(rows, faces, store=None):
    store = store or FrameStore("cam-test", max_age_ms=0)
    backend = FakeBackend(rows)
    locator = FakeLocator(faces)
    service = VisionService(store, Detector(backend, MAPPING, top_face_locator=locator))
    return service, backend, locator, store


class JJTProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rows = [
            {"label": "block_red", "confidence": 0.91,
             "bbox": [300, 150, 540, 400]},
            {"label": "block_blue", "confidence": 0.82,
             "bbox": [10, 10, 90, 90]},
            {"label": "block_green", "confidence": 0.70,
             "bbox": [10, 100, 90, 190]},
            {"label": "block_yellow", "confidence": 0.40,
             "bbox": [10, 200, 90, 290]},
            {"label": "block_blue", "confidence": 0.88,
             "bbox": [400, 50, 560, 190]},
            {"label": "block_yellow", "confidence": 0.75,
             "bbox": [20, 300, 120, 400]},
            {"label": "block_green", "confidence": 0.65,
             "bbox": [20, 330, 120, 430]},
        ]
        self.quad = [[412, 210], [520, 205], [528, 318], [418, 322]]
        self.center = (469.5, 263.8)
        self.valid_quad = [[35, 55], [120, 55], [120, 140], [35, 140]]
        self.faces = [
            candidate(self.quad, self.center),
            {"status": "review", "quad": None, "candidate_point": None},
            {"status": "candidate", "quad": None, "rotated_rect": None,
             "candidate_point": {"x": 50, "y": 50}},
            candidate(self.valid_quad, (77.5, 97.5)),
            candidate(self.valid_quad, (77.5, 97.5)),
            candidate(self.valid_quad, (77.5, 97.5)),
            candidate([[35, 55], [120, 120], [35, 120], [120, 55]], (77.0, 87.0)),
        ]
        self.service, self.backend, self.locator, self.store = make_service(self.rows, self.faces)
        # The cached live frame is deliberately different from the request JPEG.
        self.cached_frame = self.store.publish(b"cached-frame-not-jpeg", 320, 240)
        self.log_dir = Path(self.temp.name) / "jjt_requests"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self.service, self.log_dir))
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def request(self, method, path, body=None, headers=None):
        request = Request(self.base + path, data=body, headers=headers or {}, method=method)
        try:
            with urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except HTTPError as error:
            payload = json.loads(error.read())
            return error.code, payload

    def detect_request(self, *, frame_id=FRAME_ID, width=640, height=480,
                       content_type="image/jpeg", body=JPEG):
        return self.request("POST", "/detect", body=body, headers={
            "Content-Type": content_type,
            "X-Frame-Id": frame_id,
            "X-Image-Width": str(width),
            "X-Image-Height": str(height),
        })

    def test_health_uses_protocol_and_model_fields(self):
        status, health = self.request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(health["protocol"], JJT_PROTOCOL)
        self.assertIs(health["ready"], True)
        self.assertEqual(health["model"], "best.pt")
        self.assertEqual(health["algorithm"], self.locator.algorithm_version)
        self.assertEqual(health["parameters"]["min_score"], 0.5)

    def test_detect_uses_request_jpeg_and_returns_strict_schema(self):
        status, result = self.detect_request()
        self.assertEqual(status, 200)
        self.assertEqual(set(result), {"protocol", "frame_id", "model", "ms", "detections"})
        self.assertEqual(result["protocol"], JJT_PROTOCOL)
        self.assertEqual(result["frame_id"], FRAME_ID)
        self.assertEqual(result["model"], "best.pt")
        self.assertIsInstance(result["ms"], float)
        self.assertTrue(self.backend.seen)
        self.assertEqual(self.backend.seen[-1], (FRAME_ID, JPEG, 640, 480))
        self.assertEqual(self.locator.calls[-1][0], JPEG)
        self.assertEqual(self.locator.calls[-1][1:3], (640, 480))
        self.assertNotEqual(self.store.get("latest").jpeg, JPEG)
        self.assertEqual(self.cached_frame.frame_id, self.store.get("latest").frame_id)

        detections = result["detections"]
        self.assertEqual(len(detections), 3)
        scores = [item["score"] for item in detections]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for item in detections:
            self.assertTrue(set(item) <= {"corners", "bbox", "angle_deg", "center", "score", "label"})
            self.assertIn("corners", item)
            self.assertNotIn("bbox", item)
            self.assertEqual(len(item["corners"]), 4)
            self.assertGreaterEqual(item["score"], 0.5)
            self.assertLessEqual(item["score"], 1.0)
            for u, v in item["corners"]:
                self.assertTrue(0 <= u < 640 and 0 <= v < 480)
        self.assertEqual(detections[0]["corners"], self.quad)
        self.assertEqual(detections[0]["center"], list(self.center))
        self.assertEqual(detections[0]["label"], "block_red")
        self.assertEqual(detections[1]["label"], "block_blue")
        self.assertEqual(detections[2]["label"], "block_yellow")

    def test_diagnostics_explain_filtered_targets(self):
        diagnostics = {}
        result = self.service.jjt_detect(FRAME_ID, JPEG, 640, 480, diagnostics=diagnostics)
        self.assertEqual(len(result["detections"]), 3)
        self.assertEqual(diagnostics["raw_target_count"], 7)
        self.assertEqual(diagnostics["kept_count"], 3)
        entries = diagnostics["targets"]
        self.assertEqual(len(entries), 7)
        self.assertEqual([entry["kept"] for entry in entries],
                         [True, False, False, False, True, True, False])
        self.assertEqual(entries[0]["output"], "corners")
        self.assertEqual(entries[1]["drop_reason"], "top_face_review")
        self.assertEqual(entries[2]["drop_reason"], "top_face_no_quad_or_rotated_rect")
        self.assertEqual(entries[3]["drop_reason"], "score_below_0.5")
        self.assertEqual(entries[6]["drop_reason"], "invalid_top_face_quad")

    def test_rotated_rect_candidate_returns_bbox_and_angle(self):
        rect = [[291.013, 214.105], [273.695, 78.443],
                [366.983, 66.534], [384.302, 202.196]]
        rows = [{"label": "block_blue", "confidence": 0.812,
                 "bbox": [201.977, 49.942, 396.829, 279.564]}]
        faces = [{"status": "candidate", "quad": None, "rotated_rect": rect,
                  "candidate_point": {"x": 328.998, "y": 140.319},
                  "quality": {"level": "medium"}, "method": "minimum_area_rotated_rectangle"}]
        service, _, _, _ = make_service(rows, faces)
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(service))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"
        request = Request(base + "/detect", data=JPEG, headers={
            "Content-Type": "image/jpeg", "X-Frame-Id": FRAME_ID,
            "X-Image-Width": "640", "X-Image-Height": "480"})
        with urlopen(request, timeout=5) as response:
            result = json.loads(response.read())
        self.assertEqual(result["frame_id"], FRAME_ID)
        self.assertEqual(len(result["detections"]), 1)
        item = result["detections"][0]
        self.assertEqual(set(item), {"bbox", "angle_deg", "center", "score", "label"})
        self.assertEqual(item["bbox"], [273.695, 66.534, 384.302, 214.105])
        self.assertTrue(-90 <= item["angle_deg"] < 90)
        self.assertEqual(item["center"], [328.998, 140.319])
        self.assertEqual(item["label"], "block_blue")
        self.assertEqual(item["score"], 0.812)

    def test_request_logging_captures_jpeg_and_diagnostics(self):
        status, reply = self.detect_request()
        self.assertEqual(status, 200)
        json_files = list(self.log_dir.rglob("*.json"))
        jpg_files = list(self.log_dir.rglob("*.jpg"))
        self.assertEqual(len(json_files), 1)
        self.assertEqual(len(jpg_files), 1)
        record = json.loads(json_files[0].read_text(encoding="utf-8"))
        self.assertEqual(jpg_files[0].read_bytes(), JPEG)
        self.assertEqual(record["frame_id"], FRAME_ID)
        self.assertEqual(record["result"]["frame_id"], FRAME_ID)
        self.assertEqual(record["diagnostics"]["raw_target_count"], 7)
        self.assertEqual(len(record["diagnostics"]["targets"]), 7)
        self.assertEqual(record["jpeg_bytes"], len(JPEG))

    def test_no_detections_returns_empty_array(self):
        service, _, _, _ = make_service([], [])
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(service))
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"
        request = Request(base + "/detect", data=JPEG, headers={
            "Content-Type": "image/jpeg", "X-Frame-Id": FRAME_ID,
            "X-Image-Width": "640", "X-Image-Height": "480"})
        with urlopen(request, timeout=5) as response:
            result = json.loads(response.read())
        self.assertEqual(result["detections"], [])
        self.assertEqual(set(result), {"protocol", "frame_id", "model", "ms", "detections"})

    def test_detection_cap_and_score_order(self):
        count = JJT_MAX_DETECTIONS + 5
        rows = [{"label": "block_red", "confidence": 0.99 - index * 0.005,
                 "bbox": [10, 10, 100, 100]} for index in range(count)]
        faces = [candidate([[20, 20], [90, 20], [90, 90], [20, 90]], (55, 55)) for _ in rows]
        service, _, _, _ = make_service(rows, faces)
        result = service.jjt_detect(FRAME_ID, JPEG, 640, 480)
        self.assertEqual(len(result["detections"]), JJT_MAX_DETECTIONS)
        self.assertEqual(result["detections"], sorted(result["detections"],
                                                       key=lambda item: item["score"], reverse=True))

    def test_health_not_ready_without_top_face(self):
        service = VisionService(FrameStore("cam-test", max_age_ms=0),
                                Detector(FakeBackend([]), MAPPING))
        code, health = service.jjt_health()
        self.assertEqual(code, 503)
        self.assertFalse(health["ready"])
        with self.assertRaises(ModelError):
            service.jjt_detect(FRAME_ID, JPEG, 640, 480)

    def test_request_validation_errors(self):
        cases = [
            (dict(content_type="application/json"), 415),
            (dict(frame_id="ABC" + FRAME_ID[3:]), 400),
            (dict(width=639), 400),
            (dict(body=b"not-a-jpeg"), 400),
            (dict(body=b""), 400),
        ]
        for kwargs, expected in cases:
            with self.subTest(expected=expected, kwargs={k: v for k, v in kwargs.items() if k != "body"}):
                status, error = self.detect_request(**kwargs)
                self.assertEqual(status, expected)
                self.assertEqual(set(error), {"protocol", "error"})
                self.assertEqual(error["protocol"], JJT_PROTOCOL)

    def test_missing_headers_and_large_length(self):
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        connection.putrequest("POST", "/detect")
        connection.putheader("Content-Type", "image/jpeg")
        connection.putheader("X-Frame-Id", FRAME_ID)
        connection.putheader("X-Image-Width", "640")
        connection.putheader("X-Image-Height", "480")
        connection.endheaders()
        response = connection.getresponse()
        self.assertEqual(response.status, 411)
        self.assertEqual(response.getheader("Connection").lower(), "close")
        self.assertIn("error", json.loads(response.read()))
        connection.close()

        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        connection.putrequest("POST", "/detect")
        connection.putheader("Content-Type", "image/jpeg")
        connection.putheader("X-Frame-Id", FRAME_ID)
        connection.putheader("X-Image-Width", "640")
        connection.putheader("X-Image-Height", "480")
        connection.putheader("Content-Length", str(JJT_MAX_JPEG_BYTES + 1))
        connection.endheaders()
        response = connection.getresponse()
        self.assertEqual(response.status, 413)
        self.assertEqual(response.getheader("Connection").lower(), "close")
        self.assertIn("error", json.loads(response.read()))
        connection.close()

    def test_methods_and_unknown_path(self):
        self.assertEqual(self.request("GET", "/detect")[0], 405)
        self.assertEqual(self.request("PUT", "/health", body=b"")[0], 405)
        self.assertEqual(self.request("DELETE", "/detect")[0], 405)
        status, error = self.request("GET", "/not-a-protocol-path")
        self.assertEqual(status, 404)
        self.assertIn("error", error)

    def test_legacy_ready_remains_available(self):
        status, ready = self.request("GET", "/api/v1/ready")
        # health readiness does not depend on the cached camera frame
        self.assertEqual(status, 200)
        self.assertEqual(ready["status"], "ready")


if __name__ == "__main__":
    unittest.main()
