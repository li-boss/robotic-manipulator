"""Experimental color-top localization on the exact raw JPEG used by detection.

YOLO boxes identify candidate blocks. Three geometric methods produce pixel
candidates; this module does not calculate robot coordinates or motion.
"""
from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
from statistics import median
from time import perf_counter

ALGORITHM_VERSION = "top-face-adaptive-v6"


def diagonal_intersection(vertices: list[list[float]]) -> tuple[float, float]:
    """Intersection of diagonals 0-2 and 1-3 of a contour-ordered quadrilateral."""
    if len(vertices) != 4:
        raise ValueError("four vertices required")
    (ax, ay), (bx, by), (cx, cy), (dx, dy) = vertices
    rx, ry = cx - ax, cy - ay
    sx, sy = dx - bx, dy - by
    denominator = rx * sy - ry * sx
    if abs(denominator) < 1e-8:
        raise ValueError("degenerate quadrilateral diagonals")
    t = ((bx - ax) * sy - (by - ay) * sx) / denominator
    return ax + t * rx, ay + t * ry


class TopFaceMedianFilter:
    """Smooth nearby, uniquely matched candidates from consecutive detection results."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._previous = []
        self._frame_id = None
        self._published_at = -1

    def apply(self, result: dict):
        frame_id, published_at = result["frame_id"], result["captured_at"]
        repeated = frame_id == self._frame_id
        if published_at <= self._published_at and not repeated:
            return
        if published_at - self._published_at > 750:
            self.reset()
        current = [(target, target["top_face"]) for target in result["targets"]
                   if (target.get("top_face") or {}).get("status") == "candidate"]
        matches = [[index for index, (previous, _, _) in enumerate(self._previous)
                    if target["raw_label"] == previous["raw_label"]
                    and self._box_iou(target["bbox"], previous["bbox"]) >= .75]
                   for target, _ in current]
        counts = [0] * len(self._previous)
        for choices in matches:
            for index in choices:
                counts[index] += 1
        latest = []
        for (target, face), choices in zip(current, matches):
            sample = (face["candidate_point"]["x"], face["candidate_point"]["y"])
            samples = [sample]
            if len(choices) == 1 and counts[choices[0]] == 1:
                _, method, history = self._previous[choices[0]]
                x1, y1, x2, y2 = target["bbox"]
                radius = min(8, .06 * min(x2 - x1, y2 - y1))
                if method == face["method"] and all(math.dist(sample, p) <= radius for p in history):
                    samples = history if repeated else [*history[-4:], sample]
            latest.append((target, face["method"], samples))
            if len(samples) >= 3:
                xs, ys = zip(*samples)
                face["smoothed_candidate_point"] = {"x": round(median(xs), 3),
                                                    "y": round(median(ys), 3)}
                face["quality"]["median_frame_count"] = len(samples)
        if not repeated:
            self._previous = latest
            self._frame_id, self._published_at = frame_id, published_at

    @staticmethod
    def _box_iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        intersection = (max(0, min(ax2, bx2) - max(ax1, bx1)) *
                        max(0, min(ay2, by2) - max(ay1, by1)))
        return intersection / ((ax2 - ax1) * (ay2 - ay1) +
                               (bx2 - bx1) * (by2 - by1) - intersection)


class TopFaceLocator:
    """Conservative HSV/contour locator for one configured raw-camera view."""

    def __init__(self, config_path: str | Path):
        import cv2
        import numpy as np

        config_bytes = Path(config_path).read_bytes()
        config = json.loads(config_bytes.decode("utf-8"))
        if not isinstance(config.get("version"), str) or not config["version"].strip():
            raise ValueError("top-face config version is required")
        size = config.get("expected_image_size")
        if (not isinstance(size, list) or len(size) != 2 or
                any(type(v) is not int or v <= 0 for v in size)):
            raise ValueError("expected_image_size must be two positive integers")
        required = {"block_blue", "block_green", "block_red", "block_yellow"}
        if set(config.get("classes", {})) != required:
            raise ValueError("top-face config must define the four confirmed raw labels")
        for name, rule in config["classes"].items():
            if not rule.get("hue_ranges") or not all(
                    len(pair) == 2 and 0 <= pair[0] <= pair[1] <= 179
                    for pair in rule["hue_ranges"]):
                raise ValueError(f"invalid hue ranges for {name}")
            if not all(0 <= rule[key] <= 255 for key in ("saturation_min", "value_min")):
                raise ValueError(f"invalid saturation/value threshold for {name}")
            if "dim_value_min" in rule:
                dim_value_min = rule["dim_value_min"]
                if type(dim_value_min) is not int or not 0 <= dim_value_min <= rule["value_min"]:
                    raise ValueError(f"invalid dim value threshold for {name}")
        ranges = {"roi_expand_fraction": (0, .25),
                  "min_region_area_px": (1, 100000),
                  "min_region_fraction_of_box": (0, 1),
                  "max_second_component_ratio": (0, 1),
                  "min_region_box_margin_px": (0, 50),
                  "min_original_box_overlap": (0, 1),
                  "min_solidity": (0, 1), "max_quad_aspect_ratio": (1, 10),
                  "min_quad_iou": (0, 1), "min_quad_area_ratio": (0, 2),
                  "max_quad_area_ratio": (0, 2), "frame_border_margin_px": (0, 50)}
        for key, (low, high) in ranges.items():
            value = config.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"invalid top-face config {key}: {value}")
        if config["min_quad_area_ratio"] > config["max_quad_area_ratio"]:
            raise ValueError("inverted quadrilateral area ratio range")
        self.cv2, self.np, self.config = cv2, np, config
        self.config_sha256 = hashlib.sha256(config_bytes).hexdigest()
        self.algorithm_version = ALGORITHM_VERSION
        self.version = config["version"]
        self._opening = np.ones((3, 3), dtype=np.uint8)
        self._closing = np.ones((5, 5), dtype=np.uint8)

    def locate(self, jpeg: bytes, width: int, height: int,
               targets: list[dict]) -> tuple[list[dict], float]:
        started = perf_counter()
        image = self.cv2.imdecode(self.np.frombuffer(jpeg, dtype=self.np.uint8),
                                  self.cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (height, width):
            raise ValueError("top-face source JPEG does not match detection frame")
        results = self._locate_image(image, width, height, targets)
        return results, round((perf_counter() - started) * 1000, 3)

    def locate_image(self, image, targets: list[dict]) -> tuple[list[dict], float]:
        """Locate top faces in a BGR image already decoded by the caller."""
        started = perf_counter()
        height, width = image.shape[:2]
        results = self._locate_image(image, width, height, targets)
        return results, round((perf_counter() - started) * 1000, 3)

    def _locate_image(self, image, width, height, targets):
        hsv = self.cv2.cvtColor(image, self.cv2.COLOR_BGR2HSV)
        results = [self._locate_with_dim_retry(hsv, width, height, target) for target in targets]
        hulls = [self.cv2.convexHull(self.np.asarray(face["visible_contour"], dtype=self.np.float32))
                 if face["status"] == "candidate" else None for face in results]
        # Check the original set of candidates so a conflict between two claims
        # cannot hide another conflict with a third box.
        for first in range(len(targets)):
            for second in range(first + 1, len(targets)):
                if targets[first].get("raw_label") != targets[second].get("raw_label"):
                    continue
                a, b = results[first], results[second]
                qa, qb = hulls[first], hulls[second]
                if qa is None or qb is None:
                    continue
                overlap, _ = self.cv2.intersectConvexConvex(qa, qb)
                smaller = min(self.cv2.contourArea(qa), self.cv2.contourArea(qb))
                fraction = overlap / smaller if smaller > 0 else 0
                if fraction >= 0.25:
                    for item in (a, b):
                        item["status"] = "review"
                        item["reason"] = "same_color_target_assignment_ambiguous"
                        item["candidate_point"] = None
                        item["method"] = "visible_color_centroid_reference"
                        item["quality"]["level"] = None
                        item["quality"]["same_color_quad_overlap_fraction"] = round(fraction, 4)
        return results

    def _locate_with_dim_retry(self, hsv, width, height, target):
        face = self._locate_one(hsv, width, height, target)
        rule = self.config["classes"].get(target.get("raw_label"), {})
        dim_value_min = rule.get("dim_value_min")
        if dim_value_min is None or face["quality"]["level"] != "low":
            return face

        # Retry a weak center with the darker same-hue pixels. Only adopt a
        # fitted face that still contains the center supported by the first pass.
        retry = self._locate_one(hsv, width, height, target, value_min=dim_value_min)
        quad = retry["quad"]
        center = face["candidate_point"]
        if quad is not None and self.cv2.pointPolygonTest(
                self.np.asarray(quad, dtype=self.np.float32), (center["x"], center["y"]), False) >= 0:
            retry["quality"]["dim_retry"] = True
            return retry
        return face

    def _mask(self, hsv_crop, label: str, sample=None, quality=None, *, value_min=None):
        cv2, np = self.cv2, self.np
        rule = self.config["classes"][label]

        def segment(image, saturation, value):
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            for low_h, high_h in rule["hue_ranges"]:
                mask |= cv2.inRange(image, (low_h, saturation, value), (high_h, 255, 255))
            return mask

        saturation, value = rule["saturation_min"], rule["value_min"]
        if value_min is not None:
            value = value_min
        s_floor, v_floor = max(0, saturation - 24), max(0, value - 36)
        sample = hsv_crop if sample is None else sample
        pixels = sample[segment(sample, s_floor, v_floor) != 0]
        if len(pixels) >= 40:
            s_low, v_low = np.percentile(pixels[:, 1:], 30, axis=0)
            saturation = max(s_floor, min(saturation, int(s_low) - 12))
            value = max(v_floor, min(value, int(v_low) - 15))
        if quality is not None:
            quality["hsv_min_saturation"] = saturation
            quality["hsv_min_value"] = value
        mask = segment(hsv_crop, saturation, value)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._opening)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._closing)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._opening)

    def _isolate_upper_face(self, crop, component, contour, area_min, box_top, box_height):
        """Trim a lower same-hue face when a coherent brightness edge supports the split."""
        cv2, np = self.cv2, self.np
        value = crop[:, :, 2]
        pixels = value[component != 0]
        if np.ptp(pixels) < 24:
            return component, contour
        threshold, _ = cv2.threshold(pixels, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        bright = value > threshold
        for upper in (bright, ~bright):
            selected = cv2.bitwise_and(component, upper.astype(np.uint8) * 255)
            selected = cv2.morphologyEx(selected, cv2.MORPH_OPEN, self._opening)
            selected = cv2.morphologyEx(selected, cv2.MORPH_CLOSE, self._closing) & component
            parts, _ = cv2.findContours(selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not parts:
                continue
            largest = max(parts, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            original_area = cv2.contourArea(contour)
            retained = area / original_area
            if area < area_min or not .48 <= retained <= .98:
                continue
            if area < .85 * sum(map(cv2.contourArea, parts)):
                continue
            support = np.zeros_like(component)
            cv2.drawContours(support, [largest], -1, 255, -1)
            kept = (support & selected) != 0
            omitted = (component != 0) & ~kept
            keep_y, keep_x = np.nonzero(kept)
            drop_y, drop_x = np.nonzero(omitted)
            _, _, width, height = cv2.boundingRect(contour)
            small_trim = retained > .91
            if (drop_y.mean() - keep_y.mean() < (.16 if small_trim else .26) * height
                    or abs(drop_x.mean() - keep_x.mean()) > .28 * width
                    or (keep_y.mean() - box_top) / box_height > .59
                    or np.ptp(keep_x) < .72 * width
                    or abs(np.median(value[kept]) - np.median(value[omitted])) < 22):
                continue
            # Confirm the shared brightness edge in the original pixels.
            adjacent = cv2.dilate(kept.astype(np.uint8), self._opening) != 0
            seam = adjacent & omitted
            gradient = cv2.morphologyEx(value, cv2.MORPH_GRADIENT, self._opening)
            seam_columns = np.count_nonzero(np.any(seam & (gradient >= 12), axis=0))
            if seam_columns < (.60 if small_trim else .40) * width:
                continue
            if small_trim:
                before = original_area / cv2.contourArea(cv2.convexHull(contour))
                after = area / cv2.contourArea(cv2.convexHull(largest))
                if after < before + .02:
                    continue
            return support & selected, largest
        return component, contour

    def _locate_one(self, hsv, width: int, height: int, target: dict, *, value_min=None) -> dict:
        cv2, np = self.cv2, self.np
        result = {"status": "review", "reason": None, "coordinate_space": "raw_camera",
                  "method": None, "candidate_point": None, "visible_centroid": None,
                  "visible_contour": None, "quad": None, "quality": {
                      "threshold_version": self.version, "region_area_px": 0,
                      "level": None, "side_separated": False,
                      "component_count": 0, "touches_image_border": False,
                      "original_box_touches_image_border": False,
                      "roi_touches_image_border": False,
                      "color_region_touches_image_border": False,
                      "touches_original_box": False,
                      "quad_fitted": False}}

        def review(reason: str) -> dict:
            result["reason"] = reason
            if result["visible_centroid"] is not None:
                result["method"] = "visible_color_centroid_reference"
            return result

        expected = self.config.get("expected_image_size")
        if expected and [width, height] != expected:
            return review("image_size_mismatch")
        label = target.get("raw_label")
        if label not in self.config["classes"]:
            return review("unsupported_label")
        x1, y1, x2, y2 = (float(v) for v in target["bbox"])
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            return review("invalid_box")
        if x2 <= x1 or y2 <= y1:
            return review("invalid_box")
        expand = float(self.config["roi_expand_fraction"])
        dx, dy = expand * (x2 - x1), expand * (y2 - y1)
        left, top = max(0, math.floor(x1 - dx)), max(0, math.floor(y1 - dy))
        right, bottom = min(width, math.ceil(x2 + dx)), min(height, math.ceil(y2 + dy))
        if right <= left or bottom <= top:
            return review("invalid_box")
        result["quality"]["roi_xyxy"] = [left, top, right, bottom]
        result["quality"]["original_box_xyxy"] = [x1, y1, x2, y2]
        crop = hsv[top:bottom, left:right]
        bx1, by1 = max(0, math.floor(x1) - left), max(0, math.floor(y1) - top)
        bx2, by2 = min(right, math.ceil(x2)) - left, min(bottom, math.ceil(y2)) - top
        if bx1 >= bx2 or by1 >= by2:
            return review("invalid_box")
        quality = result["quality"]
        mask = self._mask(crop, label, crop[by1:by2, bx1:bx2], quality, value_min=value_min)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        area_min = max(float(self.config["min_region_area_px"]),
                       float(self.config["min_region_fraction_of_box"]) * (x2 - x1) * (y2 - y1))
        significant = [c for c in contours if cv2.contourArea(c) >= area_min]
        result["quality"]["component_count"] = len(significant)
        margin = int(self.config["frame_border_margin_px"])
        at_boundary = x1 <= margin or y1 <= margin or x2 >= width - margin or y2 >= height - margin
        result["quality"]["original_box_touches_image_border"] = at_boundary
        result["quality"]["roi_touches_image_border"] = (
            left == 0 or top == 0 or right == width or bottom == height)
        if not contours:
            return review("no_color_region")
        if not significant:
            return review("small_color_region")
        contour = significant[0]
        area = cv2.contourArea(contour)
        result["quality"]["region_area_px"] = round(area, 1)
        result["quality"]["region_fraction_of_box"] = round(area / ((x2 - x1) * (y2 - y1)), 4)
        component_mask = np.zeros(mask.shape, dtype=np.uint8)
        cv2.drawContours(component_mask, [contour], -1, 255, -1)
        component_mask &= mask
        visible, centroid = self._region_geometry(component_mask, contour, left, top)
        result.update(visible_contour=visible, visible_centroid=centroid)
        if len(significant) > 1:
            ratio = cv2.contourArea(significant[1]) / area
            result["quality"]["second_component_ratio"] = round(ratio, 4)
            if ratio >= float(self.config["max_second_component_ratio"]):
                return review("ambiguous_color_regions")
        region_x, region_y, region_w, region_h = cv2.boundingRect(contour)
        result["quality"]["color_region_touches_image_border"] = (
            left + region_x <= margin or top + region_y <= margin or
            left + region_x + region_w >= width - margin or
            top + region_y + region_h >= height - margin)
        quality["touches_image_border"] = quality["color_region_touches_image_border"]
        if quality["color_region_touches_image_border"]:
            return review("frame_boundary")
        roi_margins = [region_x, region_y,
                       mask.shape[1] - region_x - region_w,
                       mask.shape[0] - region_y - region_h]
        result["quality"]["region_roi_margins_px"] = roi_margins
        result["quality"]["touches_original_box"] = bool(
            region_x + left <= x1 or region_y + top <= y1 or
            region_x + region_w + left >= x2 or region_y + region_h + top >= y2)
        if min(roi_margins) < int(self.config["min_region_box_margin_px"]):
            return review("color_region_clipped_by_roi")
        # The expanded ROI may include a neighboring patch. Require most of
        # the selected connected component to belong to the original target.
        component_pixels = cv2.countNonZero(component_mask)
        overlap = cv2.countNonZero(component_mask[by1:by2, bx1:bx2])
        overlap_fraction = overlap / component_pixels if component_pixels else 0
        result["quality"]["original_box_overlap_fraction"] = round(overlap_fraction, 4)
        if overlap_fraction < float(self.config["min_original_box_overlap"]):
            return review("color_region_not_associated_with_original_box")
        face_mask, face_contour = self._isolate_upper_face(
            crop, component_mask, contour, area_min, y1 - top, y2 - y1)
        if face_contour is not contour:
            quality["side_separated"] = True
            contour = face_contour
            area = cv2.contourArea(contour)
            visible, centroid = self._region_geometry(face_mask, contour, left, top)
            result.update(visible_contour=visible, visible_centroid=centroid)
        quality["top_region_area_px"] = round(area, 1)
        relative_x = (centroid["x"] - x1) / (x2 - x1)
        relative_y = (centroid["y"] - y1) / (y2 - y1)
        result["quality"]["centroid_relative_to_box"] = [round(relative_x, 3), round(relative_y, 3)]
        if not (0.1 <= relative_x <= 0.9 and 0.05 <= relative_y <= 0.68):
            return review("color_region_outside_expected_top_zone")
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        solidity = area / hull_area if hull_area > 0 else 0
        result["quality"]["solidity"] = round(solidity, 4)
        rect = cv2.minAreaRect(contour)
        short, long = sorted(rect[1])
        if short <= 0 or long / short > 2.35:
            return review("top_shape_too_elongated")
        fill = area / (short * long)
        outline_mask = np.zeros_like(face_mask)
        cv2.drawContours(outline_mask, [contour], -1, 255, -1)
        color_coverage = cv2.countNonZero(face_mask) / cv2.countNonZero(outline_mask)
        quality["color_coverage"] = round(color_coverage, 4)
        # Severe occlusion, slivers and merged shapes can give plausible-looking
        # centers even when none of the three estimates is usable.
        if solidity < .76 or fill < .61 or color_coverage < .67:
            return review("nonconvex_or_occluded_color_region")
        quality["rect_fill"] = round(fill, 4)
        quality["rect_aspect_ratio"] = round(long / short, 4)
        if color_coverage < .90:
            reason = "insufficient_color_coverage"
        elif solidity < self.config["min_solidity"]:
            reason = "nonconvex_or_occluded_color_region"
        else:
            perimeter = cv2.arcLength(contour, True)
            for fraction in (0.025, 0.028):
                fit_quality = {}
                quad, reason = self._fit_quad(contour, outline_mask, fraction * perimeter, fit_quality)
                if quad is None:
                    continue
                candidate = self._candidate(result, contour, left, top, quad[0], "high",
                                            "quadrilateral_diagonal_intersection", quad[1])
                if candidate:
                    quality.update(fit_quality, quad_fitted=True, quad_epsilon_fraction=fraction)
                    return candidate
                reason = "quad_center_outside_region"
            quality.update(fit_quality)
        quality["quad_rejection_reason"] = reason
        if at_boundary:
            # When the box is clipped, require a complete fitted top. A weaker
            # estimate cannot tell an intact top from a partially visible one.
            return review("frame_boundary")
        if fill >= .73 and solidity >= .84 and color_coverage >= .83:
            candidate = self._candidate(result, contour, left, top, rect[0], "medium",
                                        "minimum_area_rotated_rectangle", cv2.boxPoints(rect))
            if candidate:
                return candidate
        point = (centroid["x"] - left, centroid["y"] - top)
        return (self._candidate(result, contour, left, top, point, "low", "color_region_moments")
                or review("center_outside_top_region"))

    def _region_geometry(self, mask, contour, left, top):
        cv2 = self.cv2
        moments = cv2.moments(mask, binaryImage=True)
        centroid = {"x": round(left + moments["m10"] / moments["m00"], 3),
                    "y": round(top + moments["m01"] / moments["m00"], 3)}
        visible = cv2.approxPolyDP(contour, .008 * cv2.arcLength(contour, True), True)
        return [[int(x + left), int(y + top)] for x, y in visible.reshape(-1, 2)], centroid

    def _fit_quad(self, contour, contour_mask, epsilon, quality):
        cv2, np = self.cv2, self.np
        quad_local = cv2.approxPolyDP(contour, epsilon, True)
        if len(quad_local) != 4 or not cv2.isContourConvex(quad_local):
            return None, "quad_unreliable"
        vertices = quad_local.reshape(4, 2).astype(float)
        edges = [float(np.linalg.norm(vertices[(i + 1) % 4] - vertices[i]))
                 for i in range(4)]
        axis_a = (edges[0] + edges[2]) / 2
        axis_b = (edges[1] + edges[3]) / 2
        aspect = max(axis_a, axis_b) / min(axis_a, axis_b) if min(axis_a, axis_b) > 0 else float("inf")
        quality["quad_aspect_ratio"] = round(aspect, 4)
        if aspect > float(self.config["max_quad_aspect_ratio"]):
            return None, "top_shape_too_elongated"
        area = cv2.contourArea(contour)
        quad_area = cv2.contourArea(quad_local)
        area_ratio = quad_area / area if area > 0 else 0
        quality["quad_area_ratio"] = round(area_ratio, 4)
        if not (float(self.config["min_quad_area_ratio"]) <= area_ratio <=
                float(self.config["max_quad_area_ratio"])):
            return None, "quad_boundary_mismatch"
        quad_mask = np.zeros_like(contour_mask)
        cv2.drawContours(quad_mask, [quad_local], -1, 255, -1)
        intersection = cv2.countNonZero(cv2.bitwise_and(contour_mask, quad_mask))
        union = cv2.countNonZero(cv2.bitwise_or(contour_mask, quad_mask))
        quad_iou = intersection / union if union else 0
        quality["quad_iou"] = round(quad_iou, 4)
        if quad_iou < float(self.config["min_quad_iou"]):
            return None, "quad_boundary_mismatch"
        try:
            return (diagonal_intersection(vertices.tolist()), vertices), None
        except ValueError:
            return None, "degenerate_quad"

    def _candidate(self, result, contour, left, top, point, level, method, outline=None):
        x, y = map(float, point)
        if self.cv2.pointPolygonTest(contour, (x, y), False) < 0:
            return None
        result.update(status="candidate", reason=None, method=method,
                      candidate_point={"x": round(x + left, 3), "y": round(y + top, 3)})
        result["quality"]["level"] = level
        if outline is not None:
            field = "quad" if level == "high" else "rotated_rect"
            result[field] = [[round(float(px) + left, 3), round(float(py) + top, 3)]
                             for px, py in outline]
        return result
