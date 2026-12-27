#!/usr/bin/env python3
"""640x480 camera / 2000x2000 screen target-tracking simulation.

The screen is the Z=0 plane (one model unit per screen pixel).  The camera is
at (0, 0, CAMERA_DISTANCE), and yaw/pitch rotate its optical axis.  The bright
10x10 target is projected by a pinhole camera; it is *not* drawn at a fixed
camera-pixel size. Press 1--6 to change target motion, q or Escape to quit.

Run normally for the interactive display, or use --headless / --self-test.
Requires: numpy and opencv-python.
"""
from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


# Camera and screen specification
CAM_W, CAM_H = 640, 480
SCREEN_SIZE = 2000.0
TARGET_SIZE = 10.0
FPS = 30.0
FOV_H_DEG, FOV_V_DEG = 4.0, 3.0
FX = (CAM_W / 2.0) / math.tan(math.radians(FOV_H_DEG / 2.0))
FY = (CAM_H / 2.0) / math.tan(math.radians(FOV_V_DEG / 2.0))
CX, CY = CAM_W / 2.0, CAM_H / 2.0

# At this distance a screen-plane unit at the optical axis subtends about one
# camera pixel.  The screen is deliberately wider than the narrow 4-degree FOV.
CAMERA_DISTANCE = FX
MAX_PAN_SPEED_DEG_S = 5.0
MAX_TILT_SPEED_DEG_S = 5.0
# The specification permits 5-10 deg/s. Acquisition uses the 10 deg/s upper
# limit; once locked, tracking returns to the more conservative 5 deg/s limit.
SEARCH_PAN_SPEED_DEG_S = 10.0
SEARCH_TILT_SPEED_DEG_S = 10.0


def clamp_step(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def angle_wrap_deg(value: float) -> float:
    """Return a signed angle in [-180, 180)."""
    return (value + 180.0) % 360.0 - 180.0


@dataclass
class Gimbal:
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Camera right, up, forward axes in screen/world coordinates.

        Positive yaw looks right; positive pitch looks up. At zero angles the
        camera faces the screen along world -Z, with +X right and +Y up.
        """
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        forward = np.array((math.sin(yaw) * math.cos(pitch),
                            math.sin(pitch),
                            -math.cos(yaw) * math.cos(pitch)))
        right = np.array((math.cos(yaw), 0.0, math.sin(yaw)))
        up = np.cross(right, forward)
        return right, up, forward

    def move_toward(self, desired_yaw: float, desired_pitch: float, dt: float,
                    pan_limit: float = MAX_PAN_SPEED_DEG_S,
                    tilt_limit: float = MAX_TILT_SPEED_DEG_S) -> None:
        self.yaw_deg += clamp_step(angle_wrap_deg(desired_yaw - self.yaw_deg),
                                   pan_limit * dt)
        self.pitch_deg += clamp_step(desired_pitch - self.pitch_deg,
                                     tilt_limit * dt)

    def apply_image_error(self, error_x: float, error_y: float, dt: float) -> None:
        # atan(error/focal length) is exact for the pinhole model, unlike a
        # constant degrees-per-pixel approximation at large image offsets.
        self.move_toward(self.yaw_deg + math.degrees(math.atan2(error_x, FX)),
                         self.pitch_deg + math.degrees(math.atan2(error_y, FY)), dt)


class TargetMotion:
    """All velocities and path parameters use screen units and seconds."""
    MODES = ("STRAIGHT", "CIRCULAR", "FIGURE_8", "RANDOM", "SINUSOIDAL", "SPIRAL")

    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = random.Random(seed)
        self.mode = "RANDOM"
        self.t = self.rng.uniform(0.0, 10.0)
        # The default target is genuinely random, as required for an
        # acquisition demonstration. It is often initially outside the FOV.
        self.x = self.rng.uniform(TARGET_SIZE / 2.0, SCREEN_SIZE - TARGET_SIZE / 2.0)
        self.y = self.rng.uniform(TARGET_SIZE / 2.0, SCREEN_SIZE - TARGET_SIZE / 2.0)
        random_heading = self.rng.uniform(0.0, 2.0 * math.pi)
        random_speed = self.rng.uniform(120.0, 220.0)
        self.vx = random_speed * math.cos(random_heading)
        self.vy = random_speed * math.sin(random_heading)

    def update(self, dt: float) -> tuple[float, float]:
        self.t += dt
        if self.mode == "STRAIGHT":
            # A true diagonal straight line that reverses cleanly at the edges.
            # The earlier independent sine waves made this a curved path.
            phase = (self.t / 14.0) % 2.0
            progress = phase if phase <= 1.0 else 2.0 - phase
            self.x = 150.0 + 1700.0 * progress
            self.y = 350.0 + 1300.0 * progress
        elif self.mode == "CIRCULAR":
            self.x = 1000.0 + 600.0 * math.cos(2.0 * math.pi * self.t / 12.0)
            self.y = 1000.0 + 600.0 * math.sin(2.0 * math.pi * self.t / 12.0)
        elif self.mode == "FIGURE_8":
            self.x = 1000.0 + 750.0 * math.sin(2.0 * math.pi * self.t / 16.0)
            self.y = 1000.0 + 450.0 * math.sin(4.0 * math.pi * self.t / 16.0)
        elif self.mode == "SINUSOIDAL":
            self.x = 1000.0 + 820.0 * math.sin(2.0 * math.pi * self.t / 18.0)
            self.y = 1000.0 + 500.0 * math.sin(2.0 * math.pi * self.t / 6.0)
        elif self.mode == "SPIRAL":
            # Repeating expanding/contracting spiral, contained in the screen.
            phase = (self.t % 18.0) / 18.0
            radius = 80.0 + 800.0 * (1.0 - abs(2.0 * phase - 1.0))
            angle = 2.0 * math.pi * 3.0 * self.t / 18.0
            self.x = 1000.0 + radius * math.cos(angle)
            self.y = 1000.0 + radius * math.sin(angle)
        else:  # RANDOM
            # Correlated random walk: random acceleration continuously bends
            # the path instead of creating long straight lines and reflections.
            ax = self.rng.uniform(-900.0, 900.0)
            ay = self.rng.uniform(-900.0, 900.0)
            soft_edge = 180.0
            inward_push = 2200.0
            if self.x < soft_edge:
                ax += inward_push * (soft_edge - self.x) / soft_edge
            elif self.x > SCREEN_SIZE - soft_edge:
                ax -= inward_push * (self.x - (SCREEN_SIZE - soft_edge)) / soft_edge
            if self.y < soft_edge:
                ay += inward_push * (soft_edge - self.y) / soft_edge
            elif self.y > SCREEN_SIZE - soft_edge:
                ay -= inward_push * (self.y - (SCREEN_SIZE - soft_edge)) / soft_edge
            self.vx += ax * dt
            self.vy += ay * dt
            speed = math.hypot(self.vx, self.vy)
            if speed > 260.0:
                self.vx *= 260.0 / speed
                self.vy *= 260.0 / speed
            elif speed < 90.0:
                heading = math.atan2(self.vy, self.vx) if speed > 1e-6 else self.rng.uniform(0.0, 2.0 * math.pi)
                self.vx, self.vy = 90.0 * math.cos(heading), 90.0 * math.sin(heading)
            self.x += self.vx * dt
            self.y += self.vy * dt
            margin = TARGET_SIZE / 2.0
            # Last-resort safety clamp. The soft-edge steering normally turns
            # the target inward before it reaches a boundary.
            if self.x < margin:
                self.x = margin; self.vx = abs(self.vx) + 30.0
            elif self.x > SCREEN_SIZE - margin:
                self.x = SCREEN_SIZE - margin; self.vx = -abs(self.vx) - 30.0
            if self.y < margin:
                self.y = margin; self.vy = abs(self.vy) + 30.0
            elif self.y > SCREEN_SIZE - margin:
                self.y = SCREEN_SIZE - margin; self.vy = -abs(self.vy) - 30.0
        return self.x, self.y


class CameraModel:
    position = np.array((0.0, 0.0, CAMERA_DISTANCE))

    @staticmethod
    def project(points_world: np.ndarray, gimbal: Gimbal,
                jitter_deg: tuple[float, float] = (0.0, 0.0)) -> Optional[np.ndarray]:
        """Project Nx3 points. Returns camera pixels, or None behind camera."""
        view = Gimbal(gimbal.yaw_deg + jitter_deg[0], gimbal.pitch_deg + jitter_deg[1])
        right, up, forward = view.basis()
        relative = points_world - CameraModel.position
        x = relative @ right
        y = relative @ up
        z = relative @ forward
        if np.any(z <= 1e-6):
            return None
        return np.column_stack((CX + FX * x / z, CY - FY * y / z))

    @staticmethod
    def target_corners(screen_x: float, screen_y: float) -> np.ndarray:
        x, y = screen_x - SCREEN_SIZE / 2.0, screen_y - SCREEN_SIZE / 2.0
        h = TARGET_SIZE / 2.0
        return np.array(((x - h, y - h, 0.0), (x + h, y - h, 0.0),
                         (x + h, y + h, 0.0), (x - h, y + h, 0.0)))

    @staticmethod
    def image_footprint(gimbal: Gimbal) -> Optional[np.ndarray]:
        """Screen-plane intersections of the four image-corner rays.

        This is used only in the left-hand screen panel, to make the relation
        between the moving screen target and the camera feed visible.
        """
        right, up, forward = gimbal.basis()
        corners = ((0.0, 0.0), (CAM_W - 1.0, 0.0),
                   (CAM_W - 1.0, CAM_H - 1.0), (0.0, CAM_H - 1.0))
        hits = []
        for u, v in corners:
            direction = forward + ((u - CX) / FX) * right - ((v - CY) / FY) * up
            if abs(direction[2]) < 1e-9:
                return None
            scale = -CAMERA_DISTANCE / direction[2]
            if scale <= 0:
                return None
            hits.append(CameraModel.position + scale * direction)
        return np.asarray(hits)


class FrameSimulator:
    """Camera-feed disturbances; the left screen panel remains ground truth."""
    def __init__(self, seed: Optional[int] = None, salt_pepper_density: float = 0.05,
                 gaussian_std: float = 7.0, haze: float = 0.72) -> None:
        self.rng = np.random.default_rng(seed)
        # Both salt and pepper use this density: 5% + 5% = approximately 10%
        # total impulse noise, matching the reference specification.
        self.salt_pepper_density = salt_pepper_density
        self.gaussian_std = gaussian_std       # below the specified 20-pixel max
        self.haze = haze
        self.jitter_enabled = True
        self.salt_pepper_enabled = True
        self.gaussian_enabled = True
        self.poisson_enabled = False
        self.haze_enabled = True

    def noise_label(self) -> str:
        labels = []
        if self.salt_pepper_enabled: labels.append("S&P 10%")
        if self.gaussian_enabled: labels.append(f"Gaussian sigma={self.gaussian_std:.0f}")
        if self.poisson_enabled: labels.append("Poisson")
        if self.haze_enabled: labels.append("Haze")
        if self.jitter_enabled: labels.append("Jitter +/-20px")
        return ", ".join(labels) if labels else "None"

    def render(self, target_x: float, target_y: float, gimbal: Gimbal) -> tuple[np.ndarray, Optional[np.ndarray]]:
        # Jitter is an optical pointing disturbance. It affects the image but
        # not the commanded gimbal orientation.
        jitter = (float(self.rng.uniform(-0.125, 0.125)), float(self.rng.uniform(-0.094, 0.094))) if self.jitter_enabled else (0.0, 0.0)
        poly = CameraModel.project(CameraModel.target_corners(target_x, target_y), gimbal, jitter)
        frame = np.full((CAM_H, CAM_W, 3), 18, dtype=np.uint8)
        if poly is not None:
            p = np.rint(poly).astype(np.int32)
            if cv2.contourArea(p.reshape(-1, 1, 2)) > 0:
                cv2.fillConvexPoly(frame, p, (255, 255, 255), lineType=cv2.LINE_AA)
        # Atmospheric attenuation affects the optical image; sensor noise is
        # injected after it, immediately before OpenCV processes the camera feed.
        if self.haze_enabled:
            frame = cv2.convertScaleAbs(frame, alpha=self.haze, beta=12)
        if self.gaussian_enabled:
            gaussian = self.rng.normal(0.0, self.gaussian_std, frame.shape)
            frame = np.clip(frame.astype(np.float32) + gaussian, 0, 255).astype(np.uint8)
        if self.poisson_enabled:
            # Shot-noise approximation; source intensity remains in [0, 255].
            frame = np.clip(self.rng.poisson(frame.astype(np.float32)) / 1.0, 0, 255).astype(np.uint8)
        n = int(self.salt_pepper_density * CAM_W * CAM_H)
        if self.salt_pepper_enabled and n:
            ys = self.rng.integers(0, CAM_H, n); xs = self.rng.integers(0, CAM_W, n)
            frame[ys, xs] = 255
            ys = self.rng.integers(0, CAM_H, n); xs = self.rng.integers(0, CAM_W, n)
            frame[ys, xs] = 0
        return frame, poly


@dataclass
class Detection:
    center: tuple[float, float]
    area: int
    score: float


class BrightTargetDetector:
    """Threshold, remove impulse noise, then select a compact bright blob.

    A predicted image position gates candidates after lock; acquisition instead
    needs several consistent detections before declaring lock.
    """
    def detect(self, frame: np.ndarray, predicted: Optional[tuple[float, float]]) -> Optional[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        binary = cv2.inRange(gray, 175, 255)
        binary = cv2.medianBlur(binary, 3)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels, stats, cents = cv2.connectedComponentsWithStats(binary, 8)
        candidates: list[Detection] = []
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            if not (9 <= area <= 900 and 2 <= w <= 40 and 2 <= h <= 40):
                continue
            fill = area / float(w * h)
            aspect = min(w, h) / max(w, h)
            if fill < 0.55 or aspect < 0.35:
                continue
            cx, cy = map(float, cents[label])
            distance = math.hypot(cx - predicted[0], cy - predicted[1]) if predicted else 0.0
            if predicted is not None and distance > 70.0:
                continue
            score = 2.0 * fill + aspect - (distance / 70.0 if predicted else 0.0)
            candidates.append(Detection((cx, cy), int(area), score))
        return max(candidates, key=lambda c: c.score, default=None)


class Tracker:
    def __init__(self) -> None:
        self.gimbal = Gimbal()
        self.state = "SCANNING"
        self.confirmations = 0
        self.misses = 0
        self.last_center: Optional[tuple[float, float]] = None
        self.acquisition_center: Optional[tuple[float, float]] = None
        # A camera image covers +/-2 degrees. These seven centres, two degrees
        # apart, cover the +/-6.23-degree screen extent without the gaps in a
        # 3x3 scan. The sequence starts at boresight then expands outward.
        edge = math.degrees(math.atan2(SCREEN_SIZE / 2.0, CAMERA_DISTANCE))
        scan_axis = tuple(np.linspace(-edge, edge, 7))
        cells = [(yaw, pitch) for pitch in scan_axis for yaw in scan_axis]
        self.scan_waypoints = [(0.0, 0.0)] + sorted(
            (cell for cell in cells if cell != (0.0, 0.0)),
            key=lambda cell: (max(abs(cell[0]), abs(cell[1])), math.atan2(cell[1], cell[0]))
        )
        self.scan_index = 0
        # Three initial frames permit immediate centre acquisition. Subsequent
        # scan cells advance as soon as they are reached, avoiding dead time.
        self.initial_dwell_frames = 3
        self.scan_dwell_remaining = self.initial_dwell_frames

    def update(self, detection: Optional[Detection], dt: float) -> None:
        if self.state == "SCANNING":
            # Hold position after a candidate is found. This makes the next two
            # frames a genuine confirmation instead of comparing unrelated
            # blobs while the camera is sweeping across the screen.
            if detection:
                if self.acquisition_center is None:
                    self.acquisition_center = detection.center
                    self.confirmations = 1
                else:
                    distance = math.hypot(detection.center[0] - self.acquisition_center[0],
                                          detection.center[1] - self.acquisition_center[1])
                    if distance <= 45.0:
                        self.confirmations += 1
                    else:
                        self.acquisition_center = detection.center
                        self.confirmations = 1
                self.last_center = detection.center
            else:
                self.confirmations = 0
                self.acquisition_center = None

            if self.confirmations >= 3:
                self.state = "TRACKING"; self.misses = 0
                self.last_center = self.acquisition_center
                return

            # Do not pan during candidate confirmation. Otherwise dwell at
            # each scan cell before smoothly moving to the next one.
            if self.acquisition_center is None:
                desired_yaw, desired_pitch = self.scan_waypoints[self.scan_index]
                self.gimbal.move_toward(desired_yaw, desired_pitch, dt,
                                        SEARCH_PAN_SPEED_DEG_S, SEARCH_TILT_SPEED_DEG_S)
                at_waypoint = (abs(angle_wrap_deg(desired_yaw - self.gimbal.yaw_deg)) < 0.03 and
                               abs(desired_pitch - self.gimbal.pitch_deg) < 0.03)
                if at_waypoint:
                    if self.scan_index == 0 and self.scan_dwell_remaining > 1:
                        self.scan_dwell_remaining -= 1
                    else:
                        self.scan_index = (self.scan_index + 1) % len(self.scan_waypoints)
        else:
            if detection:
                ex, ey = detection.center[0] - CX, CY - detection.center[1]
                self.gimbal.apply_image_error(ex, ey, dt)
                self.last_center = detection.center; self.misses = 0
            else:
                self.misses += 1
                if self.misses >= 10:
                    self.state = "SCANNING"; self.confirmations = 0; self.last_center = None
                    self.acquisition_center = None


def screen_to_panel(points: np.ndarray, panel_size: int) -> np.ndarray:
    """Convert world screen-plane points to top-left-origin display pixels."""
    scale = panel_size / SCREEN_SIZE
    x = (points[:, 0] + SCREEN_SIZE / 2.0) * scale
    y = (SCREEN_SIZE / 2.0 - points[:, 1]) * scale
    return np.rint(np.column_stack((x, y))).astype(np.int32)


def make_dashboard(target_x: float, target_y: float, gimbal: Gimbal,
                   camera_view: np.ndarray, detection: Optional[Detection], state: str,
                   mode: str, tracking_error: Optional[float],
                   centroid_error: Optional[float], frame_number: int) -> np.ndarray:
    """Build the side-by-side screen simulation and final camera-output view."""
    panel_w, panel_h = 640, 540
    screen = np.full((panel_h, panel_w, 3), (24, 25, 30), dtype=np.uint8)
    cv2.rectangle(screen, (0, 0), (panel_w - 1, 34), (49, 68, 89), -1)
    # The physical 2000x2000 screen is letterboxed to 480x480 pixels here.
    origin_x, origin_y, draw_size = 80, 40, 480
    cv2.rectangle(screen, (origin_x, origin_y), (origin_x + draw_size, origin_y + draw_size), (130, 130, 130), 1)
    footprint = CameraModel.image_footprint(gimbal)
    if footprint is not None:
        p = screen_to_panel(footprint, draw_size)
        p[:, 0] += origin_x; p[:, 1] += origin_y
        cv2.polylines(screen, [p], True, (0, 180, 255), 1, cv2.LINE_AA)
    tx = origin_x + int(round(target_x * draw_size / SCREEN_SIZE))
    ty = origin_y + int(round((SCREEN_SIZE - target_y) * draw_size / SCREEN_SIZE))
    # The drawn minimum is enlarged only for visibility; the camera renderer
    # above still uses the exact 10x10 physical target dimensions.
    target_draw = max(3, int(round(TARGET_SIZE * draw_size / SCREEN_SIZE)))
    cv2.rectangle(screen, (tx - target_draw, ty - target_draw), (tx + target_draw, ty + target_draw), (255, 255, 255), -1)
    cv2.putText(screen, "SCREEN  |  GROUND TRUTH", (16, 23), cv2.FONT_HERSHEY_SIMPLEX, .53, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(screen, "Orange: camera FOV     1-6: path     Q: quit", (18, 534), cv2.FONT_HERSHEY_SIMPLEX, .40, (185, 185, 185), 1, cv2.LINE_AA)

    camera = np.full((panel_h, panel_w, 3), (24, 25, 30), dtype=np.uint8)
    cv2.rectangle(camera, (0, 0), (panel_w - 1, 34), (49, 68, 89), -1)
    camera[40:40 + CAM_H, 0:CAM_W] = camera_view
    if detection:
        c = (int(round(detection.center[0])), int(round(detection.center[1])) + 40)
        cv2.drawMarker(camera, c, (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
    cv2.line(camera, (int(CX) - 8, int(CY) + 40), (int(CX) + 8, int(CY) + 40), (255, 255, 0), 1)
    cv2.line(camera, (int(CX), int(CY) + 32), (int(CX), int(CY) + 48), (255, 255, 0), 1)
    state_colour = (75, 220, 75) if state == "TRACKING" else (0, 190, 255)
    cv2.putText(camera, "CAMERA FEED  |  OPENCV TRACKER", (16, 23), cv2.FONT_HERSHEY_SIMPLEX, .53, (255, 255, 255), 1, cv2.LINE_AA)
    # These two errors are deliberately distinct: centroid error assesses
    # detector accuracy; tracking error is the target's distance from boresight.
    tracking_text = "--" if tracking_error is None else f"{tracking_error:5.2f} px"
    centroid_text = "--" if centroid_error is None else f"{centroid_error:4.2f} px"
    cv2.rectangle(camera, (348, 457), (633, 516), (18, 18, 18), -1)
    cv2.putText(camera, f"TRACKING ERROR  {tracking_text}", (360, 479), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(camera, f"CENTROID ERROR  {centroid_text}", (360, 501), cv2.FONT_HERSHEY_SIMPLEX, .40, (100, 255, 100), 1, cv2.LINE_AA)
    cv2.putText(camera, f"{state}  |  {mode}  |  Frame {frame_number}", (14, 535), cv2.FONT_HERSHEY_SIMPLEX, .44, state_colour, 1, cv2.LINE_AA)
    return np.hstack((screen, camera))


def run_simulation(seconds: float, show: bool, seed: Optional[int] = None,
                   mode: Optional[str] = None, centered_start: bool = False) -> dict[str, float]:
    noise_seed = None if seed is None else seed + 1
    target, simulator, detector, tracker = TargetMotion(seed), FrameSimulator(noise_seed), BrightTargetDetector(), Tracker()
    if mode is not None:
        if mode not in TargetMotion.MODES:
            raise ValueError(f"Unknown target mode: {mode}")
        target.mode = mode
    if centered_start:
        target.t = 0.0
        target.x = target.y = SCREEN_SIZE / 2.0
    dt = 1.0 / FPS
    total = found = locked = 0
    errors: list[float] = []
    centroid_errors: list[float] = []
    started = time.monotonic()
    while total < round(seconds * FPS):
        tx, ty = target.update(dt)
        frame, truth_poly = simulator.render(tx, ty, tracker.gimbal)
        # Gate both a locked track and the second/third acquisition samples.
        predicted = (tracker.last_center if tracker.state == "TRACKING"
                     else tracker.acquisition_center)
        detection = detector.detect(frame, predicted)
        if detection:
            found += 1
        prior_yaw, prior_pitch = tracker.gimbal.yaw_deg, tracker.gimbal.pitch_deg
        prior_state = tracker.state
        tracker.update(detection, dt)
        pan_cap = SEARCH_PAN_SPEED_DEG_S if prior_state == "SCANNING" else MAX_PAN_SPEED_DEG_S
        tilt_cap = SEARCH_TILT_SPEED_DEG_S if prior_state == "SCANNING" else MAX_TILT_SPEED_DEG_S
        assert abs(tracker.gimbal.yaw_deg - prior_yaw) <= pan_cap * dt + 1e-9
        assert abs(tracker.gimbal.pitch_deg - prior_pitch) <= tilt_cap * dt + 1e-9
        truth_center = tuple(np.mean(truth_poly, axis=0)) if truth_poly is not None else None
        tracking_error = None
        centroid_error = None
        if detection:
            tracking_error = math.hypot(detection.center[0] - CX, detection.center[1] - CY)
            if truth_center is not None:
                centroid_error = math.hypot(detection.center[0] - truth_center[0], detection.center[1] - truth_center[1])
                centroid_errors.append(centroid_error)
        if tracker.state == "TRACKING" and detection:
            locked += 1; errors.append(tracking_error)
        if show:
            dashboard = make_dashboard(tx, ty, tracker.gimbal, frame, detection, tracker.state, target.mode,
                                       tracking_error, centroid_error, total + 1)
            cv2.imshow("FSOC - Screen and camera simulation (1-6 mode, q/Esc quit)", dashboard)
            key = cv2.waitKey(max(1, int(1000 / FPS))) & 0xFF
            if key in (ord("q"), 27): break
            if key in tuple(ord(str(i)) for i in range(1, 7)):
                target.mode = TargetMotion.MODES[key - ord("1")]
            elif key == ord("s"):
                simulator.salt_pepper_enabled = not simulator.salt_pepper_enabled
            elif key == ord("g"):
                simulator.gaussian_enabled = not simulator.gaussian_enabled
            elif key == ord("p"):
                simulator.poisson_enabled = not simulator.poisson_enabled
            elif key == ord("h"):
                simulator.haze_enabled = not simulator.haze_enabled
            elif key == ord("j"):
                simulator.jitter_enabled = not simulator.jitter_enabled
        total += 1
    if show: cv2.destroyAllWindows()
    return {"frames": total, "detections": found, "locked_frames": locked,
            "mean_locked_error_px": float(np.mean(errors)) if errors else float("nan"),
            "max_locked_error_px": float(np.max(errors)) if errors else float("nan"),
            "mean_centroid_error_px": float(np.mean(centroid_errors)) if centroid_errors else float("nan"),
            "runtime_s": time.monotonic() - started}


def self_test() -> None:
    """Deterministic geometry, size, detection, speed-limit and runtime tests."""
    g = Gimbal()
    center = CameraModel.project(np.array(((0.0, 0.0, 0.0),)), g)[0]
    assert np.allclose(center, (CX, CY), atol=1e-9)
    # Positive yaw moves the centered target to the left in the image.
    left = CameraModel.project(np.array(((0.0, 0.0, 0.0),)), Gimbal(1.0, 0.0))[0]
    assert left[0] < CX
    # At boresight and CAMERA_DISTANCE=FX, a 10-unit target measures 10px.
    p = CameraModel.project(CameraModel.target_corners(1000.0, 1000.0), g)
    assert abs((p[:, 0].max() - p[:, 0].min()) - TARGET_SIZE) < 1e-6
    # It grows when the camera is closer: verifies non-constant apparent size.
    saved = CameraModel.position.copy()
    CameraModel.position = np.array((0.0, 0.0, CAMERA_DISTANCE / 2.0))
    near = CameraModel.project(CameraModel.target_corners(1000.0, 1000.0), g)
    CameraModel.position = saved
    assert (near[:, 0].max() - near[:, 0].min()) > 1.9 * TARGET_SIZE
    blank = np.full((CAM_H, CAM_W, 3), 18, dtype=np.uint8)
    assert BrightTargetDetector().detect(blank, None) is None
    # Every path remains on the 2000x2000 screen over a long (20 second) run.
    for mode in TargetMotion.MODES:
        motion = TargetMotion(19); motion.mode = mode
        for _ in range(600):
            x, y = motion.update(1.0 / FPS)
            assert TARGET_SIZE / 2.0 <= x <= SCREEN_SIZE - TARGET_SIZE / 2.0
            assert TARGET_SIZE / 2.0 <= y <= SCREEN_SIZE - TARGET_SIZE / 2.0
    report = run_simulation(4.0, False, seed=7, mode="FIGURE_8", centered_start=True)
    assert report["frames"] == 120 and report["detections"] > 50
    assert report["mean_centroid_error_px"] < 3.0
    print("SELF-TEST PASSED", report)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="run without a display")
    parser.add_argument("--seconds", type=float, default=120.0,
                        help="simulation duration in seconds (default: 120)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        report = run_simulation(args.seconds, not args.headless)
        print("Simulation report:", report)


if __name__ == "__main__":
    main()
