#!/usr/bin/env python3
"""640x480 camera / 2000x2000 screen target-tracking simulation.

The screen is the Z=0 plane (one model unit per screen pixel).  The camera is
at (0, 0, CAMERA_DISTANCE), and yaw/pitch rotate its optical axis.  The bright
10x10 target is projected by a pinhole camera; it is *not* drawn at a fixed
camera-pixel size.  Press 1--4 to change target motion, q or Escape to quit.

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

    def move_toward(self, desired_yaw: float, desired_pitch: float, dt: float) -> None:
        self.yaw_deg += clamp_step(angle_wrap_deg(desired_yaw - self.yaw_deg),
                                   MAX_PAN_SPEED_DEG_S * dt)
        self.pitch_deg += clamp_step(desired_pitch - self.pitch_deg,
                                     MAX_TILT_SPEED_DEG_S * dt)

    def apply_image_error(self, error_x: float, error_y: float, dt: float) -> None:
        # atan(error/focal length) is exact for the pinhole model, unlike a
        # constant degrees-per-pixel approximation at large image offsets.
        self.move_toward(self.yaw_deg + math.degrees(math.atan2(error_x, FX)),
                         self.pitch_deg + math.degrees(math.atan2(error_y, FY)), dt)


class TargetMotion:
    """All velocities and path parameters use screen units and seconds."""
    MODES = ("STRAIGHT", "CIRCULAR", "FIGURE_8", "RANDOM")

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)
        self.mode = "FIGURE_8"
        self.t = 0.0
        self.x, self.y = 1000.0, 1000.0
        self.vx, self.vy = 180.0, 145.0  # screen pixels (model units) per second

    def update(self, dt: float) -> tuple[float, float]:
        self.t += dt
        if self.mode == "STRAIGHT":
            self.x = 1000.0 + 800.0 * math.sin(2.0 * math.pi * self.t / 18.0)
            self.y = 1000.0 + 300.0 * math.sin(2.0 * math.pi * self.t / 9.0)
        elif self.mode == "CIRCULAR":
            self.x = 1000.0 + 600.0 * math.cos(2.0 * math.pi * self.t / 12.0)
            self.y = 1000.0 + 600.0 * math.sin(2.0 * math.pi * self.t / 12.0)
        elif self.mode == "FIGURE_8":
            self.x = 1000.0 + 750.0 * math.sin(2.0 * math.pi * self.t / 16.0)
            self.y = 1000.0 + 450.0 * math.sin(4.0 * math.pi * self.t / 16.0)
        else:
            # Bounded, randomly perturbed velocity in units/second.
            self.vx += self.rng.uniform(-45.0, 45.0) * dt
            self.vy += self.rng.uniform(-45.0, 45.0) * dt
            speed = math.hypot(self.vx, self.vy)
            if speed > 260.0:
                self.vx *= 260.0 / speed
                self.vy *= 260.0 / speed
            self.x += self.vx * dt
            self.y += self.vy * dt
            margin = TARGET_SIZE / 2.0
            if not margin <= self.x <= SCREEN_SIZE - margin:
                self.x = min(SCREEN_SIZE - margin, max(margin, self.x)); self.vx *= -1
            if not margin <= self.y <= SCREEN_SIZE - margin:
                self.y = min(SCREEN_SIZE - margin, max(margin, self.y)); self.vy *= -1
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
    def __init__(self, seed: int = 11, noise_density: float = 0.012) -> None:
        self.rng = np.random.default_rng(seed)
        self.noise_density = noise_density
        self.jitter_enabled = True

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
        # Mild haze, then salt-and-pepper noise. The detector below is designed
        # to reject isolated salt pixels without assuming a fixed target area.
        frame = cv2.convertScaleAbs(frame, alpha=0.72, beta=12)
        n = int(self.noise_density * CAM_W * CAM_H)
        if n:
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
        self.scan_phase = 0.0

    def update(self, detection: Optional[Detection], dt: float) -> None:
        if self.state == "SCANNING":
            self.scan_phase += dt
            # Deterministic raster-like scan limited by the same gimbal-speed law.
            desired_yaw = 5.2 * math.sin(0.30 * self.scan_phase)
            desired_pitch = 3.8 * math.sin(0.19 * self.scan_phase)
            self.gimbal.move_toward(desired_yaw, desired_pitch, dt)
            self.confirmations = self.confirmations + 1 if detection else 0
            if detection:
                self.last_center = detection.center
            if self.confirmations >= 3:
                self.state = "TRACKING"; self.misses = 0
        else:
            if detection:
                ex, ey = detection.center[0] - CX, CY - detection.center[1]
                self.gimbal.apply_image_error(ex, ey, dt)
                self.last_center = detection.center; self.misses = 0
            else:
                self.misses += 1
                if self.misses >= 10:
                    self.state = "SCANNING"; self.confirmations = 0; self.last_center = None


def screen_to_panel(points: np.ndarray, panel_size: int) -> np.ndarray:
    """Convert world screen-plane points to top-left-origin display pixels."""
    scale = panel_size / SCREEN_SIZE
    x = (points[:, 0] + SCREEN_SIZE / 2.0) * scale
    y = (SCREEN_SIZE / 2.0 - points[:, 1]) * scale
    return np.rint(np.column_stack((x, y))).astype(np.int32)


def make_dashboard(target_x: float, target_y: float, gimbal: Gimbal,
                   camera_view: np.ndarray, detection: Optional[Detection], state: str,
                   mode: str) -> np.ndarray:
    """Build the side-by-side screen simulation and final camera-output view."""
    panel_w, panel_h = 640, 540
    screen = np.full((panel_h, panel_w, 3), 31, dtype=np.uint8)
    cv2.rectangle(screen, (20, 40), (620, 520), (90, 90, 90), 2)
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
    cv2.putText(screen, "2000 x 2000 SCREEN (world view)", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, .57, (255, 255, 255), 1)
    cv2.putText(screen, "orange: camera FOV", (18, 536), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 180, 255), 1)

    camera = np.full((panel_h, panel_w, 3), 31, dtype=np.uint8)
    camera[40:40 + CAM_H, 0:CAM_W] = camera_view
    if detection:
        c = (int(round(detection.center[0])), int(round(detection.center[1])) + 40)
        cv2.drawMarker(camera, c, (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
    cv2.line(camera, (int(CX) - 8, int(CY) + 40), (int(CX) + 8, int(CY) + 40), (255, 255, 0), 1)
    cv2.line(camera, (int(CX), int(CY) + 32), (int(CX), int(CY) + 48), (255, 255, 0), 1)
    cv2.putText(camera, "640 x 480 CAMERA OUTPUT", (18, 28), cv2.FONT_HERSHEY_SIMPLEX, .57, (255, 255, 255), 1)
    cv2.putText(camera, f"{state} | {mode} | yaw {gimbal.yaw_deg:+.2f}  pitch {gimbal.pitch_deg:+.2f}", (12, 536), cv2.FONT_HERSHEY_SIMPLEX, .43, (0, 255, 255), 1)
    return np.hstack((screen, camera))


def run_simulation(seconds: float, show: bool, seed: int = 7,
                   mode: Optional[str] = None) -> dict[str, float]:
    target, simulator, detector, tracker = TargetMotion(seed), FrameSimulator(seed + 1), BrightTargetDetector(), Tracker()
    if mode is not None:
        if mode not in TargetMotion.MODES:
            raise ValueError(f"Unknown target mode: {mode}")
        target.mode = mode
    dt = 1.0 / FPS
    total = found = locked = 0
    errors: list[float] = []
    started = time.monotonic()
    while total < round(seconds * FPS):
        tx, ty = target.update(dt)
        frame, truth_poly = simulator.render(tx, ty, tracker.gimbal)
        # Gating is used only after a prior locked observation.
        predicted = tracker.last_center if tracker.state == "TRACKING" else None
        detection = detector.detect(frame, predicted)
        if detection:
            found += 1
        prior_yaw, prior_pitch = tracker.gimbal.yaw_deg, tracker.gimbal.pitch_deg
        tracker.update(detection, dt)
        assert abs(tracker.gimbal.yaw_deg - prior_yaw) <= MAX_PAN_SPEED_DEG_S * dt + 1e-9
        assert abs(tracker.gimbal.pitch_deg - prior_pitch) <= MAX_TILT_SPEED_DEG_S * dt + 1e-9
        if tracker.state == "TRACKING" and detection:
            locked += 1; errors.append(math.hypot(detection.center[0] - CX, detection.center[1] - CY))
        if show:
            dashboard = make_dashboard(tx, ty, tracker.gimbal, frame, detection, tracker.state, target.mode)
            cv2.imshow("Screen and camera simulation (1-4 mode, q/Esc quit)", dashboard)
            key = cv2.waitKey(max(1, int(1000 / FPS))) & 0xFF
            if key in (ord("q"), 27): break
            if key in (ord("1"), ord("2"), ord("3"), ord("4")): target.mode = TargetMotion.MODES[key - ord("1")]
        total += 1
    if show: cv2.destroyAllWindows()
    return {"frames": total, "detections": found, "locked_frames": locked,
            "mean_locked_error_px": float(np.mean(errors)) if errors else float("nan"),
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
    reports = {mode: run_simulation(3.0, False, mode=mode) for mode in TargetMotion.MODES}
    assert all(report["frames"] == 90 and report["detections"] > 20 for report in reports.values())
    print("SELF-TEST PASSED", reports)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="run without a display")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        report = run_simulation(args.seconds, not args.headless)
        print("Simulation report:", report)


if __name__ == "__main__":

    main()
