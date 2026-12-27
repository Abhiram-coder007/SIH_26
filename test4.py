import cv2
import numpy as np
import math
import time
import random

# =====================================================================
# 1. PARAMETERS & CONFIGURATION (ISRO Smart India Hackathon Specs)
# =====================================================================
SCREEN_SIZE = 2000.0               # Spec Line 1: 2000x2000 Screen Wall Canvas
CAM_RES_W, CAM_RES_H = 640, 480    # Spec Line 3: 640x480 Sensor Matrix Output
FOV_H = math.radians(4.0)          # Spec Line 4: 4° Horizontal Field of View
FOV_V = math.radians(3.0)          # Spec Line 4: 3° Vertical Field of View
FPS = 30                           # Spec Line 5: 30 Hz update rate

# Exact Pin-Hole Camera Focal Length Matrix mappings
F_X = (CAM_RES_W / 2.0) / math.tan(FOV_H / 2.0)  # ~9163.67 pixels
F_Y = (CAM_RES_H / 2.0) / math.tan(FOV_V / 2.0)  # ~9166.18 pixels

# Physical Gimbal Motion Constraints (Lines 13-14: Max 5°/second)
MAX_SPEED_DEG = 5.0 
MAX_STEP_RAD = math.radians(MAX_SPEED_DEG) / FPS # Max radian step per frame

# Physical 3D Rig Geometry (Camera pulled back at Z=8000 looking at screen center)
CAMERA_X_3D = 1000.0
CAMERA_Y_3D = 1000.0
CAMERA_Z_3D = 8000.0  

class TargetTrajectory:
    """Generates real physical 2D coordinates moving on the 2000x2000 Wall Screen (Line 12)."""
    def __init__(self):
        self.mode = "FIGURE_8"  # ['STRAIGHT', 'CIRCULAR', 'FIGURE_8', 'RANDOM']
        self.t = 0.0
        self.rx, self.ry = random.uniform(300, 1700), random.uniform(300, 1700)
        self.rvx, self.rvy = 6.0, 6.0

    def get_position(self):
        self.t += 0.03
        if self.mode == "STRAIGHT":
            x = 200.0 + (self.t * 80) % 1600
            y = 1000.0 + math.sin(self.t * 0.5) * 250
        elif self.mode == "CIRCULAR":
            x = 1000.0 + 650.0 * math.cos(self.t)
            y = 1000.0 + 650.0 * math.sin(self.t)
        elif self.mode == "FIGURE_8":
            x = 1000.0 + 750.0 * math.sin(self.t)
            y = 1000.0 + 450.0 * math.sin(2.0 * self.t)
        else: # RANDOM WALK
            self.rx += self.rvx + random.uniform(-4, 4)
            self.ry += self.rvy + random.uniform(-4, 4)
            if self.rx < 100 or self.rx > 1900: self.rvx *= -1
            if self.ry < 100 or self.ry > 1900: self.rvy *= -1
            x, y = self.rx, self.ry
        return x, y

class PerformanceTracker:
    """Tracks metrics and prints compliance summaries (Page 2 Performance Log)."""
    def __init__(self):
        self.start = time.time()
        self.errors = []
        self.locked_frames = 0
        self.total_frames = 0
        self.acq_time = None

    def log(self, err, locked):
        self.total_frames += 1
        if locked and err is not None:
            self.errors.append(err)
            if err <= 10.0: # Spec Line 17 Tracking Error limit
                self.locked_frames += 1
                if self.acq_time is None:
                    self.acq_time = time.time() - self.start
        else:
            if self.acq_time is not None:
                self.errors.append(999.0)

    def print_summary(self):
        valid = [e for e in self.errors if e < 999.0]
        avg = np.mean(valid) if valid else 0
        mx = np.max(valid) if valid else 0
        rate = (self.locked_frames / self.total_frames) * 100 if self.total_frames else 0
        print("\n============= VERIFIED ISRO PERFORMANCE LOG =============")
        print(f"Acquisition Latency: {f'{self.acq_time:.3f} s' if self.acq_time else 'FAILED'}")
        print(f"Average Tracking Error: {avg:.2f} px (Spec Limit: <= 10px)")
        print(f"Maximum Deviation Vector: {mx:.2f} px")
        print(f"Total Lock Retention   : {rate:.2f}% (Target Loss: < 5%)")
        print("==========================================================")

# =====================================================================
# 2. CORE MATHEMATICAL PROJECTIONS (Fixed Ray-Casting & Rotations)
# =====================================================================
def project_3d_to_sensor(target_x, target_y, cam_yaw, cam_pitch):
    """Rigorous math model transforming 3D room coordinates into 2D camera pixels."""
    dx = target_x - CAMERA_X_3D
    dy = target_y - CAMERA_Y_3D
    dz = 0.0 - CAMERA_Z_3D 

    # Correct 3D Rotation Matrix transformations
    x_rot = dx * math.cos(cam_yaw) - dz * math.sin(cam_yaw)
    z_temp = dx * math.sin(cam_yaw) + dz * math.cos(cam_yaw)
    
    y_rot = dy * math.cos(cam_pitch) + z_temp * math.sin(cam_pitch)
    z_rot = -dy * math.sin(cam_pitch) + z_temp * math.cos(cam_pitch)

    if z_rot <= 0:
        return None, None, z_rot

    # Optical pin-hole perspective projection map equations
    pixel_x = (CAM_RES_W / 2.0) + (F_X * (x_rot / z_rot))
    pixel_y = (CAM_RES_H / 2.0) - (F_Y * (y_rot / z_rot))
    
    return pixel_x, pixel_y, z_rot

# =====================================================================
# 3. RUNTIME INITIALIZATION
# =====================================================================
target = TargetTrajectory()
logger = PerformanceTracker()

# Initialize Gimbal Axis parameters at absolute center (0,0)
gimbal_yaw = 0.0
gimbal_pitch = 0.0
state = "SCANNING"

scan_target_yaw = 0.0
scan_target_pitch = 0.0
scan_hold_timer = 0
lost_frames_counter = 0

print("[SYSTEM] Mathematically Corrected Projection Engine Running.")
print("[SYSTEM] State: SCANNING (Searching canvas for target spot...)")

try:
    while True:
        # Get target coordinates on the 2000x2000 screen
        tx_phys, ty_phys = target.get_position()

        # Inject real physical platform camera jitter disturbances
        jitter_yaw = math.radians(random.uniform(-0.04, 0.04))
        jitter_pitch = math.radians(random.uniform(-0.04, 0.04))
        
        # Calculate pixel map projection positions and grab true relative distance (z_depth)
        true_px_x, true_px_y, z_depth = project_3d_to_sensor(tx_phys, ty_phys, gimbal_yaw + jitter_yaw, gimbal_pitch + jitter_pitch)

        # Generate a clean monochrome frame matrix array
        sensor_feed = np.zeros((CAM_RES_H, CAM_RES_W), dtype=np.uint8)

        # Correct perspective scaling setup
        if true_px_x is not None and (0 <= true_px_x < CAM_RES_W) and (0 <= true_px_y < CAM_RES_H):
            distance_3d = math.sqrt((tx_phys - CAMERA_X_3D)**2 + (ty_phys - CAMERA_Y_3D)**2 + (0.0 - CAMERA_Z_3D)**2)
            apparent_size = max(4, int(10.0 * (F_X / distance_3d)))
            hs = apparent_size // 2
            cv2.rectangle(sensor_feed, 
                          (int(true_px_x) - hs, int(true_px_y) - hs), 
                          (int(true_px_x) + hs, int(true_px_y) + hs), 255, -1)

        # Inject real-world environmental Salt & Pepper noise matrices
        num_salt = int(0.02 * CAM_RES_H * CAM_RES_W)
        num_pepper = int(0.02 * CAM_RES_H * CAM_RES_W)
        for _ in range(num_salt):
            sensor_feed[random.randint(0, CAM_RES_H-1), random.randint(0, CAM_RES_W-1)] = 255
        for _ in range(num_pepper):
            sensor_feed[random.randint(0, CAM_RES_H-1), random.randint(0, CAM_RES_W-1)] = 0

        # =====================================================================
        # COMPUTER VISION DETECTION ENGINE
        # =====================================================================
        blurred = cv2.GaussianBlur(sensor_feed, (3, 3), 0)
        _, thresh = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detected_center = None
        for contour in contours:
            area = cv2.contourArea(contour)
            if 15 < area < 250:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    detected_center = (cx, cy)
                    break

        # =====================================================================
        # GIMBAL CONTROL ALGORITHM STATE-MACHINE
        # =====================================================================
        if state == "SCANNING":
            if detected_center is not None:
                state = "TRACKING"
                print("\n[LOCK ENGAGED] Optical beacon captured on sensor arrays!")
            else:
                scan_hold_timer -= 1
                if scan_hold_timer <= 0:
                    rx = random.uniform(200, 1800)
                    ry = random.uniform(200, 1800)
                    scan_target_yaw = math.atan2(rx - CAMERA_X_3D, CAMERA_Z_3D)
                    scan_target_pitch = math.atan2(ry - CAMERA_Y_3D, CAMERA_Z_3D)
                    scan_hold_timer = random.randint(20, 60)

                gimbal_yaw += np.clip(scan_target_yaw - gimbal_yaw, -MAX_STEP_RAD, MAX_STEP_RAD)
                gimbal_pitch += np.clip(scan_target_pitch - gimbal_pitch, -MAX_STEP_RAD, MAX_STEP_RAD)
                logger.log(None, locked=False)

        elif state == "TRACKING":
            if detected_center is not None:
                lost_frames_counter = 0
                
                # Compute tracking pixel error from sensor center midpoint axis (320, 240)
                err_x = detected_center[0] - 320
                err_y = 240 - detected_center[1]
                
                error_distance = math.sqrt(err_x**2 + err_y**2)
                
                # >>> YOUR PASTED CONTINUATION STARTS HERE <<<
                logger.log(error_distance, locked=True)
                
                # CORRECTED ANGULAR CONVERSION LOGIC
                # Raycast pixel changes directly to actual global 3D vector alignments
                x_ray = (detected_center[0] - 320) / F_X
                y_ray = (240 - detected_center[1]) / F_Y
                
                # Undo current rotation transformations to calculate true target adjustments
                ideal_yaw = gimbal_yaw + math.atan2(x_ray, 1.0)
                ideal_pitch = gimbal_pitch + math.atan2(y_ray, math.sqrt(x_ray**2 + 1.0))
                
                # Rotate motor assemblies safely within maximum speed bounds (5°/sec)
                gimbal_yaw += np.clip(ideal_yaw - gimbal_yaw, -MAX_STEP_RAD, MAX_STEP_RAD)
                gimbal_pitch += np.clip(ideal_pitch - gimbal_pitch, -MAX_STEP_RAD, MAX_STEP_RAD)
            else:
                logger.log(999.0, locked=True)
                lost_frames_counter += 1
                if lost_frames_counter > 15: # Reset tracking back to scanning if lost for 0.5s
                    state = "SCANNING"
                    print("\n[LOCK LOST] Beam connection broken. Re-entering scanning phase...")

        # Display System HUD Telemetry Panel Outputs
        display_output = cv2.cvtColor(sensor_feed, cv2.COLOR_GRAY2BGR)
        if detected_center:
            cv2.circle(display_output, detected_center, 14, (0, 255, 0), 2)
            cv2.drawMarker(display_output, detected_center, (0, 255, 0), cv2.MARKER_CROSS, 8, 2)

        cv2.putText(display_output, f"STATE: {state}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        cv2.putText(display_output, f"PATH: {target.mode}", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("FSOC Coarse Alignment Telemetry Feed Monitor", display_output)
        
        # Hotkeys to toggle target trajectory profiles dynamically
        key = cv2.waitKey(int(1000 / FPS)) & 0xFF
        if key == ord('q'): 
            break
        elif key == ord('1'): target.mode = "STRAIGHT"
        elif key == ord('2'): target.mode = "CIRCULAR"
        elif key == ord('3'): target.mode = "FIGURE_8"
        elif key == ord('4'): target.mode = "RANDOM"

# Execution safety cleanup block
finally:
    cv2.destroyAllWindows()
    logger.print_summary()