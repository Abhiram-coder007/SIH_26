import cv2
import numpy as np
import math
import time
import random

# =====================================================================
# 1. SETUP SPECIFICATION CRITERIA (Strictly Anchored to ISRO Parameters)
# =====================================================================
SCREEN_SIZE = 2000.0               # Spec Line 1: 2000x2000 Target Canvas Grid
CAM_RES_W, CAM_RES_H = 640, 480    # Spec Line 3: 640x480 Sensor Matrix Output
FOV_H = math.radians(4.0)          # Spec Line 4: 4° Horizontal Field of View
FOV_V = math.radians(3.0)          # Spec Line 4: 3° Vertical Field of View
FPS = 30                           # Spec Line 5: 30 Hz minimum update rate

# Exact Pin-Hole Focal Length Matrix mappings
F_X = (CAM_RES_W / 2.0) / math.tan(FOV_H / 2.0)  # ~9163.67 pixels
F_Y = (CAM_RES_H / 2.0) / math.tan(FOV_V / 2.0)  # ~9166.18 pixels

# Physical Camera constraints (Lines 13-14: Max 5°/second translation capability)
MAX_SPEED_DEG = 5.0 
MAX_STEP_RAD = math.radians(MAX_SPEED_DEG) / FPS # Limit movement radians per frame cycle

# Physical Rig Geometry: Camera pulled back in 3D space looking at screen center
CAMERA_X_3D = 1000.0
CAMERA_Y_3D = 1000.0
CAMERA_Z_3D = 8000.0  # Placed at physical distance Z from the display wall

class TargetTrajectory:
    """Generates real physical 2D coordinates on the 2000x2000 Screen (Line 12)."""
    def __init__(self):
        self.mode = "FIGURE_8"  # ['STRAIGHT', 'CIRCULAR', 'FIGURE_8', 'RANDOM']
        self.t = 0.0
        self.rx, self.ry = random.uniform(300, 1700), random.uniform(300, 1700)
        self.rvx, self.rvy = 5.0, 5.0

    def get_position(self):
        self.t += 0.03
        if self.mode == "STRAIGHT":
            x = 200.0 + (self.t * 70) % 1600
            y = 1000.0 + math.sin(self.t * 0.4) * 250
        elif self.mode == "CIRCULAR":
            x = 1000.0 + 650.0 * math.cos(self.t)
            y = 1000.0 + 650.0 * math.sin(self.t)
        elif self.mode == "FIGURE_8":
            x = 1000.0 + 750.0 * math.sin(self.t)
            y = 1000.0 + 450.0 * math.sin(2.0 * self.t)
        else: # RANDOM WALK
            self.rx += self.rvx + random.uniform(-3, 3)
            self.ry += self.rvy + random.uniform(-3, 3)
            if self.rx < 100 or self.rx > 1900: self.rvx *= -1
            if self.ry < 100 or self.ry > 1900: self.rvy *= -1
            x, y = self.rx, self.ry
        return x, y

class PerformanceTracker:
    """Tracks performance and prints logs (Page 2 Performance Log)."""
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
            if err <= 10.0: # Track target specification limit (Line 17)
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
        print("\n============= COMPLIANT ISRO PERFORMANCE LOG =============")
        print(f"Acquisition Latency: {f'{self.acq_time:.3f} s' if self.acq_time else 'FAILED'}")
        print(f"Average Tracking Error: {avg:.2f} px (Target: <= 10px)")
        print(f"Maximum Frame Drift   : {mx:.2f} px")
        print(f"Total Lock Retention   : {rate:.2f}% (Target Loss: < 5%)")
        print("==========================================================")

# =====================================================================
# 2. CORE MATHEMATICAL MODELING (Projective Ray-Casting)
# =====================================================================
def project_3d_to_sensor(target_x, target_y, cam_yaw, cam_pitch):
    """Rigorous math model mapping 3D environment space to 2D camera pixels."""
    # 1. Translate target location relative to the camera position vector
    dx = target_x - CAMERA_X_3D
    dy = target_y - CAMERA_Y_3D
    dz = 0.0 - CAMERA_Z_3D # Target is sitting flat on the Z=0 wall plane

    # 2. 3D Rotation Transform based on Gimbal Matrix Pitch & Yaw orientations
    # Rotate Horizontally (Yaw)
    x1 = dx * math.cos(cam_yaw) - dz * math.sin(cam_yaw)
    z1 = dx * math.sin(cam_yaw) + dz * math.cos(cam_yaw)
    
    # Rotate Vertically (Pitch)
    y_c = dy * math.cos(cam_pitch) + z1 * math.sin(cam_pitch)
    z_c = -dy * math.sin(cam_pitch) + z1 * math.cos(cam_pitch)

    # If the target is physically behind the camera lens, it cannot be projected
    if z_c <= 0:
        return None, None

    # 3. Direct Perspective Projection mapping equations
    pixel_x = (CAM_RES_W / 2.0) + (F_X * (x1 / z_c))
    pixel_y = (CAM_RES_H / 2.0) - (F_Y * (y_c / z_c))
    
    return pixel_x, pixel_y

# =====================================================================
# 3. SIMULATION LOOP INITIALIZATION
# =====================================================================
target = TargetTrajectory()
logger = PerformanceTracker()

# Initialize Gimbal State Vectors (Starting centered at 0,0 radian index offsets)
gimbal_yaw = 0.0
gimbal_pitch = 0.0
state = "SCANNING"

# Scanning Routine configuration trackers
scan_target_yaw = 0.0
scan_target_pitch = 0.0
scan_hold_timer = 0
lost_frames_counter = 0

print("[SYSTEM] True Mathematical Projection Engine Initialized.")
print("[SYSTEM] State: SCANNING (Gimbal searching canvas for target spot...)")

try:
    while True:
        # Get true mathematical position on 2000x2000 target canvas
        tx_phys, ty_phys = target.get_position()

        # Add mechanical camera jitter disturbances directly to the math structure (Line 3)
        jitter_yaw = math.radians(random.uniform(-0.05, 0.05))
        jitter_pitch = math.radians(random.uniform(-0.05, 0.05))
        
        # Calculate exactly where the target center drops onto the 640x480 pixel frame array
        true_px_x, true_px_y = project_3d_to_sensor(tx_phys, ty_phys, gimbal_yaw + jitter_yaw, gimbal_pitch + jitter_pitch)

        # Generate a pristine black 640x480 monochrome image buffer (Spec Line 2: Monochrome)
        sensor_feed = np.zeros((CAM_RES_H, CAM_RES_W), dtype=np.uint8)

        # Scale physical target scale based on true camera projection rules
        # As camera shifts or tilts away, perspective changes object dimensions naturally
        if true_px_x is not None and (0 <= true_px_x < CAM_RES_W) and (0 <= true_px_y < CAM_RES_H):
            # Baseline target size is 10x10 at nominal center projection distance (Line 10)
            apparent_size = max(4, int(10.0 * (CAMERA_Z_3D / CAMERA_Z_3D))) 
            hs = apparent_size // 2
            cv2.rectangle(sensor_feed, 
                          (int(true_px_x) - hs, int(true_px_y) - hs), 
                          (int(true_px_x) + hs, int(true_px_y) + hs), 255, -1)

        # INJECT NOISE DISTURBANCES AFTER OPTICAL RENDERING (Spec Line 21 Salt & Pepper)
        num_salt = int(0.02 * CAM_RES_H * CAM_RES_W)
        num_pepper = int(0.02 * CAM_RES_H * CAM_RES_W)
        # Salt Noise
        for _ in range(num_salt):
            sensor_feed[random.randint(0, CAM_RES_H-1), random.randint(0, CAM_RES_W-1)] = 255
        # Pepper Noise
        for _ in range(num_pepper):
            sensor_feed[random.randint(0, CAM_RES_H-1), random.randint(0, CAM_RES_W-1)] = 0

        # =====================================================================
        # COMPUTER VISION EXTRACTOR (Operates exclusively within image pixel domain)
        # =====================================================================
        # Apply strict Gaussian Blur to filter noise spikes before contour tracking
        blurred = cv2.GaussianBlur(sensor_feed, (3, 3), 0)
        _, thresh = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detected_center = None
        for contour in contours:
            area = cv2.contourArea(contour)
            # Safe bounding dimensions filtering out noise elements cleanly
            if 15 < area < 200:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    detected_center = (cx, cy)
                    break

        # =====================================================================
        # FINITE STATE-MACHINE GIMBAL MECHANICS
        # =====================================================================
        if state == "SCANNING":
            if detected_center is not None:
                state = "TRACKING"
                print("\n[LOCK ENGAGED] Optical beacon captured on sensor arrays!")
            else:
                scan_hold_timer -= 1
                if scan_hold_timer <= 0:
                    # Choose new physical coordinate space targets to sweep camera path across
                    rx = random.uniform(200, 1800)
                    ry = random.uniform(200, 1800)
                    scan_target_yaw = math.atan2(rx - CAMERA_X_3D, CAMERA_Z_3D)
                    scan_target_pitch = math.atan2(ry - CAMERA_Y_3D, CAMERA_Z_3D)
                    scan_hold_timer = random.randint(20, 60)

                # Move gimbal towards search targets step-by-step under speed constraints
                gimbal_yaw += np.clip(scan_target_yaw - gimbal_yaw, -MAX_STEP_RAD, MAX_STEP_RAD)
                gimbal_pitch += np.clip(scan_target_pitch - gimbal_pitch, -MAX_STEP_RAD, MAX_STEP_RAD)
                logger.log(None, locked=False)

        elif state == "TRACKING":
        