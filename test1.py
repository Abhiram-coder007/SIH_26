import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *
import numpy as np
import math
import time
import random
import cv2

# =====================================================================
# 1. PARAMETERS & CONFIGURATION (ISRO/DOS Specifications)
# =====================================================================
CAM_RES_W, CAM_RES_H = 640, 480       # Spec Line 3
SCREEN_SIZE = 2000                   # Spec Line 1
HALF_WALL = SCREEN_SIZE / 2.0
FOV_H = 4.0                          # Spec Line 4 (Default Horizontal)
FOV_V = 3.0                          # Spec Line 4 (Default Vertical)

# Trigonometric Alignment: Distance Z so 1 unit spatial distance = 1 pixel on canvas
CAMERA_Z = (CAM_RES_W / 2.0) / math.tan(math.radians(FOV_H / 2.0)) # ~9163.67
PIXEL_TO_DEG_H = FOV_H / CAM_RES_W
PIXEL_TO_DEG_V = FOV_V / CAM_RES_H

# Dynamics Constraints
FPS = 30                             # Spec Line 5 (min 30Hz)
MAX_PAN_SPEED = 5.0                  # Spec Line 13 (5°/s default)
MAX_TILT_SPEED = 5.0                 # Spec Line 14 (5°/s default)
MAX_STEP = MAX_PAN_SPEED / FPS       # Maximum degree shift step per loop frame

# Initialize Framework Viewports
pygame.init()
pygame.display.set_mode((CAM_RES_W, CAM_RES_H), DOUBLEBUF | OPENGL)
pygame.display.set_caption("ISRO FSOC Coarse Alignment Virtual Simulator")
clock = pygame.time.Clock()

# =====================================================================
# 2. CORE COMPONENT SUB-SYSTEM ENGINES
# =====================================================================
class TargetSim:
    """Generates the four mandatory target flight paths (Spec Line 12)."""
    def __init__(self):
        self.motion_modes = ["STRAIGHT", "CIRCULAR", "FIGURE_8", "RANDOM"]
        self.current_mode = "FIGURE_8" 
        self.t = 0.0
        # Initialize target at a completely Random position (Spec Line 11)
        self.x = random.uniform(200, 1800)
        self.y = random.uniform(200, 1800)
        self.rvx = 6.0
        self.rvy = 6.0

    def update(self):
        self.t += 0.02
        if self.current_mode == "STRAIGHT":
            self.x = 200 + (self.t * 90) % 1600
            self.y = 1000 + math.sin(self.t * 0.5) * 300
        elif self.current_mode == "CIRCULAR":
            self.x = 1000 + 600 * math.cos(self.t)
            self.y = 1000 + 600 * math.sin(self.t)
        elif self.current_mode == "FIGURE_8":
            self.x = 1000 + 750 * math.sin(self.t)
            self.y = 1000 + 450 * math.sin(2 * self.t)
        elif self.current_mode == "RANDOM":
            self.x += self.rvx + random.uniform(-4, 4)
            self.y += self.rvy + random.uniform(-4, 4)
            if self.x < 100 or self.x > 1900: self.rvx *= -1
            if self.y < 100 or self.y > 1900: self.rvy *= -1
            
        self.x = np.clip(self.x, 0, SCREEN_SIZE)
        self.y = np.clip(self.y, 0, SCREEN_SIZE)
        return self.x, self.y

class DisturbanceEngine:
    """Simulates space/atmospheric disturbances, noise variations & jitter (Lines 21-25)."""
    def __init__(self):
        self.noise_enabled = True
        self.jitter_enabled = True
        self.contrast_reduction = 0.6  # Simulates Haze/Fog atmospheric fading

    def inject_disturbances(self, raw_buffer_bgr):
        if not self.noise_enabled:
            return raw_buffer_bgr
        
        # 1. Atmospheric Contrast/Brightness Degradation (Line 4)
        processed = cv2.convertScaleAbs(raw_buffer_bgr, alpha=self.contrast_reduction, beta=15)
        
        # 2. Inject Salt & Pepper Impulse Noise (Line 21) (~5% total density)
        h, w, c = processed.shape
        num_salt = int(0.025 * h * w)
        num_pepper = int(0.025 * h * w)
        
        # White salt crystals
        coords = [np.random.randint(0, i - 1, num_salt) for i in (h, w)]
        processed[coords, coords, :] = 255
        # Black pepper drops
        coords = [np.random.randint(0, i - 1, num_pepper) for i in (h, w)]
        processed[coords, coords, :] = 0
        
        return processed

class PerformanceLogEngine:
    """Tracks metrics and prints automated performance logs (Page 2 Performance Log)."""
    def __init__(self):
        self.start_time = time.time()
        self.errors = []
        self.frames_tracked = 0
        self.total_frames = 0
        self.acq_time = None
        self.tracking_started = False

    def record(self, err_px, is_locked):
        self.total_frames += 1
        if is_locked and err_px != 999.0:
            self.errors.append(err_px)
            if err_px <= 10.0:  # Spec Line 17 Tracking Error target
                self.frames_tracked += 1
                if self.acq_time is None:
                    self.acq_time = time.time() - self.start_time
                    self.tracking_started = True
        else:
            if self.tracking_started:
                self.errors.append(999.0)

    def generate_report(self):
        valid_errors = [e for e in self.errors if e != 999.0]
        avg_err = np.mean(valid_errors) if valid_errors else 0
        max_err = np.max(valid_errors) if valid_errors else 0
        lock_rate = (self.frames_tracked / self.total_frames) * 100 if self.total_frames else 0
        acq_str = f"{self.acq_time:.3f} seconds" if self.acq_time else "FAILED TO ACQUIRE"
        
        print("\n============= ISRO AUTOMATED PERFORMANCE LOG =============")
        print(f"Total Simulation Runtime: {time.time() - self.start_time:.2f} seconds")
        print(f"Acquisition Latency      : {acq_str} (Spec Target: <= 2.0s)")
        print(f"Average Locked Error    : {avg_err:.2f} pixels (Spec Target: <= 10px)")
        print(f"Maximum Deviation Vector: {max_err:.2f} pixels")
        print(f"Lock Retention Rate     : {lock_rate:.2f}% (Target Loss: < 5%)")
        print("==========================================================")

# Instantiate core engines
target_sim = TargetSim()
de_engine = DisturbanceEngine()
perf_logger = PerformanceLogEngine()

# System State Variables
cam_yaw = 0.0    # Initial position: Center of screen (0,0) [Spec Line 6]
cam_pitch = 0.0  
system_state = "SCANNING" # Modes: SCANNING or TRACKING

# Scanner State Registers for Random Search
scan_target_yaw = 0.0
scan_target_pitch = 0.0
scan_timer = 0

# =====================================================================
# 3. RENDERING ENGINE UTILITIES
# =====================================================================
def draw_virtual_scene(twx, twy):
    """Renders the environment map and 10x10 target beacon via OpenGL."""
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(FOV_V, (CAM_RES_W / CAM_RES_H), 10.0, 20000.0)
    
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    
    # Platform Motion/Mechanical Vibrations Jitter (Line 3: Max +/- 20 pixels/frame)
    if de_engine.jitter_enabled:
        jit_x = random.uniform(-20, 20) * PIXEL_TO_DEG_H
        jit_y = random.uniform(-20, 20) * PIXEL_TO_DEG_V
        glRotatef(jit_y, 1, 0, 0)
        glRotatef(jit_x, 0, 1, 0)

    # Apply tracking orientation offsets
    glRotatef(-cam_pitch, 1, 0, 0)
    glRotatef(cam_yaw, 0, 1, 0)
    glTranslatef(0, 0, -CAMERA_Z)

    # Draw 2000x2000 Coordinate Matrix Border Framework
    glLineWidth(2)
    glBegin(GL_LINE_LOOP)
    glColor3f(0.2, 0.2, 0.2)
    glVertex3f(-HALF_WALL, HALF_WALL, 0);  glVertex3f(HALF_WALL, HALF_WALL, 0)
    glVertex3f(HALF_WALL, -HALF_WALL, 0); glVertex3f(-HALF_WALL, -HALF_WALL, 0)
    glEnd()

    # Draw Beacon Square Spot (Line 10: 10x10 default dimensions)
    half_s = 10.0 / 2.0
    glBegin(GL_QUADS)
    glColor3f(1.0, 1.0, 1.0) # White illumination beam core
    glVertex3f(twx - half_s, twy + half_s, 1)
    glVertex3f(twx + half_s, twy + half_s, 1)
    glVertex3f(twx + half_s, twy - half_s, 1)
    glVertex3f(twx - half_s, twy - half_s, 1)
    glEnd()

# =====================================================================
# 4. EXECUTION CONTROLLER
# =====================================================================
running = True
print("\n[SYSTEM] Initial Configuration Loaded. Camera starting centered at (0.0, 0.0).")
print("[SYSTEM] System State: SCANNING (Acquiring random target location...)")

try:
    while running:
        clock.tick(FPS)
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            # Key bindings to change motion testing templates dynamically
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_1: target_sim.current_mode = "STRAIGHT"
                if event.key == pygame.K_2: target_sim.current_mode = "CIRCULAR"
                if event.key == pygame.K_3: target_sim.current_mode = "FIGURE_8"
                if event.key == pygame.K_4: target_sim.current_mode = "RANDOM"

        # Update absolute target positions
        pixel_x, pixel_y = target_sim.update()
        world_x = pixel_x - HALF_WALL
        world_y = pixel_y - HALF_WALL

        # Render current frame setup
        draw_virtual_scene(world_x, world_y)
        pygame.display.flip()

        # Capture Frame Buffer array matrix from GPU to OpenCV standard structures
        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        data = glReadPixels(0, 0, CAM_RES_W, CAM_RES_H, GL_BGR, GL_UNSIGNED_BYTE)
        frame = np.frombuffer(data, dtype=np.uint8).reshape(CAM_RES_H, CAM_RES_W, 3)
        frame = cv2.flip(frame, 0)

        # Corrupt pixel array matrix using environmental noise factors
        corrupted_frame = de_engine.inject_disturbances(frame)
        
        # =====================================================================
        # COMPUTER VISION DETECTION ENGINE (Your Code Block Snippet Fix)
        # =====================================================================
        gray = cv2.cvtColor(corrupted_frame, cv2.COLOR_BGR2GRAY)

        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detected_beacon_center = None
        for contour in contours:
            area = cv2.contourArea(contour)
            # Spatial dimension boundaries ensuring noise elements are rejected (10x10=100px targeting window)
            if 35 < area < 250:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    detected_beacon_center = (cx, cy)
                    break

        # =====================================================================
        # 5. GIMBAL CONTROL ALGORITHM STATE-MACHINE
        # =====================================================================
        if system_state == "SCANNING":
            # If computer vision spots the beacon, instantly transition into lock mode
            if detected_beacon_center is not None:
                system_state = "TRACKING"
                print("\n[LOCK ENGAGED] Beacon detected! Transitioning into active tracking loop mode...")
            else:
                # Random Pan/Tilt Acquisition Scanning Routine (Respecting 5°/s dynamics constraints)
                scan_timer -= 1
                if scan_timer <= 0:
                    # Choose a new random coordinate vector inside the 2000x2000 wall scale to turn towards
                    rand_wall_x = random.uniform(-HALF_WALL, HALF_WALL)
                    rand_wall_y = random.uniform(-HALF_WALL, HALF_WALL)
                    scan_target_yaw = math.degrees(math.atan2(rand_wall_x, CAMERA_Z))
                    scan_target_pitch = math.degrees(math.atan2(rand_wall_y, CAMERA_Z))
                    scan_timer = random.randint(20, 50) # Maintain track vector direction briefly

                # Move gimbal towards current search coordinates step-by-step within speed caps
                yaw_step_diff = scan_target_yaw - cam_yaw
                pitch_step_diff = scan_target_pitch - cam_pitch
                cam_yaw += max(min(yaw_step_diff, MAX_STEP), -MAX_STEP)
                cam_pitch += max(min(pitch_step_diff, MAX_STEP), -MAX_STEP)
                
                perf_logger.record(999.0, is_locked=False)

        elif system_state == "TRACKING":
            if detected_beacon_center is not None:
                # Calculate positional distance errors relative to viewport optical center axis (320, 240)
                err_x = detected_beacon_center[0] - (CAM_RES_W / 2)
                err_y = (CAM_RES_H / 2) - detected_beacon_center[1]  # Inverted image plane vertical matrix index
                
                # Math Correction applied: Squaring numbers using Python standard exponent double asterisks
                total_error_vector = math.sqrt(err_x**2 + err_y**2)
                perf_logger.record(total_error_vector, is_locked=True)

                # Predict ideal alignment angular destinations
                ideal_yaw = cam_yaw + (err_x * PIXEL_TO_DEG_H)
                ideal_pitch = cam_pitch + (err_y * PIXEL_TO_DEG_V)

                # Drive physical tracking steps bound by Max Velocity Constraints
                yaw_diff = ideal_yaw - cam_yaw
                pitch_diff = ideal_pitch - cam_pitch
                cam_yaw += max(min(yaw_diff, MAX_STEP), -MAX_STEP)
                cam_pitch += max(min(pitch_diff, MAX_STEP), -MAX_STEP)
            else:
                # If environmental noise causes a lost frame post-lock, log tracking exception
                perf_logger.record(999.0, is_locked=True)
                
                # If track drops long enough (>15 frames), system trips back into Acquisition mode
                if len(perf_logger.errors) > 15 and all(e == 999.0 for e in perf_logger.errors[-15:]):
                    system_state = "SCANNING"
                    print("\n[LOCK DROPPED] Target lost for >15 frames. Re-entering Acquisition scanning routine...")

        # HUD Overlay UI metrics display
        hud_frame = corrupted_frame.copy()
        if detected_beacon_center:
            cv2.circle(hud_frame, detected_beacon_center, 15, (0, 255, 0), 2)
            cv2.drawMarker(hud_frame, detected_beacon_center, (0, 255, 0), cv2.MARKER_CROSS, 10, 2)
        
        cv2.putText(hud_frame, f"MODE: {system_state}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(hud_frame, f"PATH: {target_sim.current_mode}", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow("FSOC Coarse Alignment Virtual Feed Monitor", hud_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pygame.quit()
    cv2.destroyAllWindows()
    # Execute full metrics compile calculations upon system shutdown
    perf_logger.generate_report()
