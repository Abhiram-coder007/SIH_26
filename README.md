# FSOC Target Tracking Simulator

**Smart India Hackathon 2026 | Computer Vision & Optical Tracking**

A software simulation of a narrow-field-of-view optical camera tracking a moving bright target on a virtual screen. The project models the camera geometry, simulates optical and sensor disturbances, and uses classical computer vision to acquire and follow the target while reporting tracking accuracy.

The simulator is designed as a reproducible, hardware-free test environment for the acquisition and tracking stage of free-space optical communication (FSOC). It is a simulation of the tracking subsystem, not a complete optical communication link or a hardware-validated implementation.

## Features

- Pinhole camera model with geometric projection and a simulated pan/tilt gimbal.
- Six target trajectories: straight, circular, figure-eight, random, sinusoidal and spiral.
- Configurable camera-feed disturbances: salt-and-pepper noise, Gaussian noise, Poisson noise, haze and pointing jitter.
- Bright-target detection using OpenCV thresholding, median filtering, morphological opening and connected-component analysis.
- Automatic target acquisition, tracking and reacquisition.
- Interactive dashboard showing the ground-truth screen, camera field of view, live camera feed, detected centroid and tracking errors.
- Headless execution and built-in deterministic self-tests.
- Separate Manim-based moving-beacon animation generator.

## Getting started

Use Python 3.11 or 3.12 in a virtual environment.

Clone the repository:

```bash
git clone https://github.com/Abhiram-coder007/SIH_26.git
cd SIH_26
python -m venv .venv
```

Activate the environment:

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

Install the simulator dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the interactive simulation:

```bash
python demo.py
```

The simulation runs for 120 simulated seconds by default. The dashboard displays the full virtual screen on the left and the simulated camera feed on the right. An orange outline represents the camera's commanded field of view, while the tracking markers indicate the detected target and image center.

### Keyboard controls

| Key | Action |
| --- | --- |
| 1 | Straight-line motion |
| 2 | Circular motion |
| 3 | Figure-eight motion |
| 4 | Random motion (default) |
| 5 | Sinusoidal motion |
| 6 | Spiral motion |
| S | Toggle salt-and-pepper noise |
| G | Toggle Gaussian noise |
| P | Toggle Poisson noise |
| H | Toggle haze |
| J | Toggle pointing jitter |
| Q / Esc | Exit |

Keep the OpenCV window focused when using the controls.

### Headless mode and validation

Run without opening a display window:

```bash
python demo.py --headless --seconds 20
```

Run the deterministic self-test:

```bash
python demo.py --self-test
```

The self-test checks projection geometry, apparent target size, blank-frame detection, trajectory bounds, and tracking/detection behavior in a short seeded simulation. The simulation also asserts that gimbal motion respects its configured angular speed limits.

## System overview

```mermaid
flowchart LR
    A[Target trajectory] --> B[Virtual screen]
    B --> C[Pinhole camera projection]
    C --> D[Simulated camera disturbances]
    D --> E[OpenCV bright-target detector]
    E --> F[Acquisition and tracking controller]
    F --> G[Pan and tilt gimbal]
    G --> C
    E --> H[Dashboard and error metrics]
    B --> H
    G --> H
```

The simulator generates the target motion and projects the target onto the camera image according to the current gimbal orientation. Optical and sensor disturbances are applied only to the camera feed, leaving the screen ground truth unchanged. The detector estimates the target's image-space centroid, and the tracking controller uses the detection to update camera pointing. Simulated ground truth is used for visualization and error evaluation, not as the detector's input.

### Simulation configuration

| Parameter | Value |
| --- | --- |
| Virtual screen | 2000 × 2000 model pixels |
| Bright target | 10 × 10 model pixels |
| Camera resolution | 640 × 480 pixels |
| Horizontal / vertical field of view | 4° / 3° |
| Simulation update rate | 30 Hz |

These are the values configured in the simulator; actual wall-clock frame rate depends on the machine and enabled disturbances.

### Evaluation metrics

At the end of a run, the simulator prints a report:

| Field | Meaning |
| --- | --- |
| `frames` | Number of completed simulation steps |
| `detections` | Frames with an accepted target detection |
| `locked_frames` | Frames with both a detection and tracking lock |
| `mean_locked_error_px` | Mean distance between the detected centroid and image center during lock |
| `max_locked_error_px` | Maximum such distance during lock |
| `mean_centroid_error_px` | Mean distance between detected centroid and simulated projected ground-truth centroid |
| `runtime_s` | Elapsed wall-clock execution time |

Unavailable error metrics are reported as NaN. Results depend on target motion and disturbance realization; a simulation report is not a guarantee of real-world performance.

## Optional: Manim beacon animation

The Manim module is a standalone animation prototype for generating a moving luminous beacon. It is not required by the OpenCV simulator.

Install its optional dependencies:

```bash
python -m pip install -r requirements-manim.txt
```

Render the scene:

```bash
manim -ql manim/main.py BeaconGenerator
```

Manim requires its platform-specific system dependencies. The generated animation is written to Manim's media output directory, which is excluded from version control.

## Repository structure

```text
SIH_26/
├── demo.py                 # Main simulator, dashboard and self-tests
├── manim/
│   ├── main.py             # BeaconGenerator animation scene
│   ├── beacon.py           # Luminous beacon visual
│   └── motion.py           # Random beacon trajectory generator
├── requirements.txt       # Simulator dependencies
├── requirements-manim.txt # Optional animation dependencies
├── .github/
│   └── workflows/
│       └── test.yml         # Automated simulator self-test
├── .gitignore
├── LICENSE
└── README.md
```

## Technology stack

- **Python** — simulation and control logic
- **NumPy** — numerical computation, camera geometry and random disturbances
- **OpenCV** — image processing, detection and dashboard visualization
- **Manim** — optional beacon animation generation
- **GitHub Actions** — automated self-test on pushes and pull requests

## License

This project is released under the [MIT License](LICENSE).

Developed as part of the Smart India Hackathon 2026 submission.
