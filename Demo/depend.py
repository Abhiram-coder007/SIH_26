import sys
import subprocess

# List of required packages mapped to their import names
requirements = {
    "pygame": "pygame",
    "OpenGL": "PyOpenGL",
    "numpy": "numpy",
    "cv2": "opencv-python"
}

print("=== Checking System Dependencies ===")
missing_packages = []

for import_name, install_name in requirements.items():
    try:
        __import__(import_name)
        print(f"[✓] {install_name} is already installed.")
    except ImportError:
        print(f"[X] {install_name} is MISSING.")
        missing_packages.append(install_name)

if missing_packages:
    print(f"\nFound {len(missing_packages)} missing package(s). Starting installation...")
    try:
        # Runs the pip install command safely from inside Python
        subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing_packages)
        print("\n[✓] All missing dependencies have been successfully installed!")
    except Exception as e:
        print(f"\n[Error] Automatic installation failed: {e}")
        print("Please try running this manually in your terminal:")
        print(f"pip install {' '.join(missing_packages)}")
else:
    print("\n[✓] Perfect! All header libraries are present. You can run your main tracking code now.")
