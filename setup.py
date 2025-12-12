"""
Setup script for Area Monitoring System
Run this script to set up the environment and create necessary files
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Requirements installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error installing requirements: {e}")
        return False

def create_alert_sound():
    """Create alert sound file"""
    print("Creating alert sound file...")
    try:
        subprocess.check_call([sys.executable, "create_alert_sound.py"])
        print("✓ Alert sound file created successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Error creating alert sound: {e}")
        return False

def check_camera():
    """Check if camera is available"""
    print("Checking camera availability...")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("✓ Camera is available!")
            cap.release()
            return True
        else:
            print("✗ Camera not detected. Please check your webcam connection.")
            return False
    except ImportError:
        print("✗ OpenCV not installed. Please run the installation first.")
        return False

def main():
    """Main setup function"""
    print("=" * 50)
    print("Area Monitoring System Setup")
    print("=" * 50)
    
    # Install requirements
    if not install_requirements():
        print("Setup failed. Please check the error messages above.")
        return
    
    # Create alert sound
    if not create_alert_sound():
        print("Warning: Could not create alert sound file. Sound alerts will be disabled.")
    
    # Check camera
    if not check_camera():
        print("Warning: Camera not detected. Please check your webcam connection.")
    
    print("\n" + "=" * 50)
    print("Setup completed!")
    print("=" * 50)
    print("\nTo start monitoring:")
    print("  python area_monitor.py")
    print("\nTo customize settings:")
    print("  Edit config.py")
    print("\nFor help:")
    print("  Read README.md")

if __name__ == "__main__":
    main()






