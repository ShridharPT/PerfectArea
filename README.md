# Area Monitoring System

A real-time person detection system using webcam with zone monitoring capabilities. This system continuously monitors a designated area and triggers alerts when people are detected within the zone.

## Features

- **Real-time Person Detection**: Uses YOLO (You Only Look Once) for accurate and fast person detection
- **Zone Monitoring**: Define a custom monitoring area and ignore movements outside the zone
- **Visual Alerts**: Highlight detected persons with bounding boxes and on-screen alerts
- **Sound Alerts**: Play audio alerts when people are detected (optional)
- **Configurable Settings**: Easy-to-modify configuration file for customization
- **Performance Optimized**: Lightweight and designed to run smoothly on standard laptops
- **User-Friendly**: Well-commented code suitable for beginners

## Requirements

- Python 3.7 or higher
- Webcam (built-in or external)
- Windows, macOS, or Linux

## Installation

1. **Clone or download this project** to your local machine

2. **Install required packages**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Create alert sound file** (optional):
   ```bash
   python create_alert_sound.py
   ```

## Quick Start

1. **Run the monitoring system**:
   ```bash
   python area_monitor.py
   ```

2. **Adjust the monitoring zone** by editing `config.py`:
   - Modify `ZONE_COORDINATES` to define your monitoring area
   - Adjust other settings as needed

3. **Use the controls**:
   - Press `q` to quit
   - Press `r` to reset alerts
   - Press `z` to toggle zone visibility

## Configuration

Edit `config.py` to customize the system:

### Camera Settings
```python
CAMERA_INDEX = 0  # 0 for default webcam, 1 for external camera
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
```

### Detection Settings
```python
CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence for detection (0.0 to 1.0)
NMS_THRESHOLD = 0.4  # Non-Maximum Suppression threshold
```

### Zone Settings
```python
# Define your monitoring zone (relative coordinates 0.0 to 1.0)
ZONE_COORDINATES = [
    (0.2, 0.2),  # Top-left
    (0.8, 0.2),  # Top-right
    (0.8, 0.8),  # Bottom-right
    (0.2, 0.8)   # Bottom-left
]
```

### Alert Settings
```python
ALERT_SOUND_ENABLED = True
ALERT_DURATION = 3  # Duration to show alert in seconds
ALERT_COOLDOWN = 5  # Cooldown period between alerts in seconds
```

## How It Works

1. **Camera Capture**: The system continuously captures video frames from your webcam
2. **Person Detection**: YOLO model analyzes each frame to detect people
3. **Zone Filtering**: Only people within the defined monitoring zone trigger alerts
4. **Alert System**: When people are detected in the zone, visual and audio alerts are triggered
5. **Real-time Display**: Live video feed shows the monitoring zone and detected persons

## File Structure

```
area-monitoring/
├── area_monitor.py          # Main monitoring script
├── config.py               # Configuration settings
├── create_alert_sound.py   # Script to generate alert sound
├── requirements.txt        # Python dependencies
├── alert.wav              # Alert sound file (generated)
└── README.md              # This documentation
```

## Troubleshooting

### Common Issues

1. **Camera not detected**:
   - Make sure your webcam is connected and not being used by another application
   - Try changing `CAMERA_INDEX` in `config.py` (0, 1, 2, etc.)

2. **Poor detection performance**:
   - Adjust `CONFIDENCE_THRESHOLD` in `config.py` (lower = more sensitive)
   - Ensure good lighting conditions
   - Make sure the monitoring zone is properly defined

3. **Sound alerts not working**:
   - Run `python create_alert_sound.py` to generate the alert sound file
   - Check that `ALERT_SOUND_ENABLED = True` in `config.py`
   - Ensure your system has audio capabilities

4. **High CPU usage**:
   - The system uses YOLO nano model for better performance
   - Close other applications to free up resources
   - Reduce camera resolution in `config.py`

### Performance Tips

- **Lighting**: Ensure good lighting for better detection accuracy
- **Zone Size**: Keep the monitoring zone reasonably sized for better performance
- **Background**: Minimize background movement outside the monitoring zone
- **Hardware**: Use a dedicated GPU if available for faster processing

## Customization

### Adding New Detection Classes

The system currently detects people (class 0 in COCO dataset). To detect other objects:

1. Modify the detection filter in `area_monitor.py`:
   ```python
   # Change this line to detect other objects
   if int(box.cls[0]) == 0:  # 0 = person, 1 = bicycle, 2 = car, etc.
   ```

2. Update the alert messages and labels accordingly

### Custom Alert Sounds

Replace `alert.wav` with your own sound file, or modify `create_alert_sound.py` to generate different sounds.

### Visual Customization

Modify colors, fonts, and display elements in `config.py`:
- `ZONE_COLOR`: Color of the monitoring zone
- `BOUNDING_BOX_COLOR`: Color of person bounding boxes
- `TEXT_COLOR`: Color of text overlays

## Technical Details

- **Detection Model**: YOLOv8 nano (ultralytics)
- **Computer Vision**: OpenCV
- **Audio**: Pygame
- **Performance**: Optimized for real-time processing
- **Compatibility**: Cross-platform (Windows, macOS, Linux)

## License

This project is open source and available under the MIT License.

## Support

For issues and questions:
1. Check the troubleshooting section above
2. Review the configuration settings
3. Ensure all dependencies are properly installed
4. Check that your webcam is working with other applications

## Future Enhancements

Potential improvements for future versions:
- Multiple monitoring zones
- Motion detection integration
- Recording and logging capabilities
- Web interface for remote monitoring
- Mobile app integration
- Advanced alert filtering
- Machine learning-based zone adaptation






