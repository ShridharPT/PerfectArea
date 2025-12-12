"""
Area Monitoring System
A real-time person detection system using webcam with zone monitoring capabilities.

Author: AI Assistant
Date: 2024
"""

import cv2
import numpy as np
import time
import pygame
import threading
from datetime import datetime
from ultralytics import YOLO
import config

class AreaMonitor:
    def __init__(self):
        """Initialize the Area Monitoring System"""
        # Initialize pygame for sound alerts
        if config.ALERT_SOUND_ENABLED:
            pygame.mixer.init()
            try:
                self.alert_sound = pygame.mixer.Sound(config.ALERT_SOUND_FILE)
            except pygame.error:
                print(f"Warning: Could not load alert sound file '{config.ALERT_SOUND_FILE}'")
                print("Sound alerts will be disabled. You can create a simple alert.wav file or disable sound alerts in config.py")
                self.alert_sound = None
        else:
            self.alert_sound = None
        
        # Initialize YOLO model
        print("Loading YOLO model...")
        self.model = YOLO('yolov8n.pt')  # nano version for better performance
        print("YOLO model loaded successfully!")
        
        # Initialize camera
        self.cap = cv2.VideoCapture(config.CAMERA_INDEX)
        if not self.cap.isOpened():
            raise Exception(f"Could not open camera {config.CAMERA_INDEX}")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        
        # Get actual camera dimensions
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Convert zone coordinates to pixel coordinates
        self.zone_points = self._convert_zone_coordinates()
        
        # Alert system variables
        self.last_alert_time = 0
        self.alert_active = False
        self.alert_start_time = 0
        
        # FPS calculation
        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        self.current_fps = 0
        
        # Screenshot counter
        self.screenshot_counter = 0
        
        print(f"Camera initialized: {self.frame_width}x{self.frame_height}")
        print("🎯 Area Monitoring System ready!")
        print("🎮 Controls:")
        print("   'q' - Quit")
        print("   'r' - Reset alerts") 
        print("   'z' - Toggle zone visibility")
        print("   's' - Screenshot")
        print("🚀 Starting enhanced monitoring...")
    
    def _convert_zone_coordinates(self):
        """Convert relative zone coordinates to pixel coordinates"""
        points = []
        for rel_x, rel_y in config.ZONE_COORDINATES:
            pixel_x = int(rel_x * self.frame_width)
            pixel_y = int(rel_y * self.frame_height)
            points.append((pixel_x, pixel_y))
        return np.array(points, dtype=np.int32)
    
    def _is_point_in_zone(self, point):
        """Check if a point is inside the monitoring zone"""
        return cv2.pointPolygonTest(self.zone_points, point, False) >= 0
    
    def _is_person_in_zone(self, person_bbox):
        """Check if a person (bounding box) is inside the monitoring zone"""
        x1, y1, x2, y2 = person_bbox
        
        # Check if any corner of the bounding box is in the zone
        corners = [
            (x1, y1),  # Top-left
            (x2, y1),  # Top-right
            (x1, y2),  # Bottom-left
            (x2, y2),  # Bottom-right
            ((x1 + x2) // 2, (y1 + y2) // 2)  # Center
        ]
        
        for corner in corners:
            if self._is_point_in_zone(corner):
                return True
        return False
    
    def _draw_zone(self, frame):
        """Draw the monitoring zone on the frame with enhanced UI"""
        # Create a copy of the frame for overlay
        overlay = frame.copy()
        
        # Draw filled polygon for zone with gradient effect
        cv2.fillPoly(overlay, [self.zone_points], config.ZONE_COLOR)
        
        # Blend the overlay with the original frame
        cv2.addWeighted(overlay, config.ZONE_ALPHA, frame, 1 - config.ZONE_ALPHA, 0, frame)
        
        # Draw animated zone outline with pulsing effect
        time_factor = time.time() * 3  # Speed of animation
        pulse_width = int(config.ZONE_THICKNESS + 2 * abs(np.sin(time_factor)))
        
        # Draw multiple outline layers for glow effect
        for i in range(3):
            color_intensity = max(0, 255 - i * 80)
            glow_color = (0, color_intensity, 0)
            thickness = pulse_width + i * 2
            cv2.polylines(frame, [self.zone_points], True, glow_color, thickness)
        
        # Draw corner markers
        corner_size = 15
        for i, point in enumerate(self.zone_points):
            # Different colors for each corner
            corner_colors = [(0, 255, 255), (255, 0, 255), (255, 255, 0), (0, 255, 255)]
            cv2.circle(frame, point, corner_size, corner_colors[i], -1)
            cv2.circle(frame, point, corner_size, (255, 255, 255), 2)
        
        # Add animated zone label with background
        label_text = "🔍 MONITORING ZONE"
        font_scale = 0.8
        thickness = 2
        (text_width, text_height), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        
        # Animated background for label
        label_x = self.zone_points[0][0]
        label_y = self.zone_points[0][1] - 20
        label_bg_color = (0, 100, 0) if not self.alert_active else (0, 0, 100)
        
        # Draw background rectangle with rounded corners effect
        cv2.rectangle(frame, (label_x - 10, label_y - text_height - 10), 
                     (label_x + text_width + 10, label_y + 5), label_bg_color, -1)
        cv2.rectangle(frame, (label_x - 10, label_y - text_height - 10), 
                     (label_x + text_width + 10, label_y + 5), (255, 255, 255), 2)
        
        # Draw the label text
        cv2.putText(frame, label_text, (label_x, label_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
    
    def _play_alert_sound(self):
        """Play alert sound in a separate thread"""
        if self.alert_sound:
            def play_sound():
                self.alert_sound.play()
            threading.Thread(target=play_sound, daemon=True).start()
    
    def _show_alert(self, frame, person_count):
        """Display enhanced visual alert on the frame"""
        # Animated alert text with emojis
        alert_emojis = ["🚨", "⚠️", "🔴", "👤"]
        time_factor = time.time() * 4
        emoji_index = int(time_factor) % len(alert_emojis)
        alert_text = f"{alert_emojis[emoji_index]} ALERT: {person_count} PERSON(S) DETECTED!"
        
        # Get text size for background rectangle
        (text_width, text_height), _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
        
        # Animated pulsing background
        pulse_intensity = int(50 + 30 * abs(np.sin(time_factor * 2)))
        bg_color = (0, 0, 255 - pulse_intensity)
        
        # Draw gradient background with multiple rectangles
        for i in range(5):
            alpha = 0.8 - i * 0.15
            color = (int(bg_color[0] * alpha), int(bg_color[1] * alpha), int(bg_color[2] * alpha))
            offset = i * 2
            cv2.rectangle(frame, (10 - offset, 10 - offset), 
                         (text_width + 20 + offset, text_height + 30 + offset), color, -1)
        
        # Draw main background rectangle
        cv2.rectangle(frame, (10, 10), (text_width + 20, text_height + 30), (0, 0, 255), -1)
        cv2.rectangle(frame, (10, 10), (text_width + 20, text_height + 30), (255, 255, 255), 3)
        
        # Draw alert text with shadow effect
        cv2.putText(frame, alert_text, (22, 37), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)  # Shadow
        cv2.putText(frame, alert_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)  # Main text
        
        # Draw animated timestamp with background
        timestamp = datetime.now().strftime("%H:%M:%S")
        timestamp_text = f"🕐 {timestamp}"
        (ts_width, ts_height), _ = cv2.getTextSize(timestamp_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        
        # Timestamp background
        cv2.rectangle(frame, (15, 50), (ts_width + 25, ts_height + 60), (0, 0, 0), -1)
        cv2.rectangle(frame, (15, 50), (ts_width + 25, ts_height + 60), (255, 255, 255), 2)
        cv2.putText(frame, timestamp_text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw animated border around the entire frame
        border_thickness = int(3 + 2 * abs(np.sin(time_factor)))
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), (0, 0, 255), border_thickness)
    
    def _calculate_fps(self):
        """Calculate and return current FPS"""
        self.fps_frame_count += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:  # Update FPS every second
            self.current_fps = self.fps_frame_count / (current_time - self.fps_start_time)
            self.fps_frame_count = 0
            self.fps_start_time = current_time
        
        return self.current_fps
    
    def _draw_info_panel(self, frame, person_count, fps):
        """Draw enhanced information panel on the frame"""
        y_offset = 30
        panel_width = 250
        panel_height = 140
        
        # Enhanced background for info panel with gradient
        panel_x = self.frame_width - panel_width - 10
        panel_y = 10
        
        # Draw gradient background
        for i in range(panel_height):
            alpha = 0.8 - (i / panel_height) * 0.3
            color = (int(0 * alpha), int(0 * alpha), int(50 * alpha))
            cv2.line(frame, (panel_x, panel_y + i), (panel_x + panel_width, panel_y + i), color, 1)
        
        # Main panel background
        cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (0, 0, 50), -1)
        cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (255, 255, 255), 2)
        
        # Panel title with icon
        title_text = "📊 SYSTEM STATUS"
        cv2.putText(frame, title_text, (panel_x + 10, panel_y + 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw separator line
        cv2.line(frame, (panel_x + 10, panel_y + 25), (panel_x + panel_width - 10, panel_y + 25), (255, 255, 255), 1)
        
        y_offset = panel_y + 45
        
        # FPS with icon and color coding
        if config.SHOW_FPS:
            fps_color = (0, 255, 0) if fps > 20 else (0, 255, 255) if fps > 10 else (0, 0, 255)
            fps_text = f"⚡ FPS: {fps:.1f}"
            cv2.putText(frame, fps_text, (panel_x + 10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, fps_color, 2)
            y_offset += 25
        
        # Detection count with animated icon
        if config.SHOW_DETECTION_COUNT:
            detection_icon = "👥" if person_count > 0 else "👤"
            count_color = (0, 0, 255) if person_count > 0 else (0, 255, 0)
            count_text = f"{detection_icon} People: {person_count}"
            cv2.putText(frame, count_text, (panel_x + 10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, count_color, 2)
            y_offset += 25
        
        # Status with animated indicator
        status_icon = "🚨" if self.alert_active else "✅"
        status_text = "ALERT!" if self.alert_active else "Monitoring"
        status_color = (0, 0, 255) if self.alert_active else (0, 255, 0)
        
        # Animate status text
        if self.alert_active:
            time_factor = time.time() * 3
            pulse_alpha = int(100 + 100 * abs(np.sin(time_factor)))
            status_color = (0, 0, pulse_alpha)
        
        status_display = f"{status_icon} {status_text}"
        cv2.putText(frame, status_display, (panel_x + 10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        
        # Add system time
        current_time = datetime.now().strftime("%H:%M:%S")
        time_text = f"🕐 {current_time}"
        cv2.putText(frame, time_text, (panel_x + 10, y_offset + 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    def _take_screenshot(self, frame):
        """Take a screenshot of the current frame"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"screenshot_{timestamp}_{self.screenshot_counter:03d}.jpg"
        cv2.imwrite(filename, frame)
        self.screenshot_counter += 1
        print(f"📸 Screenshot saved: {filename}")
    
    def run(self):
        """Main monitoring loop"""
        print("Starting area monitoring...")
        print("Controls:")
        print("  'q' - Quit")
        print("  'r' - Reset alerts")
        print("  'z' - Toggle zone visibility")
        
        show_zone = True
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Error: Could not read frame from camera")
                    break
                
                # Calculate FPS
                fps = self._calculate_fps()
                
                # Run YOLO detection
                results = self.model(frame, conf=config.CONFIDENCE_THRESHOLD, verbose=False)
                
                # Process detections
                person_count = 0
                current_time = time.time()
                
                # Reset alert if cooldown period has passed
                if self.alert_active and current_time - self.alert_start_time >= config.ALERT_DURATION:
                    self.alert_active = False
                
                # Draw zone if enabled
                if show_zone:
                    self._draw_zone(frame)
                
                # Process each detection
                for result in results:
                    boxes = result.boxes
                    if boxes is not None:
                        for box in boxes:
                            # Check if it's a person (class 0 in COCO dataset)
                            if int(box.cls[0]) == 0:  # Person class
                                # Get bounding box coordinates
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                confidence = float(box.conf[0])
                                
                                # Check if person is in the monitoring zone
                                if self._is_person_in_zone((x1, y1, x2, y2)):
                                    person_count += 1
                                    
                                    # Enhanced bounding box with glow effect
                                    time_factor = time.time() * 2
                                    glow_intensity = int(50 + 30 * abs(np.sin(time_factor)))
                                    
                                    # Draw multiple box layers for glow effect
                                    for i in range(3):
                                        glow_color = (0, 0, 255 - i * 50)
                                        thickness = config.BOUNDING_BOX_THICKNESS + i * 2
                                        cv2.rectangle(frame, (x1 - i, y1 - i), (x2 + i, y2 + i), glow_color, thickness)
                                    
                                    # Draw main bounding box
                                    cv2.rectangle(frame, (x1, y1), (x2, y2), config.BOUNDING_BOX_COLOR, config.BOUNDING_BOX_THICKNESS)
                                    
                                    # Draw corner markers
                                    corner_size = 8
                                    corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
                                    for corner in corners:
                                        cv2.circle(frame, corner, corner_size, (0, 255, 255), -1)
                                        cv2.circle(frame, corner, corner_size, (255, 255, 255), 2)
                                    
                                    # Enhanced confidence label with background
                                    label = f"👤 Person {confidence:.2f}"
                                    (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                                    
                                    # Label background
                                    cv2.rectangle(frame, (x1, y1 - label_height - 15), 
                                                (x1 + label_width + 10, y1 - 5), (0, 0, 0), -1)
                                    cv2.rectangle(frame, (x1, y1 - label_height - 15), 
                                                (x1 + label_width + 10, y1 - 5), (255, 255, 255), 1)
                                    
                                    # Draw label text
                                    cv2.putText(frame, label, (x1 + 5, y1 - 10), 
                                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Handle alerts
                if person_count > 0:
                    # Check if we should trigger a new alert
                    if not self.alert_active and current_time - self.last_alert_time >= config.ALERT_COOLDOWN:
                        self.alert_active = True
                        self.alert_start_time = current_time
                        self.last_alert_time = current_time
                        
                        # Play alert sound
                        self._play_alert_sound()
                        
                        print(f"ALERT: {person_count} person(s) detected in monitoring zone!")
                    
                    # Show visual alert
                    self._show_alert(frame, person_count)
                
                # Draw information panel
                self._draw_info_panel(frame, person_count, fps)
                
                # Display the frame
                cv2.imshow(config.WINDOW_NAME, frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    self.alert_active = False
                    self.last_alert_time = 0
                    print("🔄 Alerts reset")
                elif key == ord('z'):
                    show_zone = not show_zone
                    print(f"👁️ Zone visibility: {'ON' if show_zone else 'OFF'}")
                elif key == ord('s'):
                    self._take_screenshot(frame)
        
        except KeyboardInterrupt:
            print("\nMonitoring stopped by user")
        
        finally:
            # Cleanup
            self.cap.release()
            cv2.destroyAllWindows()
            print("Area monitoring system stopped")

def main():
    """Main function to run the area monitoring system"""
    try:
        monitor = AreaMonitor()
        monitor.run()
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure your webcam is connected and not being used by another application.")

if __name__ == "__main__":
    main()
