"""
Enhanced Unique UI/UX Area Monitoring System
A stunning, animated person detection system with unique visual design
"""

import cv2
import numpy as np
import time
import pygame
import threading
from datetime import datetime
from ultralytics import YOLO

class EnhancedAreaMonitor:
    def __init__(self):
        """Initialize the Enhanced Area Monitoring System"""
        # Initialize pygame for sound alerts
        pygame.mixer.init()
        try:
            self.alert_sound = pygame.mixer.Sound("alert.wav")
        except:
            self.alert_sound = None
        
        # Initialize YOLO model
        print("🤖 Loading AI model...")
        self.model = YOLO('yolov8n.pt')
        print("✅ AI model ready!")
        
        # Initialize camera with simple approach
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("❌ Camera not found. Trying alternative...")
            self.cap = cv2.VideoCapture(1)
            if not self.cap.isOpened():
                raise Exception("No camera available")
        
        # Set camera properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        # Get camera dimensions
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Define monitoring zone (center area)
        center_x, center_y = self.frame_width // 2, self.frame_height // 2
        zone_size = 200
        self.zone_rect = [
            (center_x - zone_size, center_y - zone_size),
            (center_x + zone_size, center_y + zone_size)
        ]
        
        # System variables
        self.alert_active = False
        self.last_alert_time = 0
        self.person_count = 0
        self.fps = 0
        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        
        print(f"📹 Camera: {self.frame_width}x{self.frame_height}")
        print("🎯 Enhanced Area Monitor ready!")
        print("🎮 Controls: Q=Quit, R=Reset, S=Screenshot")
    
    def _is_person_in_zone(self, bbox):
        """Check if person is in monitoring zone"""
        x1, y1, x2, y2 = bbox
        zone_x1, zone_y1 = self.zone_rect[0]
        zone_x2, zone_y2 = self.zone_rect[1]
        
        # Check if any part of person is in zone
        return not (x2 < zone_x1 or x1 > zone_x2 or y2 < zone_y1 or y1 > zone_y2)
    
    def _draw_zone(self, frame):
        """Draw the monitoring zone with unique animated design"""
        x1, y1 = self.zone_rect[0]
        x2, y2 = self.zone_rect[1]
        
        # Animated pulsing effect
        time_factor = time.time() * 3
        pulse_alpha = 0.1 + 0.1 * abs(np.sin(time_factor))
        
        # Create overlay for zone with animation
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), -1)
        cv2.addWeighted(overlay, pulse_alpha, frame, 1 - pulse_alpha, 0, frame)
        
        # Animated border with glow effect
        border_thickness = int(3 + 2 * abs(np.sin(time_factor * 1.5)))
        for i in range(3):
            glow_color = (0, 255 - i * 50, 0)
            thickness = border_thickness + i * 2
            cv2.rectangle(frame, (x1 - i, y1 - i), (x2 + i, y2 + i), glow_color, thickness)
        
        # Animated corner accents with rotation effect
        corner_size = int(15 + 5 * abs(np.sin(time_factor * 2)))
        corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
        colors = [(255, 0, 255), (0, 255, 255), (255, 255, 0), (255, 0, 0)]
        
        for i, (cx, cy) in enumerate(corners):
            # Rotating corner effect
            angle_offset = time_factor * 2 + i * np.pi / 2
            inner_size = int(corner_size * 0.6)
            
            # Outer ring
            cv2.circle(frame, (cx, cy), corner_size, colors[i], -1)
            cv2.circle(frame, (cx, cy), corner_size, (255, 255, 255), 2)
            
            # Inner rotating element
            inner_x = int(cx + inner_size * np.cos(angle_offset))
            inner_y = int(cy + inner_size * np.sin(angle_offset))
            cv2.circle(frame, (inner_x, inner_y), 5, (255, 255, 255), -1)
        
        # Animated zone label with background
        label = "🎯 MONITOR ZONE"
        (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        
        # Label background with animation
        label_bg_color = (0, 100, 0) if not self.alert_active else (100, 0, 0)
        cv2.rectangle(frame, (x1 + 5, y1 - label_height - 15), 
                     (x1 + label_width + 15, y1 - 5), label_bg_color, -1)
        cv2.rectangle(frame, (x1 + 5, y1 - label_height - 15), 
                     (x1 + label_width + 15, y1 - 5), (255, 255, 255), 2)
        
        cv2.putText(frame, label, (x1 + 10, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    def _draw_person(self, frame, bbox, confidence):
        """Draw person detection with unique animated style"""
        x1, y1, x2, y2 = map(int, bbox)
        
        # Animated pulsing effect
        time_factor = time.time() * 4
        pulse_intensity = int(50 + 30 * abs(np.sin(time_factor)))
        
        # Draw person with animated glow effect
        for i in range(3):
            glow_color = (0, 0, 255 - i * 50)
            thickness = 3 + i * 2
            cv2.rectangle(frame, (x1 - i, y1 - i), (x2 + i, y2 + i), glow_color, thickness)
        
        # Main bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        
        # Animated corner markers with pulsing
        corner_size = int(8 + 3 * abs(np.sin(time_factor * 2)))
        corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
        corner_colors = [(0, 255, 255), (255, 0, 255), (255, 255, 0), (0, 255, 0)]
        
        for i, corner in enumerate(corners):
            cv2.circle(frame, corner, corner_size, corner_colors[i], -1)
            cv2.circle(frame, corner, corner_size, (255, 255, 255), 2)
        
        # Enhanced person label with background
        label = f"👤 PERSON {confidence:.2f}"
        (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        
        # Label background with animation
        label_bg_color = (0, 0, 100) if not self.alert_active else (100, 0, 0)
        cv2.rectangle(frame, (x1, y1 - label_height - 15), 
                     (x1 + label_width + 10, y1 - 5), label_bg_color, -1)
        cv2.rectangle(frame, (x1, y1 - label_height - 15), 
                     (x1 + label_width + 10, y1 - 5), (255, 255, 255), 1)
        
        cv2.putText(frame, label, (x1 + 5, y1 - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    def _draw_status_panel(self, frame):
        """Draw enhanced status panel with unique design"""
        panel_width = 250
        panel_height = 160
        panel_x = self.frame_width - panel_width - 10
        panel_y = 10
        
        # Animated panel background with gradient
        time_factor = time.time() * 2
        for i in range(panel_height):
            alpha = 0.8 - (i / panel_height) * 0.3
            color = (int(0 * alpha), int(0 * alpha), int(50 * alpha))
            cv2.line(frame, (panel_x, panel_y + i), (panel_x + panel_width, panel_y + i), color, 1)
        
        # Main panel background
        cv2.rectangle(frame, (panel_x, panel_y), 
                     (panel_x + panel_width, panel_y + panel_height), (0, 0, 50), -1)
        cv2.rectangle(frame, (panel_x, panel_y), 
                     (panel_x + panel_width, panel_y + panel_height), (255, 255, 255), 2)
        
        # Animated title with icon
        title = "📊 SYSTEM STATUS"
        cv2.putText(frame, title, (panel_x + 10, panel_y + 25), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Separator line
        cv2.line(frame, (panel_x + 10, panel_y + 30), (panel_x + panel_width - 10, panel_y + 30), (255, 255, 255), 1)
        
        # FPS with animated color
        fps_color = (0, 255, 0) if self.fps > 20 else (0, 255, 255) if self.fps > 10 else (0, 0, 255)
        fps_text = f"⚡ FPS: {self.fps:.1f}"
        cv2.putText(frame, fps_text, (panel_x + 10, panel_y + 55), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, fps_color, 2)
        
        # People count with animated icon
        people_icon = "👥" if self.person_count > 0 else "👤"
        people_color = (0, 0, 255) if self.person_count > 0 else (0, 255, 0)
        people_text = f"{people_icon} PEOPLE: {self.person_count}"
        cv2.putText(frame, people_text, (panel_x + 10, panel_y + 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, people_color, 2)
        
        # Alert status with animation
        status_icon = "🚨" if self.alert_active else "✅"
        status_text = "ALERT!" if self.alert_active else "SAFE"
        status_color = (0, 0, 255) if self.alert_active else (0, 255, 0)
        
        # Animate alert status
        if self.alert_active:
            pulse_alpha = int(100 + 100 * abs(np.sin(time_factor * 3)))
            status_color = (0, 0, pulse_alpha)
        
        status_display = f"{status_icon} {status_text}"
        cv2.putText(frame, status_display, (panel_x + 10, panel_y + 105), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        
        # System time
        current_time = datetime.now().strftime("%H:%M:%S")
        time_text = f"🕐 {current_time}"
        cv2.putText(frame, time_text, (panel_x + 10, panel_y + 130), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Controls hint
        controls_text = "Q=Quit | R=Reset | S=Screenshot"
        cv2.putText(frame, controls_text, (panel_x + 10, panel_y + 150), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
    
    def _draw_alert(self, frame):
        """Draw enhanced animated alert"""
        if self.alert_active:
            # Animated alert banner with pulsing effect
            time_factor = time.time() * 4
            pulse_intensity = int(50 + 30 * abs(np.sin(time_factor * 2)))
            alert_color = (0, 0, 255 - pulse_intensity)
            
            # Draw gradient alert background
            for i in range(5):
                alpha = 0.8 - i * 0.15
                color = (int(alert_color[0] * alpha), int(alert_color[1] * alpha), int(alert_color[2] * alpha))
                offset = i * 2
                cv2.rectangle(frame, (0 - offset, 0 - offset), 
                             (self.frame_width + offset, 70 + offset), color, -1)
            
            # Main alert banner
            cv2.rectangle(frame, (0, 0), (self.frame_width, 70), (0, 0, 255), -1)
            cv2.rectangle(frame, (0, 0), (self.frame_width, 70), (255, 255, 255), 3)
            
            # Animated alert text with emojis
            alert_emojis = ["🚨", "⚠️", "🔴", "👤"]
            emoji_index = int(time_factor) % len(alert_emojis)
            alert_text = f"{alert_emojis[emoji_index]} ALERT: {self.person_count} PERSON(S) DETECTED!"
            
            # Draw alert text with shadow
            cv2.putText(frame, alert_text, (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)  # Shadow
            cv2.putText(frame, alert_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)  # Main
            
            # Animated timestamp
            timestamp = datetime.now().strftime("%H:%M:%S")
            timestamp_text = f"🕐 {timestamp}"
            cv2.putText(frame, timestamp_text, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Animated border around entire frame
            border_thickness = int(3 + 2 * abs(np.sin(time_factor)))
            cv2.rectangle(frame, (0, 0), (self.frame_width - 1, self.frame_height - 1), (0, 0, 255), border_thickness)
    
    def _calculate_fps(self):
        """Calculate FPS"""
        self.fps_frame_count += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:
            self.fps = self.fps_frame_count / (current_time - self.fps_start_time)
            self.fps_frame_count = 0
            self.fps_start_time = current_time
        
        return self.fps
    
    def _take_screenshot(self, frame):
        """Take screenshot"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"enhanced_monitor_{timestamp}.jpg"
        cv2.imwrite(filename, frame)
        print(f"📸 Screenshot: {filename}")
    
    def run(self):
        """Main monitoring loop"""
        print("🚀 Starting enhanced monitoring...")
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("⚠️ Camera error, retrying...")
                    time.sleep(0.1)
                    continue
                
                # Calculate FPS
                self._calculate_fps()
                
                # Run detection
                results = self.model(frame, conf=0.5, verbose=False)
                
                # Reset person count
                self.person_count = 0
                
                # Draw zone
                self._draw_zone(frame)
                
                # Process detections
                for result in results:
                    boxes = result.boxes
                    if boxes is not None:
                        for box in boxes:
                            if int(box.cls[0]) == 0:  # Person
                                bbox = box.xyxy[0]
                                confidence = float(box.conf[0])
                                
                                if self._is_person_in_zone(bbox):
                                    self.person_count += 1
                                    self._draw_person(frame, bbox, confidence)
                
                # Handle alerts
                current_time = time.time()
                if self.person_count > 0:
                    if not self.alert_active and current_time - self.last_alert_time >= 3:
                        self.alert_active = True
                        self.last_alert_time = current_time
                        if self.alert_sound:
                            threading.Thread(target=self.alert_sound.play, daemon=True).start()
                        print(f"🚨 ALERT: {self.person_count} person(s) detected!")
                else:
                    if self.alert_active and current_time - self.last_alert_time >= 2:
                        self.alert_active = False
                
                # Draw UI elements
                self._draw_status_panel(frame)
                self._draw_alert(frame)
                
                # Display frame with enhanced title
                cv2.imshow("🎯 ENHANCED AREA MONITOR - Unique UI/UX", frame)
                
                # Handle input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    self.alert_active = False
                    self.last_alert_time = 0
                    print("🔄 Alerts reset")
                elif key == ord('s'):
                    self._take_screenshot(frame)
        
        except KeyboardInterrupt:
            print("\n⏹️ Monitoring stopped")
        
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            print("✅ System stopped")

def main():
    """Main function"""
    try:
        monitor = EnhancedAreaMonitor()
        monitor.run()
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()

