"""
Area Monitoring System - Web Application
A real-time person detection system with a web-based interface.
"""

import cv2
import numpy as np
import time
import threading
import base64
import os
from datetime import datetime
from flask import Flask, render_template, Response, jsonify, request
from ultralytics import YOLO
import config
import supabase_config

# Supabase setup
supabase_client = None
try:
    from supabase import create_client
    if supabase_config.SUPABASE_URL != "https://your-project.supabase.co":
        supabase_client = create_client(supabase_config.SUPABASE_URL, supabase_config.SUPABASE_KEY)
        print("✅ Supabase connected!")
    else:
        print("⚠️ Supabase not configured. Update supabase_config.py with your credentials.")
except Exception as e:
    print(f"⚠️ Supabase connection failed: {e}")

app = Flask(__name__)

class AreaMonitorWeb:
    def __init__(self):
        self.is_running = False
        self.show_zone = True
        self.alert_active = False
        self.last_alert_time = 0
        self.alert_start_time = 0
        self.current_fps = 0
        self.fps_frame_count = 0
        self.fps_start_time = time.time()
        self.person_count = 0
        self.total_detections = 0
        self.cap = None
        self.model = None
        self.confidence_threshold = config.CONFIDENCE_THRESHOLD
        self.sound_enabled = config.ALERT_SOUND_ENABLED
        self.frame_width = config.CAMERA_WIDTH
        self.frame_height = config.CAMERA_HEIGHT
        self.zone_points = None
        self.current_frame = None
        self.lock = threading.Lock()
        
        # Zone editing
        self.is_editing_zone = False
        self.zone_edit_points = []
        self.custom_zone_coords = list(config.ZONE_COORDINATES)
        
        # Auto screenshot
        self.auto_screenshot_enabled = True
        self.last_auto_screenshot_time = 0
        self.auto_screenshot_interval = 5  # seconds
        self.screenshot_count = 0
        
        # Load model
        print("Loading YOLO model...")
        self.model = YOLO('yolov8n.pt')
        print("Model loaded!")
        
    def start(self):
        if self.is_running:
            return False
        self.cap = cv2.VideoCapture(config.CAMERA_INDEX)
        if not self.cap.isOpened():
            return False
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.zone_points = self._convert_zone_coordinates()
        self.is_running = True
        return True
        
    def stop(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
            
    def _convert_zone_coordinates(self):
        points = []
        for rel_x, rel_y in self.custom_zone_coords:
            pixel_x = int(rel_x * self.frame_width)
            pixel_y = int(rel_y * self.frame_height)
            points.append((pixel_x, pixel_y))
        return np.array(points, dtype=np.int32)
    
    def _is_point_in_zone(self, point):
        return cv2.pointPolygonTest(self.zone_points, point, False) >= 0
    
    def _is_person_in_zone(self, bbox):
        x1, y1, x2, y2 = bbox
        corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2),
                   ((x1 + x2) // 2, (y1 + y2) // 2)]
        return any(self._is_point_in_zone(c) for c in corners)
    
    def _draw_zone(self, frame):
        overlay = frame.copy()
        cv2.fillPoly(overlay, [self.zone_points], config.ZONE_COLOR)
        cv2.addWeighted(overlay, config.ZONE_ALPHA, frame, 1 - config.ZONE_ALPHA, 0, frame)
        time_factor = time.time() * 3
        pulse_width = int(config.ZONE_THICKNESS + 2 * abs(np.sin(time_factor)))
        cv2.polylines(frame, [self.zone_points], True, config.ZONE_COLOR, pulse_width)
        for point in self.zone_points:
            cv2.circle(frame, tuple(point), 8, (0, 255, 255), -1)
            cv2.circle(frame, tuple(point), 8, (255, 255, 255), 2)

    def _draw_zone_edit_preview(self, frame):
        h, w = frame.shape[:2]
        pixel_points = []
        for rel_x, rel_y in self.zone_edit_points:
            px = int(rel_x * w)
            py = int(rel_y * h)
            pixel_points.append((px, py))
        for i, point in enumerate(pixel_points):
            cv2.circle(frame, point, 12, (255, 165, 0), -1)
            cv2.circle(frame, point, 12, (255, 255, 255), 2)
            cv2.putText(frame, str(i + 1), (point[0] - 5, point[1] + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        if len(pixel_points) > 1:
            for i in range(len(pixel_points) - 1):
                cv2.line(frame, pixel_points[i], pixel_points[i + 1], (255, 165, 0), 2)
        cv2.rectangle(frame, (0, 0), (w, 35), (0, 0, 0), -1)
        text = f"Click to place point {len(self.zone_edit_points) + 1}/4"
        cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
            
    def _calculate_fps(self):
        self.fps_frame_count += 1
        current_time = time.time()
        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_frame_count / (current_time - self.fps_start_time)
            self.fps_frame_count = 0
            self.fps_start_time = current_time
        return self.current_fps
        
    def get_frame(self):
        if not self.is_running or self.cap is None:
            return None
            
        ret, frame = self.cap.read()
        if not ret:
            return None
            
        with self.lock:
            self.current_frame = frame.copy()
            fps = self._calculate_fps()
            
            results = self.model(frame, conf=self.confidence_threshold, verbose=False)
            person_count = 0
            current_time = time.time()
            
            if self.alert_active and current_time - self.alert_start_time >= config.ALERT_DURATION:
                self.alert_active = False
                
            if self.show_zone and not self.is_editing_zone:
                self._draw_zone(frame)
                
            if self.is_editing_zone and len(self.zone_edit_points) > 0:
                self._draw_zone_edit_preview(frame)
                
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        if int(box.cls[0]) == 0:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            conf = float(box.conf[0])
                            if self._is_person_in_zone((x1, y1, x2, y2)):
                                person_count += 1
                                cv2.rectangle(frame, (x1, y1), (x2, y2), 
                                            config.BOUNDING_BOX_COLOR, 
                                            config.BOUNDING_BOX_THICKNESS)
                                label = f"Person {conf:.2f}"
                                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                                cv2.rectangle(frame, (x1, y1 - h - 10), (x1 + w + 10, y1), (0, 0, 0), -1)
                                cv2.putText(frame, label, (x1 + 5, y1 - 5),
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                                           
            self.person_count = person_count
            
            if person_count > 0:
                if not self.alert_active and current_time - self.last_alert_time >= config.ALERT_COOLDOWN:
                    self.alert_active = True
                    self.alert_start_time = current_time
                    self.last_alert_time = current_time
                    self.total_detections += 1
                    
                # Auto screenshot every 5 seconds when person detected
                if self.auto_screenshot_enabled and current_time - self.last_auto_screenshot_time >= self.auto_screenshot_interval:
                    self._auto_screenshot(frame, person_count)
                    self.last_auto_screenshot_time = current_time
                    
                if self.alert_active:
                    cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 200), -1)
                    cv2.putText(frame, f"ALERT: {person_count} Person(s) Detected!", 
                               (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                               
            # Draw info overlay
            cv2.rectangle(frame, (frame.shape[1]-150, 0), (frame.shape[1], 60), (0, 0, 0), -1)
            cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1]-140, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, f"People: {person_count}", (frame.shape[1]-140, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                       
        return frame
    
    def _auto_screenshot(self, frame, person_count):
        """Take automatic screenshot when person detected and upload to Supabase"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.screenshot_count += 1
        filename = f"auto_capture_{timestamp}_{self.screenshot_count:04d}.jpg"
        
        # Save locally
        cv2.imwrite(filename, frame)
        print(f"📸 Auto-captured: {filename} ({person_count} person(s) detected)")
        
        # Upload to Supabase in background thread
        if supabase_client:
            threading.Thread(
                target=self._upload_to_supabase,
                args=(filename, frame, person_count, timestamp),
                daemon=True
            ).start()
            
    def _upload_to_supabase(self, filename, frame, person_count, timestamp):
        """Upload screenshot and log to Supabase"""
        try:
            # Encode image to bytes
            _, buffer = cv2.imencode('.jpg', frame)
            image_bytes = buffer.tobytes()
            
            # Upload to storage
            storage_path = f"detections/{filename}"
            supabase_client.storage.from_(supabase_config.STORAGE_BUCKET).upload(
                storage_path,
                image_bytes,
                {"content-type": "image/jpeg"}
            )
            
            # Get public URL
            image_url = supabase_client.storage.from_(supabase_config.STORAGE_BUCKET).get_public_url(storage_path)
            
            # Insert detection record
            detection_data = {
                "timestamp": datetime.now().isoformat(),
                "person_count": person_count,
                "image_url": image_url,
                "filename": filename,
                "confidence_threshold": self.confidence_threshold
            }
            
            supabase_client.table(supabase_config.DETECTIONS_TABLE).insert(detection_data).execute()
            print(f"☁️ Uploaded to Supabase: {filename}")
            
        except Exception as e:
            print(f"❌ Supabase upload failed: {e}")
        
    def add_zone_point(self, rel_x, rel_y):
        if len(self.zone_edit_points) < 4:
            self.zone_edit_points.append((rel_x, rel_y))
            if len(self.zone_edit_points) == 4:
                self.custom_zone_coords = self.zone_edit_points.copy()
                self.zone_points = self._convert_zone_coordinates()
                self.zone_edit_points = []
                self.is_editing_zone = False
                return True
        return False
        
    def get_status(self):
        return {
            'is_running': self.is_running,
            'person_count': self.person_count,
            'total_detections': self.total_detections,
            'alert_active': self.alert_active,
            'fps': round(self.current_fps, 1),
            'show_zone': self.show_zone,
            'is_editing_zone': self.is_editing_zone,
            'zone_points_count': len(self.zone_edit_points),
            'confidence': self.confidence_threshold,
            'auto_screenshot': self.auto_screenshot_enabled,
            'screenshot_count': self.screenshot_count
        }

monitor = AreaMonitorWeb()


def generate_frames():
    while True:
        frame = monitor.get_frame()
        if frame is None:
            time.sleep(0.1)
            continue
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret:
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/start', methods=['POST'])
def start_monitoring():
    success = monitor.start()
    return jsonify({'success': success})

@app.route('/api/stop', methods=['POST'])
def stop_monitoring():
    monitor.stop()
    return jsonify({'success': True})

@app.route('/api/toggle_zone', methods=['POST'])
def toggle_zone():
    monitor.show_zone = not monitor.show_zone
    return jsonify({'show_zone': monitor.show_zone})

@app.route('/api/reset_alerts', methods=['POST'])
def reset_alerts():
    monitor.alert_active = False
    monitor.last_alert_time = 0
    monitor.total_detections = 0
    return jsonify({'success': True})

@app.route('/api/set_confidence', methods=['POST'])
def set_confidence():
    data = request.json
    monitor.confidence_threshold = float(data.get('confidence', 0.5))
    return jsonify({'confidence': monitor.confidence_threshold})

@app.route('/api/start_zone_edit', methods=['POST'])
def start_zone_edit():
    if not monitor.is_running:
        return jsonify({'success': False, 'message': 'Start monitoring first'})
    monitor.is_editing_zone = True
    monitor.zone_edit_points = []
    return jsonify({'success': True})

@app.route('/api/cancel_zone_edit', methods=['POST'])
def cancel_zone_edit():
    monitor.is_editing_zone = False
    monitor.zone_edit_points = []
    return jsonify({'success': True})

@app.route('/api/add_zone_point', methods=['POST'])
def add_zone_point():
    data = request.json
    rel_x = float(data.get('x', 0))
    rel_y = float(data.get('y', 0))
    completed = monitor.add_zone_point(rel_x, rel_y)
    return jsonify({
        'success': True, 
        'completed': completed,
        'points_count': len(monitor.zone_edit_points)
    })

@app.route('/api/status')
def get_status():
    return jsonify(monitor.get_status())

@app.route('/api/screenshot', methods=['POST'])
def take_screenshot():
    if monitor.current_frame is not None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"screenshot_{timestamp}.jpg"
        cv2.imwrite(filename, monitor.current_frame)
        return jsonify({'success': True, 'filename': filename})
    return jsonify({'success': False})

@app.route('/api/toggle_auto_screenshot', methods=['POST'])
def toggle_auto_screenshot():
    monitor.auto_screenshot_enabled = not monitor.auto_screenshot_enabled
    return jsonify({'auto_screenshot': monitor.auto_screenshot_enabled})

@app.route('/api/supabase_status')
def supabase_status():
    return jsonify({
        'connected': supabase_client is not None,
        'url': supabase_config.SUPABASE_URL if supabase_client else None
    })

@app.route('/api/detection_history')
def detection_history():
    if not supabase_client:
        return jsonify({'success': False, 'message': 'Supabase not connected', 'data': []})
    try:
        response = supabase_client.table(supabase_config.DETECTIONS_TABLE)\
            .select("*")\
            .order("timestamp", desc=True)\
            .limit(50)\
            .execute()
        return jsonify({'success': True, 'data': response.data})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e), 'data': []})

@app.route('/api/detection_stats')
def detection_stats():
    if not supabase_client:
        return jsonify({'success': False, 'message': 'Supabase not connected'})
    try:
        # Get total count
        response = supabase_client.table(supabase_config.DETECTIONS_TABLE)\
            .select("*", count="exact")\
            .execute()
        total_detections = response.count or 0
        
        # Get today's count
        today = datetime.now().strftime("%Y-%m-%d")
        today_response = supabase_client.table(supabase_config.DETECTIONS_TABLE)\
            .select("*", count="exact")\
            .gte("timestamp", f"{today}T00:00:00")\
            .execute()
        today_detections = today_response.count or 0
        
        return jsonify({
            'success': True,
            'total_detections': total_detections,
            'today_detections': today_detections
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
