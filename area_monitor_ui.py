"""
Area Monitoring System - Modern GUI
A real-time person detection system with a user-friendly interface.
"""

import cv2
import numpy as np
import time
import pygame
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from datetime import datetime
from ultralytics import YOLO
import config


class AreaMonitorUI:
    def __init__(self):
        """Initialize the Area Monitoring System with GUI"""
        self.root = tk.Tk()
        self.root.title("🎯 Area Monitoring System")
        self.root.geometry("1100x700")
        self.root.configure(bg='#1a1a2e')
        self.root.resizable(True, True)
        
        # State variables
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
        self.alert_sound = None
        
        # Zone editing state
        self.is_editing_zone = False
        self.zone_edit_points = []
        self.custom_zone_coords = list(config.ZONE_COORDINATES)
        
        # Initialize pygame for sound
        if config.ALERT_SOUND_ENABLED:
            pygame.mixer.init()
            try:
                self.alert_sound = pygame.mixer.Sound(config.ALERT_SOUND_FILE)
            except:
                self.alert_sound = None
        
        self._setup_styles()
        self._create_ui()
        self._load_model()
        
    def _setup_styles(self):
        """Setup custom styles for ttk widgets"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure styles
        style.configure('Title.TLabel', font=('Segoe UI', 18, 'bold'), 
                       foreground='#00d4ff', background='#1a1a2e')
        style.configure('Header.TLabel', font=('Segoe UI', 12, 'bold'), 
                       foreground='#ffffff', background='#16213e')
        style.configure('Info.TLabel', font=('Segoe UI', 10), 
                       foreground='#b8b8b8', background='#16213e')
        style.configure('Status.TLabel', font=('Segoe UI', 11, 'bold'), 
                       foreground='#00ff88', background='#16213e')
        style.configure('Alert.TLabel', font=('Segoe UI', 11, 'bold'), 
                       foreground='#ff4757', background='#16213e')
        
        # Button styles
        style.configure('Start.TButton', font=('Segoe UI', 11, 'bold'), 
                       padding=10)
        style.configure('Control.TButton', font=('Segoe UI', 10), 
                       padding=8)
        
    def _create_ui(self):
        """Create the main UI layout"""
        # Main container
        main_frame = tk.Frame(self.root, bg='#1a1a2e')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title bar
        title_frame = tk.Frame(main_frame, bg='#1a1a2e')
        title_frame.pack(fill=tk.X, pady=(0, 10))
        
        title_label = ttk.Label(title_frame, text="🎯 Area Monitoring System", 
                               style='Title.TLabel')
        title_label.pack(side=tk.LEFT)
        
        # Time display
        self.time_label = ttk.Label(title_frame, text="", style='Info.TLabel')
        self.time_label.pack(side=tk.RIGHT)
        self._update_time()
        
        # Content area
        content_frame = tk.Frame(main_frame, bg='#1a1a2e')
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left panel - Video feed
        self._create_video_panel(content_frame)
        
        # Right panel - Controls and info
        self._create_control_panel(content_frame)
        
        # Bottom status bar
        self._create_status_bar(main_frame)
        
    def _create_video_panel(self, parent):
        """Create the video display panel"""
        video_frame = tk.Frame(parent, bg='#16213e', relief=tk.RIDGE, bd=2)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Video header
        header = tk.Frame(video_frame, bg='#0f3460', height=40)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        
        ttk.Label(header, text="📹 Live Camera Feed", style='Header.TLabel',
                 background='#0f3460').pack(side=tk.LEFT, padx=10, pady=8)
        
        self.fps_label = ttk.Label(header, text="FPS: 0.0", style='Info.TLabel',
                                   background='#0f3460')
        self.fps_label.pack(side=tk.RIGHT, padx=10, pady=8)
        
        # Video canvas
        self.video_canvas = tk.Canvas(video_frame, bg='#000000', 
                                      width=640, height=480,
                                      highlightthickness=0)
        self.video_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Placeholder text
        self.video_canvas.create_text(320, 240, text="Click 'Start Monitoring' to begin",
                                      fill='#666666', font=('Segoe UI', 14))

    def _create_control_panel(self, parent):
        """Create the control and information panel"""
        control_frame = tk.Frame(parent, bg='#16213e', relief=tk.RIDGE, bd=2, width=300)
        control_frame.pack(side=tk.RIGHT, fill=tk.Y)
        control_frame.pack_propagate(False)
        
        # Control header
        header = tk.Frame(control_frame, bg='#0f3460', height=40)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        
        ttk.Label(header, text="⚙️ Control Panel", style='Header.TLabel',
                 background='#0f3460').pack(side=tk.LEFT, padx=10, pady=8)
        
        # Main controls section
        controls = tk.Frame(control_frame, bg='#16213e')
        controls.pack(fill=tk.X, padx=10, pady=15)
        
        # Start/Stop button
        self.start_btn = tk.Button(controls, text="▶ Start Monitoring", 
                                   font=('Segoe UI', 12, 'bold'),
                                   bg='#00d4ff', fg='#000000',
                                   activebackground='#00a8cc',
                                   relief=tk.FLAT, cursor='hand2',
                                   command=self.toggle_monitoring)
        self.start_btn.pack(fill=tk.X, pady=5, ipady=8)
        
        # Toggle zone button
        self.zone_btn = tk.Button(controls, text="👁 Toggle Zone", 
                                  font=('Segoe UI', 10),
                                  bg='#4a4a6a', fg='#ffffff',
                                  activebackground='#5a5a7a',
                                  relief=tk.FLAT, cursor='hand2',
                                  command=self.toggle_zone)
        self.zone_btn.pack(fill=tk.X, pady=5, ipady=5)
        
        # Reset alerts button
        self.reset_btn = tk.Button(controls, text="🔄 Reset Alerts", 
                                   font=('Segoe UI', 10),
                                   bg='#4a4a6a', fg='#ffffff',
                                   activebackground='#5a5a7a',
                                   relief=tk.FLAT, cursor='hand2',
                                   command=self.reset_alerts)
        self.reset_btn.pack(fill=tk.X, pady=5, ipady=5)
        
        # Screenshot button
        self.screenshot_btn = tk.Button(controls, text="📸 Screenshot", 
                                        font=('Segoe UI', 10),
                                        bg='#4a4a6a', fg='#ffffff',
                                        activebackground='#5a5a7a',
                                        relief=tk.FLAT, cursor='hand2',
                                        command=self.take_screenshot)
        self.screenshot_btn.pack(fill=tk.X, pady=5, ipady=5)
        
        # Edit Zone button
        self.edit_zone_btn = tk.Button(controls, text="✏️ Edit Zone", 
                                       font=('Segoe UI', 10),
                                       bg='#4a4a6a', fg='#ffffff',
                                       activebackground='#5a5a7a',
                                       relief=tk.FLAT, cursor='hand2',
                                       command=self.start_zone_edit)
        self.edit_zone_btn.pack(fill=tk.X, pady=5, ipady=5)
        
        # Separator
        ttk.Separator(control_frame, orient='horizontal').pack(fill=tk.X, padx=10, pady=10)
        
        # Statistics section
        stats_header = tk.Frame(control_frame, bg='#16213e')
        stats_header.pack(fill=tk.X, padx=10)
        ttk.Label(stats_header, text="📊 Statistics", style='Header.TLabel').pack(anchor=tk.W)
        
        stats_frame = tk.Frame(control_frame, bg='#1a1a2e', relief=tk.SUNKEN, bd=1)
        stats_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Detection count
        row1 = tk.Frame(stats_frame, bg='#1a1a2e')
        row1.pack(fill=tk.X, padx=10, pady=8)
        ttk.Label(row1, text="👥 People Detected:", style='Info.TLabel',
                 background='#1a1a2e').pack(side=tk.LEFT)
        self.detection_label = ttk.Label(row1, text="0", style='Status.TLabel',
                                         background='#1a1a2e')
        self.detection_label.pack(side=tk.RIGHT)
        
        # Total detections
        row2 = tk.Frame(stats_frame, bg='#1a1a2e')
        row2.pack(fill=tk.X, padx=10, pady=8)
        ttk.Label(row2, text="📈 Total Alerts:", style='Info.TLabel',
                 background='#1a1a2e').pack(side=tk.LEFT)
        self.total_label = ttk.Label(row2, text="0", style='Info.TLabel',
                                     background='#1a1a2e')
        self.total_label.pack(side=tk.RIGHT)
        
        # Separator
        ttk.Separator(control_frame, orient='horizontal').pack(fill=tk.X, padx=10, pady=10)
        
        # Alert status section
        alert_header = tk.Frame(control_frame, bg='#16213e')
        alert_header.pack(fill=tk.X, padx=10)
        ttk.Label(alert_header, text="🚨 Alert Status", style='Header.TLabel').pack(anchor=tk.W)
        
        self.alert_frame = tk.Frame(control_frame, bg='#1a1a2e', relief=tk.SUNKEN, bd=1)
        self.alert_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.alert_status_label = tk.Label(self.alert_frame, text="✅ No Alert",
                                           font=('Segoe UI', 14, 'bold'),
                                           bg='#1a1a2e', fg='#00ff88')
        self.alert_status_label.pack(pady=15)
        
        # Settings section
        ttk.Separator(control_frame, orient='horizontal').pack(fill=tk.X, padx=10, pady=10)
        
        settings_header = tk.Frame(control_frame, bg='#16213e')
        settings_header.pack(fill=tk.X, padx=10)
        ttk.Label(settings_header, text="⚡ Quick Settings", style='Header.TLabel').pack(anchor=tk.W)
        
        settings_frame = tk.Frame(control_frame, bg='#16213e')
        settings_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Confidence slider
        ttk.Label(settings_frame, text="Confidence Threshold:", 
                 style='Info.TLabel').pack(anchor=tk.W)
        self.confidence_var = tk.DoubleVar(value=config.CONFIDENCE_THRESHOLD)
        self.confidence_slider = ttk.Scale(settings_frame, from_=0.1, to=0.9,
                                           variable=self.confidence_var,
                                           orient=tk.HORIZONTAL)
        self.confidence_slider.pack(fill=tk.X, pady=5)
        
        self.confidence_label = ttk.Label(settings_frame, 
                                          text=f"{config.CONFIDENCE_THRESHOLD:.1f}",
                                          style='Info.TLabel')
        self.confidence_label.pack(anchor=tk.E)
        self.confidence_slider.configure(command=self._update_confidence_label)
        
        # Sound toggle
        self.sound_var = tk.BooleanVar(value=config.ALERT_SOUND_ENABLED)
        sound_check = tk.Checkbutton(settings_frame, text="🔊 Sound Alerts",
                                     variable=self.sound_var,
                                     font=('Segoe UI', 10),
                                     bg='#16213e', fg='#ffffff',
                                     selectcolor='#0f3460',
                                     activebackground='#16213e',
                                     activeforeground='#ffffff')
        sound_check.pack(anchor=tk.W, pady=5)

    def _create_status_bar(self, parent):
        """Create the bottom status bar"""
        status_frame = tk.Frame(parent, bg='#0f3460', height=30)
        status_frame.pack(fill=tk.X, pady=(10, 0))
        status_frame.pack_propagate(False)
        
        self.status_label = ttk.Label(status_frame, text="⏸ System Ready - Click Start to begin",
                                      style='Info.TLabel', background='#0f3460')
        self.status_label.pack(side=tk.LEFT, padx=10, pady=5)
        
        # Model status
        self.model_label = ttk.Label(status_frame, text="🤖 Model: Loading...",
                                     style='Info.TLabel', background='#0f3460')
        self.model_label.pack(side=tk.RIGHT, padx=10, pady=5)
        
    def _load_model(self):
        """Load YOLO model in background"""
        def load():
            try:
                self.model = YOLO('yolov8n.pt')
                self.root.after(0, lambda: self.model_label.configure(text="🤖 Model: YOLOv8n ✓"))
                self.root.after(0, lambda: self.status_label.configure(text="✅ System Ready - Click Start to begin"))
            except Exception as e:
                self.root.after(0, lambda: self.model_label.configure(text=f"🤖 Model: Error"))
                self.root.after(0, lambda: messagebox.showerror("Error", f"Failed to load model: {e}"))
        
        threading.Thread(target=load, daemon=True).start()
        
    def _update_time(self):
        """Update the time display"""
        current_time = datetime.now().strftime("%H:%M:%S | %Y-%m-%d")
        self.time_label.configure(text=f"🕐 {current_time}")
        self.root.after(1000, self._update_time)
        
    def _update_confidence_label(self, value):
        """Update confidence label when slider changes"""
        self.confidence_label.configure(text=f"{float(value):.2f}")
        
    def toggle_monitoring(self):
        """Start or stop monitoring"""
        if not self.is_running:
            self.start_monitoring()
        else:
            self.stop_monitoring()
            
    def start_monitoring(self):
        """Start the monitoring system"""
        if self.model is None:
            messagebox.showwarning("Warning", "Model is still loading. Please wait.")
            return
            
        self.cap = cv2.VideoCapture(config.CAMERA_INDEX)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Could not open camera. Check if it's connected.")
            return
            
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.zone_points = self._convert_zone_coordinates()
        
        self.is_running = True
        self.start_btn.configure(text="⏹ Stop Monitoring", bg='#ff4757')
        self.status_label.configure(text="🔴 Monitoring Active")
        
        self._process_frame()
        
    def stop_monitoring(self):
        """Stop the monitoring system"""
        self.is_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
            
        self.start_btn.configure(text="▶ Start Monitoring", bg='#00d4ff')
        self.status_label.configure(text="⏸ Monitoring Stopped")
        
        # Clear canvas
        self.video_canvas.delete("all")
        self.video_canvas.create_text(320, 240, text="Click 'Start Monitoring' to begin",
                                      fill='#666666', font=('Segoe UI', 14))
        
    def toggle_zone(self):
        """Toggle zone visibility"""
        self.show_zone = not self.show_zone
        status = "ON" if self.show_zone else "OFF"
        self.zone_btn.configure(text=f"👁 Zone: {status}")
        
    def reset_alerts(self):
        """Reset alert state"""
        self.alert_active = False
        self.last_alert_time = 0
        self.total_detections = 0
        self.total_label.configure(text="0")
        self._update_alert_status(False)
        
    def take_screenshot(self):
        """Take a screenshot of current frame"""
        if hasattr(self, 'current_frame') and self.current_frame is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"screenshot_{timestamp}.jpg"
            cv2.imwrite(filename, self.current_frame)
            messagebox.showinfo("Screenshot", f"Saved: {filename}")
        else:
            messagebox.showwarning("Warning", "No frame available to capture.")
            
    def _convert_zone_coordinates(self):
        """Convert relative zone coordinates to pixel coordinates"""
        points = []
        for rel_x, rel_y in self.custom_zone_coords:
            pixel_x = int(rel_x * self.frame_width)
            pixel_y = int(rel_y * self.frame_height)
            points.append((pixel_x, pixel_y))
        return np.array(points, dtype=np.int32)
    
    def _is_point_in_zone(self, point):
        """Check if a point is inside the monitoring zone"""
        return cv2.pointPolygonTest(self.zone_points, point, False) >= 0
    
    def _is_person_in_zone(self, bbox):
        """Check if a person bounding box is inside the zone"""
        x1, y1, x2, y2 = bbox
        corners = [(x1, y1), (x2, y1), (x1, y2), (x2, y2),
                   ((x1 + x2) // 2, (y1 + y2) // 2)]
        return any(self._is_point_in_zone(c) for c in corners)

    def _draw_zone(self, frame):
        """Draw the monitoring zone on frame"""
        overlay = frame.copy()
        cv2.fillPoly(overlay, [self.zone_points], config.ZONE_COLOR)
        cv2.addWeighted(overlay, config.ZONE_ALPHA, frame, 1 - config.ZONE_ALPHA, 0, frame)
        
        # Animated border
        time_factor = time.time() * 3
        pulse_width = int(config.ZONE_THICKNESS + 2 * abs(np.sin(time_factor)))
        cv2.polylines(frame, [self.zone_points], True, config.ZONE_COLOR, pulse_width)
        
        # Corner markers
        for point in self.zone_points:
            cv2.circle(frame, tuple(point), 8, (0, 255, 255), -1)
            cv2.circle(frame, tuple(point), 8, (255, 255, 255), 2)
            
    def _draw_zone_edit_preview(self, frame):
        """Draw zone editing preview with clicked points"""
        h, w = frame.shape[:2]
        
        # Convert relative points to pixel coordinates
        pixel_points = []
        for rel_x, rel_y in self.zone_edit_points:
            px = int(rel_x * w)
            py = int(rel_y * h)
            pixel_points.append((px, py))
            
        # Draw clicked points
        for i, point in enumerate(pixel_points):
            # Draw point with number
            cv2.circle(frame, point, 12, (255, 165, 0), -1)  # Orange fill
            cv2.circle(frame, point, 12, (255, 255, 255), 2)  # White border
            cv2.putText(frame, str(i + 1), (point[0] - 5, point[1] + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
                       
        # Draw lines between points
        if len(pixel_points) > 1:
            for i in range(len(pixel_points) - 1):
                cv2.line(frame, pixel_points[i], pixel_points[i + 1], (255, 165, 0), 2)
                
        # Draw instruction text
        cv2.rectangle(frame, (0, 0), (w, 35), (0, 0, 0), -1)
        text = f"Click to place point {len(self.zone_edit_points) + 1}/4 (ESC to cancel)"
        cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
            
    def _play_alert_sound(self):
        """Play alert sound"""
        if self.alert_sound and self.sound_var.get():
            threading.Thread(target=lambda: self.alert_sound.play(), daemon=True).start()
            
    def _update_alert_status(self, is_alert):
        """Update alert status display"""
        if is_alert:
            self.alert_status_label.configure(text="🚨 ALERT!", fg='#ff4757')
            self.alert_frame.configure(bg='#3d1515')
        else:
            self.alert_status_label.configure(text="✅ No Alert", fg='#00ff88')
            self.alert_frame.configure(bg='#1a1a2e')
            
    def _calculate_fps(self):
        """Calculate current FPS"""
        self.fps_frame_count += 1
        current_time = time.time()
        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_frame_count / (current_time - self.fps_start_time)
            self.fps_frame_count = 0
            self.fps_start_time = current_time
        return self.current_fps
        
    def _process_frame(self):
        """Process a single frame"""
        if not self.is_running:
            return
            
        ret, frame = self.cap.read()
        if not ret:
            self.stop_monitoring()
            messagebox.showerror("Error", "Lost camera connection.")
            return
            
        self.current_frame = frame.copy()
        fps = self._calculate_fps()
        self.fps_label.configure(text=f"FPS: {fps:.1f}")
        
        # Run detection
        confidence = self.confidence_var.get()
        results = self.model(frame, conf=confidence, verbose=False)
        
        # Process detections
        person_count = 0
        current_time = time.time()
        
        # Reset alert if duration passed
        if self.alert_active and current_time - self.alert_start_time >= config.ALERT_DURATION:
            self.alert_active = False
            self._update_alert_status(False)
            
        # Draw zone
        if self.show_zone and not self.is_editing_zone:
            self._draw_zone(frame)
            
        # Draw zone editing preview
        if self.is_editing_zone and len(self.zone_edit_points) > 0:
            self._draw_zone_edit_preview(frame)
            
        # Process detections
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    if int(box.cls[0]) == 0:  # Person class
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        conf = float(box.conf[0])
                        
                        if self._is_person_in_zone((x1, y1, x2, y2)):
                            person_count += 1
                            
                            # Draw bounding box
                            cv2.rectangle(frame, (x1, y1), (x2, y2), 
                                        config.BOUNDING_BOX_COLOR, 
                                        config.BOUNDING_BOX_THICKNESS)
                            
                            # Draw label
                            label = f"Person {conf:.2f}"
                            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                            cv2.rectangle(frame, (x1, y1 - h - 10), (x1 + w + 10, y1), (0, 0, 0), -1)
                            cv2.putText(frame, label, (x1 + 5, y1 - 5),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                                       
        # Update detection count
        self.person_count = person_count
        self.detection_label.configure(text=str(person_count))
        
        # Handle alerts
        if person_count > 0:
            if not self.alert_active and current_time - self.last_alert_time >= config.ALERT_COOLDOWN:
                self.alert_active = True
                self.alert_start_time = current_time
                self.last_alert_time = current_time
                self.total_detections += 1
                self.total_label.configure(text=str(self.total_detections))
                self._play_alert_sound()
                self._update_alert_status(True)
                
            # Draw alert overlay
            if self.alert_active:
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 200), -1)
                cv2.putText(frame, f"ALERT: {person_count} Person(s) Detected!", 
                           (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                           
        # Convert frame for Tkinter
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        
        # Resize to fit canvas
        canvas_width = self.video_canvas.winfo_width()
        canvas_height = self.video_canvas.winfo_height()
        if canvas_width > 1 and canvas_height > 1:
            img = img.resize((canvas_width, canvas_height), Image.Resampling.LANCZOS)
            
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_canvas.delete("all")
        self.video_canvas.create_image(0, 0, anchor=tk.NW, image=imgtk)
        self.video_canvas.imgtk = imgtk  # Keep reference
        
        # Schedule next frame
        self.root.after(10, self._process_frame)
        
    def start_zone_edit(self):
        """Start zone editing mode"""
        if not self.is_running:
            messagebox.showinfo("Info", "Start monitoring first to edit the zone.")
            return
            
        self.is_editing_zone = True
        self.zone_edit_points = []
        self.edit_zone_btn.configure(text="✏️ Click 4 corners...", bg='#ff9f43')
        self.status_label.configure(text="🎯 Zone Edit: Click 4 corners on the video (ESC to cancel)")
        
        # Bind click event to canvas
        self.video_canvas.bind("<Button-1>", self._on_zone_click)
        # Bind ESC key to cancel
        self.root.bind("<Escape>", lambda e: self.cancel_zone_edit())
        
    def _on_zone_click(self, event):
        """Handle click during zone editing"""
        if not self.is_editing_zone:
            return
            
        # Get canvas dimensions
        canvas_width = self.video_canvas.winfo_width()
        canvas_height = self.video_canvas.winfo_height()
        
        # Convert click to relative coordinates (0.0 to 1.0)
        rel_x = event.x / canvas_width
        rel_y = event.y / canvas_height
        
        # Clamp values
        rel_x = max(0.0, min(1.0, rel_x))
        rel_y = max(0.0, min(1.0, rel_y))
        
        self.zone_edit_points.append((rel_x, rel_y))
        
        points_left = 4 - len(self.zone_edit_points)
        if points_left > 0:
            self.status_label.configure(text=f"🎯 Zone Edit: {points_left} more point(s) needed")
            self.edit_zone_btn.configure(text=f"✏️ {len(self.zone_edit_points)}/4 points")
        else:
            self._finish_zone_edit()
            
    def _finish_zone_edit(self):
        """Finish zone editing and apply new zone"""
        self.is_editing_zone = False
        self.video_canvas.unbind("<Button-1>")
        self.root.unbind("<Escape>")
        
        # Update zone coordinates
        self.custom_zone_coords = self.zone_edit_points.copy()
        
        # Recalculate pixel coordinates
        self.zone_points = self._convert_zone_coordinates()
        
        self.edit_zone_btn.configure(text="✏️ Edit Zone", bg='#4a4a6a')
        self.status_label.configure(text="✅ Zone updated successfully!")
        
        messagebox.showinfo("Zone Updated", "New monitoring zone has been set!")
        
    def cancel_zone_edit(self):
        """Cancel zone editing"""
        if not self.is_editing_zone:
            return
        self.is_editing_zone = False
        self.zone_edit_points = []
        self.video_canvas.unbind("<Button-1>")
        self.root.unbind("<Escape>")
        self.edit_zone_btn.configure(text="✏️ Edit Zone", bg='#4a4a6a')
        self.status_label.configure(text="🔴 Monitoring Active")
        
    def _convert_zone_coordinates_custom(self):
        """Convert custom zone coordinates to pixel coordinates"""
        points = []
        for rel_x, rel_y in self.custom_zone_coords:
            pixel_x = int(rel_x * self.frame_width)
            pixel_y = int(rel_y * self.frame_height)
            points.append((pixel_x, pixel_y))
        return np.array(points, dtype=np.int32)
        
    def run(self):
        """Start the application"""
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)
        self.root.mainloop()
        
    def _on_closing(self):
        """Handle window close"""
        self.stop_monitoring()
        self.root.destroy()


def main():
    """Main entry point"""
    try:
        app = AreaMonitorUI()
        app.run()
    except Exception as e:
        print(f"Error: {e}")
        messagebox.showerror("Error", f"Failed to start application: {e}")


if __name__ == "__main__":
    main()
