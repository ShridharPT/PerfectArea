"""
Simple script to create an alert sound file for the Area Monitoring System
This creates a basic beep sound that can be used as an alert
"""

import numpy as np
import wave
import os

def create_alert_sound():
    """Create a simple alert sound file"""
    # Create a simple beep sound (440 Hz for 0.5 seconds)
    sample_rate = 22050
    duration = 0.5
    frequency = 440  # A4 note
    
    # Generate sine wave
    frames = int(duration * sample_rate)
    arr = np.zeros(frames, dtype=np.int16)
    
    for i in range(frames):
        # Create a beep with slight variation
        wave_sample = np.sin(2 * np.pi * frequency * i / sample_rate)
        # Add a second harmonic for a more pleasant sound
        wave_sample += 0.3 * np.sin(2 * np.pi * frequency * 2 * i / sample_rate)
        # Apply envelope to avoid clicking
        envelope = np.exp(-i / (sample_rate * 0.1))
        wave_sample *= envelope
        
        arr[i] = int(np.clip(wave_sample * 32767, -32768, 32767))
    
    # Save as WAV file
    with wave.open("alert.wav", "w") as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 2 bytes per sample
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(arr.tobytes())
    
    print("Alert sound file 'alert.wav' created successfully!")

if __name__ == "__main__":
    create_alert_sound()
