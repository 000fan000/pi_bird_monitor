# Bird Monitor Video Recording Script
# Records video during specified time windows using Raspberry Pi Camera

from picamera2 import Picamera2
from picamera2.encoders import H264Encoder
from picamera2.outputs import FfmpegOutput
from datetime import datetime, timedelta, time as dtime
import os
import time
import sys
import argparse
import subprocess

def next_window(now):
  """Calculate the next recording window (12:20 - 14:00 each day).
  
  Args:
    now: Current datetime object
    
  Returns:
    tuple: (start_time, end_time) for the next recording window
  """
  today = now.date()
  # Define today's recording window: 12:20 AM to 2:00 PM
  start_today = datetime.combine(today, dtime(12, 20, 0))
  end_today = datetime.combine(today, dtime(14, 0, 0))

  # If current time is before today's window, use today's window
  if now < start_today:
    return start_today, end_today
  # If current time is within today's window, start now until end of window
  elif now < end_today:
    return now, end_today
  # If current time is after today's window, use tomorrow's window
  else:
    tomorrow = today + timedelta(days=1)
    start_tomorrow = datetime.combine(tomorrow, dtime(12, 20, 0))
    end_tomorrow = datetime.combine(tomorrow, dtime(14, 0, 0))
    return start_tomorrow, end_tomorrow

def record_timelapse(interval_seconds, total_duration, output_path):
  """Record timelapse by capturing frames at specified intervals.
  
  Args:
    interval_seconds: Seconds between each frame capture
    total_duration: Total recording duration in seconds
    output_path: Path to save the final MP4 file
  """
  # Create temporary directory for frames
  temp_dir = os.path.join(os.getcwd(), "temp_frames")
  os.makedirs(temp_dir, exist_ok=True)
  
  # Initialize camera for still capture
  picam2 = Picamera2()
  camera_config = picam2.create_still_configuration(main={"size": (1920, 1080)})
  picam2.configure(camera_config)
  picam2.start()
  
  try:
    frame_count = 0
    start_time = time.time()
    
    print(f"Starting timelapse: {total_duration}s total, {interval_seconds}s between frames")
    
    while time.time() - start_time < total_duration:
      try:
        # Capture frame
        frame_path = os.path.join(temp_dir, f"frame_{frame_count:06d}.jpg")
        
        picam2.capture_file(frame_path)
        print(f"Captured frame {frame_count + 1}")
        frame_count += 1
        
        # Wait for next frame (but allow early exit)
        time.sleep(min(interval_seconds, total_duration - (time.time() - start_time)))
        
      except KeyboardInterrupt:
        print("\nTimelapse interrupted by user.")
        break
    
    # Create video from frames using ffmpeg
    if frame_count > 0:
      print(f"Creating MP4 from {frame_count} frames...")
      create_video_from_frames(temp_dir, output_path, interval_seconds)
      print(f"Timelapse video saved: {output_path}")
    else:
      print("No frames captured.")
      
  finally:
    # Cleanup
    try:
      picam2.stop()
      picam2.close()
    except Exception:
      pass
    
    # Remove temporary frames
    try:
      import shutil
      shutil.rmtree(temp_dir)
    except Exception:
      pass

def create_video_from_frames(frame_dir, output_path, frame_interval):
  """Create MP4 video from captured frames using ffmpeg.
  
  Args:
    frame_dir: Directory containing frame images
    output_path: Output MP4 file path
    frame_interval: Seconds between frames (for video framerate)
  """
  # Calculate framerate (frames per second for video playback)
  framerate = 1.0 / frame_interval if frame_interval > 0 else 30
  
  # ffmpeg command to create video from images
  cmd = [
    'ffmpeg',
    '-framerate', str(framerate),
    '-i', os.path.join(frame_dir, 'frame_%06d.jpg'),
    '-c:v', 'libx264',
    '-pix_fmt', 'yuv420p',
    '-y',  # Overwrite output file
    output_path
  ]
  
  try:
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
      print(f"FFmpeg error: {result.stderr}")
    else:
      print("Video creation successful")
  except subprocess.TimeoutExpired:
    print("Video creation timed out")
  except FileNotFoundError:
    print("FFmpeg not found. Please install ffmpeg.")

def main():
  """Main function: schedule and perform video recording during specified window."""
  parser = argparse.ArgumentParser(description='Bird Monitor Video Recorder')
  parser.add_argument('--mode', choices=['continuous', 'timelapse'], default='continuous',
                     help='Recording mode: continuous video or timelapse')
  parser.add_argument('--interval', type=float, default=1.0,
                     help='Timelapse: seconds between frames (default: 1.0)')
  parser.add_argument('--duration', type=float, default=60.0,
                     help='Recording duration in seconds (default: 60.0)')
  parser.add_argument('--output', type=str,
                     help='Output file path (optional, auto-generated if not specified)')
  
  args = parser.parse_args()
  
  # Create output directory for video files
  out_dir = os.path.join(os.getcwd(), "videos")
  os.makedirs(out_dir, exist_ok=True)
  
  # Generate output filename if not specified
  if args.output:
    out_path = args.output
  else:
    now = datetime.now()
    if args.mode == 'timelapse':
      stamp = now.strftime("%d%m%Y_%H%M%S")
      filename = f"{stamp}_timelapse.mp4"
    else:
      stamp = now.strftime("%d%m%Y_%H%M%S")
      filename = f"{stamp}_video.mp4"
    out_path = os.path.join(out_dir, filename)
  
  if args.mode == 'timelapse':
    # Timelapse mode - capture frames at intervals
    print(f"Timelapse mode: {args.interval}s interval, {args.duration}s duration")
    record_timelapse(args.interval, args.duration, out_path)
  else:
    # Original continuous recording mode with scheduling
    print("Continuous recording mode with scheduled window")
    
    # Get current time and calculate next recording window
    now = datetime.now()
    start_dt, end_dt = next_window(now)

    # Create output filename based on date
    stamp = start_dt.strftime("%d%m%Y")
    filename = f"{stamp}_video.mp4"
    out_path = os.path.join(out_dir, filename)

    # Calculate wait time until recording window starts
    wait_seconds = (start_dt - datetime.now()).total_seconds()
    if wait_seconds > 0:
      print(f"waiting until {start_dt.strftime('%Y-%m-%d %H:%M:%S')}...")
    
    # Wait for recording window (allow user interrupt)
    try:
      time.sleep(wait_seconds)
    except KeyboardInterrupt:
      print("\nInterrupted while waiting. Exiting.")
      sys.exit(0)

    # Calculate recording duration (from now until end of window)
    duration = max(0, (end_dt - datetime.now()).total_seconds())
    if duration == 0:
      print("[Scheduler] No time left in the window. Exiting.")
      return

    # Log recording start information
    print(f"Starting capture at {datetime.now().strftime('%H:%M:%S')} "
      f"for {int(duration)} seconds (until {end_dt.strftime('%H:%M:%S')}).")
    print(f"[Recorder] Output: {out_path}")

    # Initialize camera and configure video settings
    picam2 = Picamera2()
    video_config = picam2.create_video_configuration(main={"size": (1920, 1080)})
    picam2.configure(video_config)

    # Setup H264 encoder and FFmpeg output
    encoder = H264Encoder(bitrate=10_000_000)
    output = FfmpegOutput(out_path)

    # Record video for the specified duration
    try:
      picam2.start_recording(encoder, output)
      time.sleep(duration)
    except KeyboardInterrupt:
      print("\n[Recorder] Interrupted. Stopping recording...")
    finally:
      # Ensure recording is stopped
      try:
        picam2.stop_recording()
      except Exception:
        pass
    
    # Close camera connection
    try:
      picam2.close()
    except Exception:
      pass

    # Log completion
    print(f"Finished at {datetime.now().strftime('%H:%M:%S')}. Saved: {out_path}")


if __name__ == "__main__":
  main()