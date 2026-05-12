# Pi Bird Monitor

A simple Raspberry Pi bird monitoring project for recording, detecting, and alerting on bird activity.

## Project Overview

This repository contains Python scripts for bird detection and video processing:

- `video_lapse.py` - Record camera video during a daily window or capture a timelapse with Picamera2.
- `video_parse.py` - Analyze a saved video file, detect birds with YOLOv5, write bird counts to `bird_counts.csv`, and plot a bird count graph.
- `bird_send_email.py` - Run bird detection on a video file, save snapshots, and email alerts when birds are detected.
- `output_all_detections.py` - Process a video to detect all objects (not just birds), save detections to CSV and JSON, with timing metrics.
- `output_boxed_video.py` - Process a video to draw bounding boxes on detected objects, optionally output a boxed video and periodic JPEG snapshots.

## Requirements

- Python 3.9+ (recommend Python 3.11)
- Dependencies listed in `requirements.txt`

## Install Dependencies

Install Python packages with pip:

```bash
pip install -r requirements.txt
```

For Raspberry Pi camera recording, also install `picamera2` and ensure `ffmpeg` is available:

```bash
pip install picamera2
brew install ffmpeg  # macOS
sudo apt install ffmpeg  # Raspberry Pi / Debian
```

## Usage

### 1. Record video or timelapse

`video_lapse.py` supports continuous scheduled recording and timelapse mode.

- Continuous scheduled recording (default): records between 12:20 and 14:00 each day.

```bash
python3 video_lapse.py --mode continuous
```

- Timelapse recording:

```bash
python3 video_lapse.py --mode timelapse --interval 1 --duration 30 --output videos/test_timelapse.mp4
python3 video_lapse.py --mode timelapse --interval 2 --duration 120 --output videos/test_timelapse.mp4
```

Options:

- `--mode`: `continuous` or `timelapse`
- `--interval`: seconds between frames for timelapse
- `--duration`: total seconds to capture timelapse
- `--output`: output MP4 file path

### 2. Parse a video and generate bird count data

`video_parse.py` analyzes a saved video, detects birds, stores counts in `bird_counts.csv`, and saves a graph as `bird_graph.png`.

```bash
python3 video_parse.py --video input.mp4
```

`video_parse.py` does not support `--mode`, `--interval`, or `--duration`; those flags are for `video_lapse.py` only.

### 3. Send email alerts when birds are detected

`bird_send_email.py` runs bird detection on a video and sends an email when any birds are detected.

```bash
python3 bird_send_email.py --video input.mp4 --cooldown 180
```

Options:

- `--video`: input video file path (default: `input.mp4`)
- `--cooldown`: minimum seconds between alert emails (default: `180`)

### 4. Output all detections from a video

`output_all_detections.py` processes a video to detect all objects, saves detections to `all_detections.csv` and `all_detections.json`, and prints timing metrics.

```bash
python3 output_all_detections.py --video input.mp4
```

Options:

- `--video`: input video file path (default: `input.mp4`)

### 5. Output boxed video and snapshots

`output_boxed_video.py` processes a video to draw bounding boxes on detected objects, optionally outputs a boxed video and periodic JPEG snapshots.

```bash
python3 output_boxed_video.py --video input.mp4 --output-video boxed.mp4 --snapshot-dir snapshots
```

Options:

- `--video`: input video file path (required)
- `--output-video`: optional output video path (MP4)
- `--snapshot-dir`: optional directory to save JPEG snapshots
- `--snapshot-interval`: snapshot interval in seconds (default: 1.0)

### 6. Plot detection statistics

`plot_detection_stats.py` reads `all_detections.csv` and generates two JPEG charts:

- `top_object_counts.jpg` — counts of the most detected object classes
- `top3_time_distribution.jpg` — time distribution of the top 3 detected object classes

```bash
python3 plot_detection_stats.py --csv all_detections.csv
```

Options:

- `--csv`: input CSV file (default: `all_detections.csv`)
- `--top-counts-output`: output JPG path for top object counts
- `--time-distribution-output`: output JPG path for top 3 object time distribution
- `--time-bin`: time bin size in seconds for aggregating detections in the time distribution chart (default: 1.0)
- `--top-n`: number of top object classes to show in the first chart (default: 10)

## Configuration

Before using `bird_send_email.py`, update the email settings at the top of the file:

- `GMAIL_SENDER`
- `GMAIL_APP_PASSWORD`
- `GMAIL_RECIPIENT`

If you use Gmail, create an App Password and enter it into `GMAIL_APP_PASSWORD`.

## Notes

- `video_lapse.py` uses the Raspberry Pi camera and is intended for use on Raspberry Pi hardware.
- Detection scripts (`video_parse.py`, `bird_send_email.py`, `output_all_detections.py`, `output_boxed_video.py`) use YOLOv5 via `torch.hub` and require network access the first time the model is downloaded.
- Press `q` while the preview window is active to stop video playback during analysis.
- Scripts support GPU acceleration on compatible hardware (e.g., Apple Silicon Macs via MPS).

## Output Files

- `videos/` - default folder for recorded videos from `video_lapse.py`
- `snapshots/` - saved snapshots from `bird_send_email.py`
- `bird_counts.csv` - bird count time series from `video_parse.py`
- `bird_graph.png` - plotted bird counts from `video_parse.py`

## License

This project is provided as-is with no license.
