# Pi Bird Monitor

A simple Raspberry Pi bird monitoring project for recording, detecting, and alerting on bird activity.

## Project Overview

This repository contains three Python scripts:

- `video_lapse.py` - record camera video during a daily window or capture a timelapse with Picamera2.
- `video_parse.py` - analyze a saved video file, detect birds with YOLOv5, write bird counts to `bird_counts.csv`, and plot a bird count graph.
- `bird_send_email.py` - run bird detection on a video file, save snapshots, and email alerts when birds are detected.

## Requirements

- Python 3.9+ (recommend Python 3.11)
- `opencv-python`
- `torch`
- `pandas`
- `matplotlib`
- `numpy`
- `picamera2` (for `video_lapse.py` on Raspberry Pi)
- `ffmpeg` (for timelapse video creation in `video_lapse.py`)

## Install Dependencies

Install Python packages with pip:

```bash
python3 -m pip install opencv-python torch pandas matplotlib numpy
```

For Raspberry Pi camera recording, also install `picamera2` and ensure `ffmpeg` is available:

```bash
python3 -m pip install picamera2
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

## Configuration

Before using `bird_send_email.py`, update the email settings at the top of the file:

- `GMAIL_SENDER`
- `GMAIL_APP_PASSWORD`
- `GMAIL_RECIPIENT`

If you use Gmail, create an App Password and enter it into `GMAIL_APP_PASSWORD`.

## Notes

- `video_lapse.py` uses the Raspberry Pi camera and is intended for use on Raspberry Pi hardware.
- `video_parse.py` and `bird_send_email.py` use YOLOv5 via `torch.hub` and require network access the first time the model is downloaded.
- Press `q` while the preview window is active to stop video playback during analysis.

## Output Files

- `videos/` - default folder for recorded videos from `video_lapse.py`
- `snapshots/` - saved snapshots from `bird_send_email.py`
- `bird_counts.csv` - bird count time series from `video_parse.py`
- `bird_graph.png` - plotted bird counts from `video_parse.py`

## License

This project is provided as-is with no license.
