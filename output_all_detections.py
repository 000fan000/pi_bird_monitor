import argparse
import os
import csv
import json
from datetime import datetime

import cv2
import pandas as pd
import torch

CONFIDENCE_THRESHOLD = 0.35
NMS_IOU_THRESHOLD = 0.45
OUTPUT_CSV_FILE = "all_detections.csv"
OUTPUT_JSON_FILE = "all_detections.json"

def run(video_path):
    model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)
    model.conf = CONFIDENCE_THRESHOLD
    model.iou = NMS_IOU_THRESHOLD

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = 0

    all_detections = []

    with open(OUTPUT_CSV_FILE, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "time_seconds", "name", "confidence", "xmin", "ymin", "xmax", "ymax"])

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model(frame, size=640)
            df = results.pandas().xyxy[0]
            bird_df = df[(df["name"] == "bird") & (df["confidence"] >= CONFIDENCE_THRESHOLD)]

            time_sec = frame_count / fps

            for _, row in bird_df.iterrows():
                detection = {
                    "frame": frame_count,
                    "time_seconds": round(time_sec, 2),
                    "name": row["name"],
                    "confidence": float(row["confidence"]),
                    "xmin": int(row["xmin"]),
                    "ymin": int(row["ymin"]),
                    "xmax": int(row["xmax"]),
                    "ymax": int(row["ymax"])
                }
                all_detections.append(detection)
                writer.writerow([
                    detection["frame"],
                    detection["time_seconds"],
                    detection["name"],
                    detection["confidence"],
                    detection["xmin"],
                    detection["ymin"],
                    detection["xmax"],
                    detection["ymax"]
                ])

            frame_count += 1

    cap.release()

    # Save to JSON
    with open(OUTPUT_JSON_FILE, "w") as f:
        json.dump(all_detections, f, indent=4)

    print(f"All detections saved to {OUTPUT_CSV_FILE} and {OUTPUT_JSON_FILE}")
    print(f"Total detections: {len(all_detections)}")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default="input.mp4")
    return parser.parse_args().video

if __name__ == "__main__":
    video_file = parse_args()
    run(video_file)