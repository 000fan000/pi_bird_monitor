import argparse
import os
import time

import cv2
import torch

CONFIDENCE_THRESHOLD = 0.35
NMS_IOU_THRESHOLD = 0.45

PREVIEW_WINDOW_NAME = "Boxed Video Output"


def draw_boxes(frame, detections_df, color=(0, 255, 0)):
    for _, row in detections_df.iterrows():
        x1, y1, x2, y2 = int(row["xmin"]), int(row["ymin"]), int(row["xmax"]), int(row["ymax"])
        conf = float(row["confidence"])
        label = f"{row['name']} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return frame


def run(video_path, output_video_path=None, snapshot_dir=None, snapshot_interval=1.0):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)
    model.to(device)
    model.conf = CONFIDENCE_THRESHOLD
    model.iou = NMS_IOU_THRESHOLD
    model.classes = None
    model.max_det = 300

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_video_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer: {output_video_path}")

    if snapshot_dir:
        os.makedirs(snapshot_dir, exist_ok=True)

    frame_count = 0
    next_snapshot_time = 0.0
    total_start = time.time()
    snapshot_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        infer_start = time.time()
        results = model(frame, size=640)
        infer_time = time.time() - infer_start

        df = results.pandas().xyxy[0]
        detections_df = df[df["confidence"] >= CONFIDENCE_THRESHOLD]
        boxed_frame = draw_boxes(frame.copy(), detections_df)

        if writer:
            writer.write(boxed_frame)

        time_sec = frame_count / fps
        if snapshot_dir and time_sec >= next_snapshot_time:
            snapshot_path = os.path.join(snapshot_dir, f"boxed_{int(time_sec):06d}.jpg")
            cv2.imwrite(snapshot_path, boxed_frame)
            snapshot_count += 1
            next_snapshot_time += snapshot_interval

        frame_count += 1

    cap.release()
    if writer:
        writer.release()

    total_time = time.time() - total_start
    print(f"Processed {frame_count} frames in {total_time:.2f} seconds")
    if frame_count:
        print(f"Average speed: {frame_count / total_time:.2f} frames/sec")
    if output_video_path:
        print(f"Saved boxed video to: {output_video_path}")
    if snapshot_dir:
        print(f"Saved {snapshot_count} snapshot(s) to: {snapshot_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="Output boxed object video and optional 1-second snapshots")
    parser.add_argument("--video", type=str, required=True, help="Input video file path")
    parser.add_argument("--output-video", type=str, default=None, help="Optional output video path (MP4)")
    parser.add_argument("--snapshot-dir", type=str, default=None, help="Optional directory to save snapshot JPEGs")
    parser.add_argument("--snapshot-interval", type=float, default=1.0, help="Snapshot interval in seconds")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.video, args.output_video, args.snapshot_dir, args.snapshot_interval)
