import argparse
import os
import smtplib
import ssl
import time
from datetime import datetime
from email.message import EmailMessage
from email.utils import formatdate

import cv2
import numpy as np
import pandas as pd
import torch

SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
GMAIL_SENDER = "youremail@gmail.com"
GMAIL_APP_PASSWORD = "xxxx xxxx xxxx xxxx"
GMAIL_RECIPIENT = "recipient@example.com"

CONFIDENCE_THRESHOLD = 0.35
NMS_IOU_THRESHOLD = 0.45
SNAPSHOT_DIR = "snapshots"
PREVIEW_WINDOW_NAME = "Bird Watch"

def send_email_with_image(subject, body, image_path):
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = GMAIL_SENDER
    msg["To"] = GMAIL_RECIPIENT
    msg["Date"] = formatdate(localtime=True)
    msg.set_content(body)
    if image_path and os.path.exists(image_path):
        with open(image_path, "rb") as f:
            data = f.read()
        ext = os.path.splitext(image_path)[1].lower()
        maintype, subtype = ("image", "jpeg") if ext in [".jpg", ".jpeg"] else ("image", "png")
        msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=os.path.basename(image_path))
    context = ssl.create_default_context()
    with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
        server.ehlo()
        server.starttls(context=context)
        server.ehlo()
        server.login(GMAIL_SENDER, GMAIL_APP_PASSWORD.replace(" ", ""))
        server.send_message(msg)

def draw_boxes(frame, detections_df, color=(0, 255, 0)):
    for _, row in detections_df.iterrows():
        if row["name"] != "bird":
            continue
        x1, y1, x2, y2 = int(row["xmin"]), int(row["ymin"]), int(row["xmax"]), int(row["ymax"])
        conf = float(row["confidence"])
        label = f"bird {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return frame

def save_snapshot(frame, folder):
    os.makedirs(folder, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(folder, f"bird_{ts}.jpg")
    cv2.imwrite(path, frame)
    return path

def run(video_path, cooldown_s):
    model = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)
    model.conf = CONFIDENCE_THRESHOLD
    model.iou = NMS_IOU_THRESHOLD
    model.classes = None
    model.max_det = 300

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    last_email_time = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            results = model(frame, size=640)
            df = results.pandas().xyxy[0]
            bird_df = df[(df["name"] == "bird") & (df["confidence"] >= CONFIDENCE_THRESHOLD)]
            display_frame = frame.copy()
            if not bird_df.empty:
                display_frame = draw_boxes(display_frame, bird_df)
            cv2.imshow(PREVIEW_WINDOW_NAME, display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            now = time.time()
            if not bird_df.empty and (now - last_email_time >= cooldown_s):
                snapshot_path = save_snapshot(display_frame, SNAPSHOT_DIR)
                count = len(bird_df)
                top_conf = float(bird_df["confidence"].max())
                subject = f"[Bird Alert] {count} bird(s) detected - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                body = f"Detected {count} bird(s) with top confidence {top_conf:.2f}.\nSource: {video_path}\nSnapshot: {os.path.basename(snapshot_path)}\nCooldown: {cooldown_s} seconds\n"
                try:
                    send_email_with_image(subject, body, snapshot_path)
                    last_email_time = now
                except Exception as e:
                    print(f"Email send failed: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default="input.mp4")
    parser.add_argument("--cooldown", type=int, default=180)
    args = parser.parse_args()
    return args.video, args.cooldown

if __name__ == "__main__":
    vid, cd = parse_args()
    run(vid, cd)