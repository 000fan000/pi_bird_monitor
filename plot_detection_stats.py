import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

DEFAULT_CSV_FILE = "all_detections.csv"
DEFAULT_TOP_COUNTS_IMAGE = "top_object_counts.jpg"
DEFAULT_TOP3_TIME_IMAGE = "top3_time_distribution.jpg"


def load_detection_data(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Detection CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    required_cols = {"time_seconds", "name"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")
    return df


def plot_top_object_counts(df, output_path, top_n=10):
    sns.set_theme(style="whitegrid")
    counts = df["name"].value_counts().head(top_n).reset_index()
    counts.columns = ["name", "count"]

    plt.figure(figsize=(10, 6))
    sns.barplot(data=counts, x="count", y="name", palette="viridis")
    plt.title("Top Detected Objects")
    plt.xlabel("Detection Count")
    plt.ylabel("Object Class")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved top object count chart to: {output_path}")


def plot_top3_time_distribution(df, output_path, time_bin=1.0, top_n=3):
    sns.set_theme(style="whitegrid")
    top_names = df["name"].value_counts().head(top_n).index.tolist()
    df_top = df[df["name"].isin(top_names)].copy()
    df_top["time_bin"] = (df_top["time_seconds"] // time_bin).astype(int) * time_bin

    plot_data = (
        df_top.groupby(["time_bin", "name"]).size().reset_index(name="count")
    )

    plt.figure(figsize=(12, 6))
    sns.lineplot(data=plot_data, x="time_bin", y="count", hue="name", marker="o", palette="tab10")
    plt.title(f"Time Distribution for Top {top_n} Detected Objects")
    plt.xlabel("Time (seconds)")
    plt.ylabel(f"Detections per {time_bin:.0f} second(s)")
    plt.legend(title="Object")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved top 3 object time distribution chart to: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Plot detection statistics from a YOLO detection CSV file")
    parser.add_argument("--csv", type=str, default=DEFAULT_CSV_FILE, help="Input detection CSV file")
    parser.add_argument("--top-counts-output", type=str, default=DEFAULT_TOP_COUNTS_IMAGE, help="Output JPG for top object counts")
    parser.add_argument("--time-distribution-output", type=str, default=DEFAULT_TOP3_TIME_IMAGE, help="Output JPG for top 3 object time distribution")
    parser.add_argument("--time-bin", "--snapshot-interval", dest="time_bin", type=float, default=1.0, help="Time bin size in seconds for time-series counts")
    parser.add_argument("--top-n", type=int, default=10, help="Number of top object classes to show in the first chart")
    return parser.parse_args()


def main():
    args = parse_args()
    df = load_detection_data(args.csv)

    plot_top_object_counts(df, args.top_counts_output, top_n=args.top_n)
    plot_top3_time_distribution(df, args.time_distribution_output, time_bin=args.time_bin, top_n=3)


if __name__ == "__main__":
    main()
