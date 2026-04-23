import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def main():
    input_dir = Path("attack_outputs")
    output_dir = input_dir / "plots"
    ensure_dir(output_dir)

    csv_path = input_dir / "jsma_results.csv"
    json_path = input_dir / "summary.json"

    df = pd.read_csv(csv_path)

    with open(json_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    print("Summary:")
    print(json.dumps(summary, indent=2))

    # -----------------------------
    # 1. Success vs Failure bar chart
    # -----------------------------
    success_counts = df["success"].value_counts().sort_index()
    labels = ["Failure", "Success"]
    values = [success_counts.get(False, 0) + success_counts.get(0, 0),
              success_counts.get(True, 0) + success_counts.get(1, 0)]

    plt.figure(figsize=(6, 4))
    plt.bar(labels, values)
    plt.title("JSMA Targeted Attack Outcomes")
    plt.ylabel("Number of Samples")
    plt.tight_layout()
    plt.savefig(output_dir / "success_vs_failure.png", dpi=200)
    plt.close()

    # -----------------------------
    # 2. Histogram of pixels changed
    # -----------------------------
    plt.figure(figsize=(6, 4))
    plt.hist(df["pixels_changed"], bins=10)
    plt.title("Distribution of Pixels Changed")
    plt.xlabel("Pixels Changed")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_dir / "pixels_changed_hist.png", dpi=200)
    plt.close()

    # -----------------------------
    # 3. Histogram of L0 fraction
    # -----------------------------
    plt.figure(figsize=(6, 4))
    plt.hist(df["l0_fraction"], bins=10)
    plt.title("Distribution of L0 Fraction")
    plt.xlabel("L0 Fraction")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_dir / "l0_fraction_hist.png", dpi=200)
    plt.close()

    # -----------------------------
    # 4. Average pixels changed by target class
    # -----------------------------
    avg_pixels_by_target = df.groupby("target")["pixels_changed"].mean().sort_index()

    plt.figure(figsize=(7, 4))
    plt.bar(avg_pixels_by_target.index.astype(str), avg_pixels_by_target.values)
    plt.title("Average Pixels Changed by Target Class")
    plt.xlabel("Target Class")
    plt.ylabel("Average Pixels Changed")
    plt.tight_layout()
    plt.savefig(output_dir / "avg_pixels_by_target.png", dpi=200)
    plt.close()

    # -----------------------------
    # 5. Heatmap: source-target success rate
    # -----------------------------
    # success rate for each (true_label, target) pair
    pivot = df.pivot_table(
        index="true_label",
        columns="target",
        values="success",
        aggfunc="mean",
        fill_value=0.0
    )

    # Make sure all classes 0-9 appear
    pivot = pivot.reindex(index=range(10), columns=range(10), fill_value=0.0)

    plt.figure(figsize=(7, 6))
    plt.imshow(pivot.values, aspect="auto")
    plt.colorbar(label="Success Rate")
    plt.xticks(range(10), range(10))
    plt.yticks(range(10), range(10))
    plt.xlabel("Target Class")
    plt.ylabel("True Class")
    plt.title("Source-Target JSMA Success Rate")
    plt.tight_layout()
    plt.savefig(output_dir / "source_target_heatmap.png", dpi=200)
    plt.close()

    # -----------------------------
    # 6. Optional: steps histogram
    # -----------------------------
    plt.figure(figsize=(6, 4))
    plt.hist(df["steps"], bins=10)
    plt.title("Distribution of JSMA Steps")
    plt.xlabel("Steps")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_dir / "steps_hist.png", dpi=200)
    plt.close()

    # -----------------------------
    # 7. Optional: target confidence histogram
    # -----------------------------
    plt.figure(figsize=(6, 4))
    plt.hist(df["target_confidence"], bins=10)
    plt.title("Distribution of Final Target Confidence")
    plt.xlabel("Target Confidence")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_dir / "target_confidence_hist.png", dpi=200)
    plt.close()

    # -----------------------------
    # Save a simple summary text file too
    # -----------------------------
    with open(output_dir / "report_summary.txt", "w", encoding="utf-8") as f:
        f.write("JSMA Attack Summary\n")
        f.write("===================\n")
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

        f.write("\nExtra Statistics from CSV\n")
        f.write("-------------------------\n")
        f.write(f"Median pixels changed: {df['pixels_changed'].median()}\n")
        f.write(f"Median L0 fraction: {df['l0_fraction'].median()}\n")
        f.write(f"Median steps: {df['steps'].median()}\n")

    print(f"Saved plots to {output_dir}")


if __name__ == "__main__":
    main()
    