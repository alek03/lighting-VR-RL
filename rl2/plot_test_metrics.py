"""Plot per-object global-best, average and best-seen test confidence."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = (
    ("global_best_confidence", "Global best", "#d0a13d"),
    ("avg_confidence", "Average final", "#3f80a5"),
    ("best_seen_final_confidence", "Best accurate final", "#3b986d"),
)


def plot_test_metrics(csv_path, output_path=None):
    csv_path = Path(csv_path)
    with csv_path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        required_fields = {"object_name", *(field for field, _, _ in METRICS)}
        missing_fields = required_fields - set(reader.fieldnames or ())
        if missing_fields:
            raise ValueError("test metrics CSV is missing columns: %s" %
                             ", ".join(sorted(missing_fields)))
        rows = list(reader)

    if not rows:
        raise ValueError("test metrics CSV has no result rows")
    rows.sort(key=lambda row: row["object_name"])
    names = [row["object_name"] for row in rows]
    if any(not name for name in names):
        raise ValueError("test metrics CSV contains an empty object_name")

    values = {}
    for field, label, _ in METRICS:
        try:
            metric_values = [float(row[field]) for row in rows]
        except ValueError as exc:
            raise ValueError("test metrics CSV contains an invalid %s value" % field) from exc
        if not all(math.isfinite(value) for value in metric_values):
            raise ValueError("test metrics CSV contains a non-finite %s value" % field)
        values[label] = metric_values

    indices = np.arange(len(rows))
    bar_height = 0.24
    fig, ax = plt.subplots(
        figsize=(12, max(5, len(rows) * 0.34)),
        facecolor="#f7f7f3",
    )
    ax.set_facecolor("#f7f7f3")
    for offset, (field, label, color) in enumerate(METRICS):
        ax.barh(
            indices + (offset - 1) * bar_height,
            values[label],
            height=bar_height,
            color=color,
            label=label,
        )

    ax.set_yticks(indices, names)
    ax.invert_yaxis()
    ax.set_xlim(left=0, right=max(1.0, max(max(series) for series in values.values()) * 1.08))
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Object")
    ax.set_title("Per-object test confidence", loc="left", weight="bold")
    ax.grid(axis="x", color="#c8ccca", alpha=0.55, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()

    output_path = Path(output_path) if output_path else csv_path.with_name("test_metrics.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="test_metrics.csv from train_light_search")
    parser.add_argument("--out", type=Path, help="output PNG (default: test_metrics.png beside CSV)")
    args = parser.parse_args()
    try:
        output = plot_test_metrics(args.csv, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(output)


if __name__ == "__main__":
    main()
