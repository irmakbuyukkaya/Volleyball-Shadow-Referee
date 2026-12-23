"""Evaluation script.

Runs decision.py on every test video in labels.csv, compares the decisions
with the correct labels and saves tables and plots to results/.
It also runs the lighting experiment: the same landing with a darker and
darker shadow.

Usage:
    python evaluate.py
"""

import csv
import os
import re
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = "results"
LOG_DIR = os.path.join(RESULTS_DIR, "logs")
CLASSES = ["IN", "OUT", "UNCERTAIN"]
SHADOW_THRESHOLD = 35.0
# decision.py prints a line like: Contact at frame 100: IN (shadow 0.0%)
PATTERN = re.compile(r"Contact at frame (\d+): (\w+) \(shadow ([\d.]+)%\)")


def run(video, log_path):
    """Run decision.py on one video without windows and read the line it prints.

    Returns (decision, contact_frame, shadow_percent). The decision is "NONE" if no
    floor contact was found.
    """
    out = subprocess.run(
        [sys.executable, "decision.py", video, "--headless", "--log", log_path],
        capture_output=True, text=True
    ).stdout
    m = PATTERN.search(out)
    if m is None:
        return "NONE", -1, 0.0
    return m.group(2), int(m.group(1)), float(m.group(3))


def read_log(path):
    """Read the per-frame csv written by decision.py --log."""
    with open(path) as f:
        return list(csv.DictReader(f))


def evaluate_dataset():
    """Evaluate every video in labels.csv.

    Prints a table, the accuracy and the confusion matrix, and saves
    results.csv, confusion_matrix.png and trajectories.png.
    """
    with open("labels.csv") as f:
        rows = list(csv.DictReader(f))

    results = []
    for row in rows:
        name = os.path.splitext(os.path.basename(row["video"]))[0]
        log_path = os.path.join(LOG_DIR, f"{name}.csv")
        predicted, frame, shadow = run(row["video"], log_path)
        results.append({
            "video": name,
            "description": row["description"],
            "label": row["label"],
            "predicted": predicted,
            "contact_frame": frame,
            "shadow": shadow,
            "correct": predicted == row["label"],
        })

    with open(os.path.join(RESULTS_DIR, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    print(f"{'video':<8} {'description':<28} {'label':<10} {'predicted':<10} {'frame':>5} {'shadow':>7}  ok")
    print("-" * 80)
    for r in results:
        print(f"{r['video']:<8} {r['description']:<28} {r['label']:<10} {r['predicted']:<10} "
              f"{r['contact_frame']:>5} {r['shadow']:>6.1f}%  {'✓' if r['correct'] else '✗'}")

    correct = sum(r["correct"] for r in results)
    print(f"\nAccuracy: {correct}/{len(results)} = {100 * correct / len(results):.1f}%\n")

    labels_pred = CLASSES + (["NONE"] if any(r["predicted"] == "NONE" for r in results) else [])
    matrix = {t: {p: 0 for p in labels_pred} for t in CLASSES}
    for r in results:
        matrix[r["label"]][r["predicted"]] += 1

    print("Confusion matrix (rows = true, columns = predicted)")
    print(" " * 11 + "".join(f"{p:>11}" for p in labels_pred))
    for t in CLASSES:
        print(f"{t:<11}" + "".join(f"{matrix[t][p]:>11}" for p in labels_pred))

    plot_confusion(matrix, labels_pred)
    plot_trajectories(results)
    return results


def evaluate_lighting():
    """Lighting experiment: shadow percentage and decision for each shadow darkness.

    Saves lighting_results.csv and lighting.png.
    """
    with open("lighting.csv") as f:
        rows = list(csv.DictReader(f))

    data = []
    for row in rows:
        name = os.path.splitext(os.path.basename(row["video"]))[0]
        predicted, frame, shadow = run(row["video"], os.path.join(LOG_DIR, f"light_{name}.csv"))
        data.append((float(row["shadow_factor"]), shadow, predicted))

    print("\nLighting experiment (same landing, ball clearly inside, shadow gets darker)")
    print(f"{'floor brightness in shadow':<28} {'shadow %':>9}  decision")
    for factor, shadow, predicted in data:
        print(f"{int(factor * 100):>25}%  {shadow:>8.1f}%  {predicted}")

    with open(os.path.join(RESULTS_DIR, "lighting_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["shadow_factor", "shadow_percent", "decision"])
        w.writerows(data)

    colors = {"IN": "#2a9d4b", "OUT": "#d1453b", "UNCERTAIN": "#e0a800", "NONE": "#888888"}
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = [100 * d[0] for d in data]
    ax.plot(xs, [d[1] for d in data], color="#555555", linewidth=1, zorder=1)
    for x, (_, s, p) in zip(xs, data):
        ax.scatter(x, s, color=colors[p], s=70, zorder=2)
    for p in colors:
        if any(d[2] == p for d in data):
            ax.scatter([], [], color=colors[p], label=p)
    ax.axhline(SHADOW_THRESHOLD, linestyle="--", color="#999999")
    ax.text(xs[-1], SHADOW_THRESHOLD - 5, "threshold 35%", ha="right", color="#666666", fontsize=9)
    ax.set_xlabel("Floor brightness inside the shadow (%)")
    ax.set_ylabel("Shadow pixels around the ball (%)")
    ax.set_title("Effect of shadow darkness on the decision")
    ax.invert_xaxis()
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "lighting.png"), dpi=150)
    plt.close(fig)


def plot_confusion(matrix, labels_pred):
    """Draw the confusion matrix (rows = true label, columns = prediction)."""
    fig, ax = plt.subplots(figsize=(4.8, 4))
    values = [[matrix[t][p] for p in labels_pred] for t in CLASSES]
    ax.imshow(values, cmap="Blues")
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            ax.text(j, i, v, ha="center", va="center",
                    color="white" if v > max(map(max, values)) / 2 else "black", fontsize=13)
    ax.set_xticks(range(len(labels_pred)), labels_pred)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True label")
    ax.set_title("Confusion matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close(fig)


def plot_trajectories(results):
    """Plot the ball's y position over time for one video of each class.

    The red dot is the floor-contact frame found by decision.py.
    """
    chosen = []
    for c in CLASSES:
        for r in results:
            if r["label"] == c:
                chosen.append(r)
                break

    fig, axes = plt.subplots(1, len(chosen), figsize=(12, 3.6), sharey=True)
    for ax, r in zip(axes, chosen):
        log = read_log(os.path.join(LOG_DIR, f"{r['video']}.csv"))
        frames = [int(h["frame"]) for h in log]
        ys = [int(h["y"]) for h in log]
        ax.plot(frames, ys, color="#3b6fb6", linewidth=1.5)
        for h in log:
            if h["contact"] == "1":
                ax.scatter(int(h["frame"]), int(h["y"]), color="#d1453b", s=60, zorder=3)
                ax.annotate(f"contact\nframe {h['frame']}", (int(h["frame"]), int(h["y"])),
                            textcoords="offset points", xytext=(10, 4), fontsize=9)
        ax.set_title(f"{r['video']}: {r['predicted']}")
        ax.set_xlabel("Frame")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Ball y position (pixels, down = larger)")
    axes[0].invert_yaxis()
    fig.suptitle("Ball height in the image over time: the lowest point is the floor contact")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "trajectories.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(LOG_DIR, exist_ok=True)
    evaluate_dataset()
    evaluate_lighting()
    print(f"\nSaved tables and plots to '{RESULTS_DIR}/'")
