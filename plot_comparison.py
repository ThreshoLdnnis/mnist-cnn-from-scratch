"""Use the recorded experiment logs to reproduce the cross-dataset comparison chart."""

from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ASSETS = Path(__file__).resolve().parent / "assets"
EXPERIMENTS = (
    ("MNIST", ASSETS / "mnist_rerun.log", "#16567C"),
    ("Fashion-MNIST", ASSETS / "fashion-mnist" / "training.log", "#AF6C25"),
    ("CIFAR-10", ASSETS / "cifar10" / "training.log", "#34786C"),
)


def read_result(path):
    log = path.read_text(encoding="utf-8-sig")
    epochs = re.findall(r"^Epoch (\d+)/3 \| Mean training loss: ([\d.]+)", log, re.M)
    if [epoch for epoch, _ in epochs] != ["1", "2", "3"]:
        raise ValueError(f"Expected three training losses in {path}")
    accuracy_match = re.search(r"Test accuracy: ([\d.]+)% \(([\d,]+)/([\d,]+) correct\)", log)
    if accuracy_match is None:
        raise ValueError(f"Missing test accuracy in {path}")
    displayed, correct, total = accuracy_match.groups()
    accuracy = int(correct.replace(",", "")) / int(total.replace(",", "")) * 100
    if f"{accuracy:.2f}" != displayed:
        raise ValueError(f"Test count and accuracy disagree in {path}")
    return [float(loss) for _, loss in epochs], accuracy


def main():
    results = [(name, color, *read_result(path)) for name, path, color in EXPERIMENTS]
    fig, (loss_ax, accuracy_ax) = plt.subplots(1, 2, figsize=(11.2, 4.5), layout="constrained")
    fig.suptitle("CNN comparison | Three epochs on CPU", fontsize=17, fontweight="bold")

    for name, color, losses, _ in results:
        loss_ax.plot([1, 2, 3], losses, label=name, color=color, marker="o", linewidth=2.5)
    loss_ax.set(title="Mean training cross-entropy", xlabel="Epoch", ylabel="Mean training loss",
                xticks=[1, 2, 3], xlim=(0.9, 3.1),
                ylim=(0, max(result[2][0] for result in results) * 1.15))
    loss_ax.legend(frameon=False, loc="upper right")
    loss_ax.grid(axis="y", color="#DCE4EA")

    names, colors, _, accuracies = zip(*results)
    bars = accuracy_ax.barh(names, accuracies, color=colors, height=0.48, zorder=3)
    accuracy_ax.invert_yaxis()
    accuracy_ax.set(title="Final test accuracy", xlabel="Accuracy (%)", xlim=(0, 107),
                    xticks=[0, 20, 40, 60, 80, 100])
    accuracy_ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=11, fontweight="bold")
    accuracy_ax.grid(axis="x", color="#DCE4EA", zorder=0)

    for ax in (loss_ax, accuracy_ax):
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(ASSETS / "dataset_comparison.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
