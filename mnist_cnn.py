"""用自定义 CNN 在 CPU 上训练并评估 MNIST 十分类模型。"""

import argparse
from pathlib import Path
import platform
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torchvision
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


SEED = 42
EPOCHS = 3
TRAIN_BATCH_SIZE = 64
TEST_BATCH_SIZE = 1000
LEARNING_RATE = 0.01
MOMENTUM = 0.9
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
PROJECT_DIR = Path(__file__).resolve().parent


class MnistCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, images):
        features = self.features(images)
        return self.classifier(features)


def save_training_samples(dataset, path):
    sample_generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(len(dataset), generator=sample_generator)[:9].tolist()
    fig, axes = plt.subplots(3, 3, figsize=(5.8, 5.8), layout="constrained")
    for ax, index in zip(axes.flat, indices):
        image, label = dataset[index]
        # 可视化时恢复到 [0, 1] 灰度范围，模型仍接收归一化后的张量。
        grayscale = image.squeeze(0) * MNIST_STD + MNIST_MEAN
        ax.imshow(grayscale, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"Label: {label}", fontsize=12)
        ax.set_axis_off()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def train_epoch(model, loader, criterion, optimizer):
    model.train()
    loss_sum = 0.0
    sample_count = 0
    for images, labels in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        loss_sum += loss.item() * batch_size
        sample_count += batch_size
    return loss_sum / sample_count


def save_loss_curve(epoch_losses, path):
    epochs = list(range(1, len(epoch_losses) + 1))
    fig, ax = plt.subplots(figsize=(7.2, 3.6), layout="constrained")
    ax.plot(epochs, epoch_losses, color="#14527A", marker="o", linewidth=2.4)
    for epoch, loss in zip(epochs, epoch_losses):
        ax.annotate(f"{loss:.4f}", (epoch, loss), xytext=(0, 10),
                    textcoords="offset points", ha="center", fontsize=10)
    ax.set(xlabel="Epoch", ylabel="Mean training loss", xticks=epochs)
    ax.set_xlim(0.75, len(epochs) + 0.25)
    ax.set_ylim(0, max(epoch_losses) * 1.22)
    ax.grid(axis="y", color="#D9E3EA")
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    return correct, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "data",
                        help="MNIST 数据目录，首次运行会自动下载")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "figures",
                        help="保存样本图和 Loss 曲线的目录")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | "
          f"torchvision {torchvision.__version__} | matplotlib {matplotlib.__version__}", flush=True)
    print(f"Device: CPU | Threads: {torch.get_num_threads()} | Seed: {SEED}", flush=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])
    train_dataset = datasets.MNIST(args.data_dir, train=True, download=True, transform=transform)
    train_loader = DataLoader(
        train_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    test_dataset = datasets.MNIST(args.data_dir, train=False, download=True, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=TEST_BATCH_SIZE, shuffle=False)
    print(f"MNIST: {len(train_dataset):,} training, {len(test_dataset):,} test samples", flush=True)
    save_training_samples(train_dataset, args.output_dir / "training_samples.png")

    model = MnistCNN()
    print(model, flush=True)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM)
    print(f"CrossEntropyLoss | SGD(lr={LEARNING_RATE}, momentum={MOMENTUM}) | "
          f"Batch sizes: {TRAIN_BATCH_SIZE}/{TEST_BATCH_SIZE}", flush=True)

    epoch_losses = []
    for epoch in range(1, EPOCHS + 1):
        started = perf_counter()
        mean_loss = train_epoch(model, train_loader, criterion, optimizer)
        epoch_losses.append(mean_loss)
        print(f"Epoch {epoch}/{EPOCHS} | Mean training loss: {mean_loss:.6f} | "
              f"{perf_counter() - started:.1f} s", flush=True)
    save_loss_curve(epoch_losses, args.output_dir / "training_loss.png")

    correct, total = evaluate(model, test_loader)
    print(f"Test accuracy: {correct / total:.2%} ({correct:,}/{total:,} correct)", flush=True)
    print("Saved figures: training_samples.png, training_loss.png", flush=True)


if __name__ == "__main__":
    main()
