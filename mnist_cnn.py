"""在 CPU 上训练并评估 MNIST、Fashion-MNIST 或 CIFAR-10 十分类模型。"""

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
DATASETS = {
    "mnist": (datasets.MNIST, "MNIST", 28),
    "fashion-mnist": (datasets.FashionMNIST, "Fashion-MNIST", 28),
    "cifar10": (datasets.CIFAR10, "CIFAR-10", 32),
}
FASHION_MNIST_MIRROR = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"


class MnistCNN(nn.Module):
    def __init__(self, input_channels=1, image_size=28):
        super().__init__()
        pooled_size = image_size // 4
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * pooled_size * pooled_size, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, images):
        features = self.features(images)
        return self.classifier(features)


def training_channel_stats(data):
    """从 torchvision 训练集的原始像素计算各通道的均值和总体标准差。"""
    pixels = torch.as_tensor(data)
    if pixels.ndim == 3:
        pixels = pixels.unsqueeze(-1)
    means, stds = [], []
    for channel in range(pixels.shape[-1]):
        values = pixels[..., channel].float().div_(255)
        means.append(values.mean().item())
        stds.append(values.std(correction=0).item())
    return tuple(means), tuple(stds)


def save_training_samples(dataset, path, mean=(MNIST_MEAN,), std=(MNIST_STD,), class_names=None):
    sample_generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(len(dataset), generator=sample_generator)[:9].tolist()
    fig, axes = plt.subplots(3, 3, figsize=(5.8, 5.8), layout="constrained")
    for ax, index in zip(axes.flat, indices):
        image, label = dataset[index]
        # 可视化时恢复到 [0, 1] 像素范围，模型仍接收标准化后的张量。
        if image.shape[0] == 1:
            grayscale = image.squeeze(0) * std[0] + mean[0]
            ax.imshow(grayscale, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        else:
            rgb = image.permute(1, 2, 0) * torch.tensor(std) + torch.tensor(mean)
            ax.imshow(rgb.clamp(0, 1), interpolation="nearest")
        if class_names is None:
            ax.set_title(f"Label: {label}", fontsize=12)
        else:
            ax.set_title(f"{label}: {class_names[label]}", fontsize=10)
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


def evaluate(model, loader, confusion_matrix=None):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            if confusion_matrix is not None:
                class_count = confusion_matrix.shape[0]
                indices = labels * class_count + predictions
                confusion_matrix += torch.bincount(
                    indices, minlength=class_count * class_count
                ).reshape_as(confusion_matrix)
    return correct, total


def save_confusion_matrix(matrix, class_names, path):
    """混淆矩阵的行是真实类别，列是预测类别。"""
    fig, ax = plt.subplots(figsize=(8.3, 6.5), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Number of test samples", shrink=0.8)
    ticks = range(len(class_names))
    ax.set(xticks=ticks, xticklabels=class_names, yticks=ticks, yticklabels=class_names,
           xlabel="Predicted class", ylabel="True class")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = matrix.max().item() / 2
    for row in ticks:
        for column in ticks:
            count = matrix[row, column].item()
            ax.text(column, row, str(count), ha="center", va="center", fontsize=8,
                    color="white" if count > threshold else "#172737")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="mnist",
                        help="选择分类数据集，默认 MNIST")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR / "data",
                        help="数据目录，首次运行会自动下载")
    parser.add_argument("--output-dir", type=Path,
                        help="保存图表的目录，默认 figures/ 或 figures/<dataset>/")
    args = parser.parse_args()
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = PROJECT_DIR / "figures"
        if args.dataset != "mnist":
            output_dir /= args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | "
          f"torchvision {torchvision.__version__} | matplotlib {matplotlib.__version__}", flush=True)
    print(f"Device: CPU | Threads: {torch.get_num_threads()} | Seed: {SEED}", flush=True)

    dataset_class, dataset_name, image_size = DATASETS[args.dataset]
    if dataset_class is datasets.FashionMNIST and FASHION_MNIST_MIRROR not in dataset_class.mirrors:
        # 优先从数据集发布者的 HTTPS 仓库下载，并由 torchvision 校验文件。
        dataset_class.mirrors = [FASHION_MNIST_MIRROR, *dataset_class.mirrors]
    train_dataset = dataset_class(args.data_dir, train=True, download=True)
    if args.dataset == "mnist":
        mean, std = (MNIST_MEAN,), (MNIST_STD,)
        class_names = None
    else:
        mean, std = training_channel_stats(train_dataset.data)
        class_names = train_dataset.classes
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_dataset.transform = transform
    train_loader = DataLoader(
        train_dataset, batch_size=TRAIN_BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    test_dataset = dataset_class(args.data_dir, train=False, download=True, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=TEST_BATCH_SIZE, shuffle=False)
    print(f"{dataset_name}: {len(train_dataset):,} training, {len(test_dataset):,} test samples", flush=True)
    if class_names is not None:
        print(f"Input: {len(mean)} x {image_size} x {image_size} | Classes: {len(class_names)}", flush=True)
        print(f"Training channel mean: {mean} | std: {std}", flush=True)
    save_training_samples(train_dataset, output_dir / "training_samples.png", mean, std, class_names)

    model = MnistCNN(input_channels=len(mean), image_size=image_size)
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
    save_loss_curve(epoch_losses, output_dir / "training_loss.png")

    confusion = None
    if class_names is not None:
        confusion = torch.zeros((len(class_names), len(class_names)), dtype=torch.int64)
    correct, total = evaluate(model, test_loader, confusion)
    print(f"Test accuracy: {correct / total:.2%} ({correct:,}/{total:,} correct)", flush=True)
    if confusion is not None:
        save_confusion_matrix(confusion, class_names, output_dir / "confusion_matrix.png")
        print("Per-class test recall (correct / true class count):", flush=True)
        for label, name in enumerate(class_names):
            class_correct = confusion[label, label].item()
            class_total = confusion[label].sum().item()
            print(f"  {label} {name}: {class_correct}/{class_total} ({class_correct / class_total:.2%})", flush=True)
        print("Confusion matrix (rows=true, columns=predicted):", flush=True)
        for row in confusion.tolist():
            print(" ".join(str(count) for count in row), flush=True)
        print("Saved figures: training_samples.png, training_loss.png, confusion_matrix.png", flush=True)
    else:
        print("Saved figures: training_samples.png, training_loss.png", flush=True)


if __name__ == "__main__":
    main()
