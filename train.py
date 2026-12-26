"""Train AlexNet on CIFAR-10, test it and save the result plots."""

import argparse
import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

from model import alexnet

# Mean and standard deviation of the CIFAR-10 training images, used for all three sets
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


def load_data(root, batch_size, workers, seed, download):
    """Return loaders for training (45,000), validation (5,000) and test (10,000)."""
    plain = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    augment = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    cifar = torchvision.datasets.CIFAR10
    train_images = cifar(root, train=True, download=download, transform=augment)
    # The same images without augmentation, for validation
    valid_images = cifar(root, train=True, download=download, transform=plain)
    test_images = cifar(root, train=False, download=download, transform=plain)

    order = np.random.default_rng(seed).permutation(len(train_images))
    options = dict(
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )
    return (
        DataLoader(Subset(train_images, order[5000:]), shuffle=True, **options),
        DataLoader(Subset(valid_images, order[:5000]), **options),
        DataLoader(test_images, **options),
    )


def forward(net, images):
    """AlexNet expects 227 x 227 images, so the 32 x 32 images are enlarged."""
    return net(F.interpolate(images, size=(227, 227), mode="bilinear"))


def train_epoch(net, loader, criterion, optimizer, device):
    net.train()
    loss_sum = correct = count = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = forward(net, images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(labels)
        correct += (outputs.argmax(1) == labels).sum().item()
        count += len(labels)
    return loss_sum / count, 100 * correct / count


@torch.no_grad()
def evaluate(net, loader, criterion, device):
    """Return the loss, the accuracy, the labels and the class probabilities."""
    net.eval()
    outputs, labels = [], []
    for images, targets in loader:
        outputs.append(forward(net, images.to(device)).cpu())
        labels.append(targets)
    outputs, labels = torch.cat(outputs), torch.cat(labels)
    accuracy = 100 * (outputs.argmax(1) == labels).float().mean().item()
    return criterion(outputs, labels).item(), accuracy, labels, outputs.softmax(1)


def plot_training(rows, out):
    epochs = [row["epoch"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, name, unit in ((axes[0], "loss", ""), (axes[1], "accuracy", " [%]")):
        for part in ("train", "valid"):
            label = "Training" if part == "train" else "Validation"
            axis.plot(epochs, [row[f"{part}_{name}"] for row in rows], label=label)
        axis.set(title=name.capitalize(), xlabel="Epoch", ylabel=name.capitalize() + unit)
        axis.grid(alpha=0.4)
        axis.legend()
    fig.tight_layout()
    fig.savefig(out / "training.png", dpi=150)


def plot_confusion(labels, predicted, classes, out):
    counts = np.zeros((len(classes), len(classes)))
    np.add.at(counts, (labels, predicted), 1)
    share = 100 * counts / counts.sum(axis=1, keepdims=True)
    fig, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(share, cmap="Blues", vmin=0, vmax=100)
    for i, j in np.ndindex(share.shape):
        color = "white" if share[i, j] > 50 else "black"
        axis.text(j, i, f"{share[i, j]:.0f}", ha="center", va="center", color=color)
    axis.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    axis.set_yticks(range(len(classes)), classes)
    axis.set(title="Test images per class [%]", xlabel="Predicted", ylabel="Actual")
    fig.colorbar(image, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)


def plot_predictions(dataset, probabilities, out, seed):
    """Show 18 random test images with the predicted class."""
    fig, axes = plt.subplots(3, 6, figsize=(12, 7.4))
    chosen = np.random.default_rng(seed).choice(len(dataset), axes.size, replace=False)
    for axis, i in zip(axes.flat, chosen):
        guess = int(probabilities[i].argmax())
        right = guess == dataset.targets[i]
        title = f"{dataset.classes[guess]} ({100 * probabilities[i, guess]:.0f}%)"
        if not right:
            title += f"\nactual: {dataset.classes[dataset.targets[i]]}"
        axis.imshow(dataset.data[i])
        axis.set_title(title, fontsize=10, color="black" if right else "tab:red")
        axis.axis("off")
    fig.tight_layout(h_pad=2.5)
    fig.savefig(out / "predictions.png", dpi=150)


def plot_filters(net, out):
    """Show the 96 filters of the first convolution."""
    filters = net.layer1[0].weight.detach().cpu().permute(0, 2, 3, 1).numpy()
    low = filters.min(axis=(1, 2, 3), keepdims=True)
    high = filters.max(axis=(1, 2, 3), keepdims=True)
    fig, axes = plt.subplots(6, 16, figsize=(12, 4.8))
    for axis, image in zip(axes.flat, (filters - low) / (high - low)):
        axis.imshow(image)
        axis.axis("off")
    fig.suptitle("First convolution: 96 filters of 11 x 11 pixels")
    fig.tight_layout()
    fig.savefig(out / "filters.png", dpi=150)


def main():
    base = pathlib.Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=pathlib.Path, default=base / "data")
    parser.add_argument("--output-dir", type=pathlib.Path, default=base / "results")
    parser.add_argument("--weights", type=pathlib.Path, default=base / "alexnet_cifar10.pth")
    parser.add_argument("--test-only", action="store_true", help="test saved weights")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.005)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    download = not (args.data / "cifar-10-batches-py").exists()
    train_loader, valid_loader, test_loader = load_data(
        args.data, args.batch_size, args.workers, args.seed, download
    )
    net = alexnet().to(device)
    criterion = nn.CrossEntropyLoss()

    if not args.test_only:
        optimizer = torch.optim.SGD(
            net.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        # The learning rate falls to zero along a cosine
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
        rows, best = [], 0.0
        for epoch in range(1, args.epochs + 1):
            loss, accuracy = train_epoch(net, train_loader, criterion, optimizer, device)
            valid_loss, valid_accuracy, _, _ = evaluate(net, valid_loader, criterion, device)
            scheduler.step()
            rows.append(
                dict(
                    epoch=epoch,
                    train_loss=round(loss, 4),
                    train_accuracy=round(accuracy, 2),
                    valid_loss=round(valid_loss, 4),
                    valid_accuracy=round(valid_accuracy, 2),
                )
            )
            print(", ".join(f"{key} {value}" for key, value in rows[-1].items()), flush=True)
            # Keep the weights of the best epoch, chosen on the validation images
            if valid_accuracy > best:
                best = valid_accuracy
                torch.save(net.state_dict(), args.weights)
        with open(args.output_dir / "training.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, rows[0])
            writer.writeheader()
            writer.writerows(rows)
        plot_training(rows, args.output_dir)

    net.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    loss, accuracy, labels, probabilities = evaluate(net, test_loader, criterion, device)
    print(f"Test loss {loss:.4f}, test accuracy {accuracy:.2f}%")
    test_images = test_loader.dataset
    classes = test_images.classes
    plot_confusion(labels.numpy(), probabilities.argmax(1).numpy(), classes, args.output_dir)
    plot_predictions(test_images, probabilities, args.output_dir, args.seed)
    plot_filters(net, args.output_dir)


if __name__ == "__main__":
    main()
