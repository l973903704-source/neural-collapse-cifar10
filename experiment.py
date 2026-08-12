from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class ResidualBlock(nn.Module):
    """Pre-LN residual MLP block: x + ReLU(W LayerNorm(x))."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.linear = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + torch.relu(self.linear(self.norm(x)))


class LRN1(nn.Module):
    def __init__(self, depth: int, width: int = 64, classes: int = 10) -> None:
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Flatten(), nn.Linear(3 * 32 * 32, width), nn.LayerNorm(width)
        )
        self.blocks = nn.Sequential(*[ResidualBlock(width) for _ in range(depth)])
        self.classifier = nn.Linear(width, classes, bias=False)

    def forward(self, x: torch.Tensor, return_features: bool = False) -> torch.Tensor:
        features = self.blocks(self.input_layer(x))
        return features if return_features else self.classifier(features)


def cifar10_loader(data_dir: Path, batch_size: int, workers: int) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )
    dataset = datasets.CIFAR10(data_dir, train=True, download=True, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def neural_collapse_metrics(
    model: LRN1, loader: DataLoader, device: torch.device, classes: int = 10
) -> tuple[float, float, float]:
    model.eval()
    feature_batches, label_batches = [], []
    for inputs, labels in loader:
        feature_batches.append(model(inputs.to(device), return_features=True).cpu())
        label_batches.append(labels)
    features = torch.cat(feature_batches)
    labels = torch.cat(label_batches)
    weights = model.classifier.weight.detach().cpu()

    means = torch.stack([features[labels == k].mean(0) for k in range(classes)])
    global_mean = means.mean(0)
    within = torch.zeros(features.shape[1], features.shape[1])
    for k in range(classes):
        centered = features[labels == k] - means[k]
        within += centered.T @ centered / len(features)
    centered_means = means - global_mean
    between = centered_means.T @ centered_means / classes
    nc1 = torch.trace(within) / (torch.trace(between) + 1e-8)

    centering = torch.eye(classes) - torch.ones(classes, classes) / classes
    gram = weights @ weights.T
    scale = torch.sum(gram * centering) / torch.sum(centering * centering)
    nc2 = torch.linalg.matrix_norm(gram - scale * centering) / (
        torch.linalg.matrix_norm(gram) + 1e-8
    )

    similarities = []
    for k in range(classes):
        class_features = features[labels == k]
        similarities.append(
            torch.nn.functional.cosine_similarity(
                class_features, weights[k].expand_as(class_features), dim=1
            )
        )
    nc3 = 1.0 - torch.cat(similarities).mean()
    return float(nc1), float(nc2), float(nc3)


def train(
    model: LRN1,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
) -> None:
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        target = no_decay if "bias" in name or "norm" in name or "input_layer" in name else decay
        target.append(parameter)
    optimizer = torch.optim.SGD(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        momentum=0.9,
    )
    criterion = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(epochs):
        for inputs, labels in loader:
            loss = criterion(model(inputs.to(device)), labels.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        if epoch == 0 or (epoch + 1) % 100 == 0:
            print(f"epoch={epoch + 1}/{epochs} loss={float(loss):.4f}")


def plot(rows: list[tuple[int, float, float, float]], output: Path) -> None:
    depth, nc1, nc2, nc3 = map(np.asarray, zip(*rows))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for axis, metric, title in zip(
        axes,
        (nc1, nc2, nc3),
        ("NC1: within/between variability", "NC2: distance to ETF", "NC3: feature-weight alignment"),
    ):
        axis.plot(depth, np.log10(metric + 1e-10), "o-")
        axis.set_xlabel("residual blocks")
        axis.set_ylabel("log10 metric")
        axis.set_title(title)
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=180)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depths", type=int, nargs="+", default=[3, 5, 8, 13, 21, 34])
    parser.add_argument("--epochs", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    loader = cifar10_loader(args.data_dir, args.batch_size, args.workers)

    rows = []
    for depth in args.depths:
        model = LRN1(depth).to(device)
        train(model, loader, device, args.epochs, args.learning_rate, args.weight_decay)
        row = (depth, *neural_collapse_metrics(model, loader, device))
        rows.append(row)
        print(f"depth={depth} NC1={row[1]:.6f} NC2={row[2]:.6f} NC3={row[3]:.6f}")

    with (args.output_dir / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("Depth", "NC1", "NC2A", "NC3"))
        writer.writerows(rows)
    plot(rows, args.output_dir / "neural_collapse_metrics.png")


if __name__ == "__main__":
    main()
