import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.small_cnn import SmallCNN


def set_seed(seed=42): #固定随机种子，可复现？
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_loaders(batch_size=64):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )

    train_set = datasets.MNIST(
        root="data",
        train=True,
        download=True,
        transform=transform,
    )
    test_set = datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
    )
    return train_set, test_set, train_loader, test_loader


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)

        if epoch == 1 and batch_idx == 0:
            print("train batch images:", images.shape)
            print("train batch labels:", labels.shape)

        logits = model(images)
        loss = criterion(logits, labels) #PyTorch的CrossEntropyLoss()默认返回的是当前 batch 的平均 loss，不是总 loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_count += labels.size(0)#就是这一批的数量
        total_loss += loss.item() * labels.size(0)

    avg_loss = total_loss / total_count
    accuracy = total_correct / total_count
    return avg_loss, accuracy


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(loader):
            images = images.to(device)
            labels = labels.to(device)

            if batch_idx == 0:
                print("eval batch images:", images.shape)#evaluate的缩写
                print("eval batch labels:", labels.shape)

            logits = model(images)
            loss = criterion(logits, labels)

            preds = logits.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_count += labels.size(0)
            total_loss += loss.item() * labels.size(0)

    avg_loss = total_loss / total_count
    accuracy = total_correct / total_count
    return avg_loss, accuracy


def main():
    seed = 42
    batch_size = 64
    epochs = 3
    lr = 1e-3

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    train_set, test_set, train_loader, test_loader = build_loaders(batch_size)
    print("train samples:", len(train_set))
    print("test samples:", len(test_set))

    model = SmallCNN().to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    images, labels = next(iter(train_loader))
    images = images.to(device)
    labels = labels.to(device)
    print("before training images:", images.shape)
    print("before training labels:", labels.shape)
    logits = model(images, debug=True)
    initial_loss = criterion(logits, labels)
    print("logits for loss:", logits.shape)
    print("labels for loss:", labels.shape)
    print("initial loss:", initial_loss.item()) #乱猜 0.1概率，接近-ln(1/10)

    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    best_acc = 0.0
    rows = []
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        print(
            f"epoch {epoch}: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
            f"test_loss={test_loss:.4f}, test_acc={test_acc:.4f}"
        )

        rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_loss": test_loss,
                "test_acc": test_acc,
            }
        )

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), output_dir / "best_model.pt")
            print("saved best model:", best_acc)

    with open(output_dir / "train_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_loss", "train_acc", "test_loss", "test_acc"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("best test accuracy:", best_acc)
    print("training log:", output_dir / "train_log.csv")
    print("best model:", output_dir / "best_model.pt")


if __name__ == "__main__":
    main()
