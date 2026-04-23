import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm

from data_utils import get_mnist_loaders
from model import SimpleCNN


def evaluate(model: nn.Module, data_loader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            preds = logits.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total


def save_training_plots(train_losses, test_accuracies, output_dir: Path) -> None:
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(train_losses) + 1), train_losses, marker="o")
    plt.title("Training Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.savefig(output_dir / "training_loss.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(test_accuracies) + 1), test_accuracies, marker="o")
    plt.title("Test Accuracy vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig(output_dir / "test_accuracy.png", dpi=200)
    plt.close()


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_loader, test_loader = get_mnist_loaders(batch_size=args.batch_size)

    model = SimpleCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    save_dir = Path(args.output_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    train_losses = []
    test_accuracies = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / len(train_loader.dataset)
        test_acc = evaluate(model, test_loader, device)

        train_losses.append(train_loss)
        test_accuracies.append(test_acc)

        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, test_acc={test_acc:.4%}")

        if test_acc > best_acc:
            best_acc = test_acc
            ckpt_path = save_dir / "mnist_cnn.pt"
            torch.save(model.state_dict(), ckpt_path)
            print(f"Saved best model to {ckpt_path}")

    save_training_plots(train_losses, test_accuracies, save_dir)

    history = {
        "train_losses": train_losses,
        "test_accuracies": test_accuracies,
        "best_test_accuracy": best_acc,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
    }

    with open(save_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Best test accuracy: {best_acc:.4%}")
    print(f"Saved plots to {save_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a simple CNN on MNIST.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output-dir", type=str, default="artifacts")
    parser.add_argument("--cpu", action="store_true")
    train(parser.parse_args())