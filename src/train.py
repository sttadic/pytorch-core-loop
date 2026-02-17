# src/train.py

import torch
import torch.nn as nn
import torch.optim as optim

from utils import get_device
from data import get_cifar10_dataloaders
from model import SimpleCNN


def train_one_epoch(model, dataloader, loss_fn, optimizer, device):
    """
    Runs one full pass over the training dataset.
    """

    model.train()  # sets model to training mode (important for layers like dropout/batchnorm)

    running_loss = 0.0

    for batch_idx, (images, labels) in enumerate(dataloader):

        # 1. Move data to device
        images = images.to(device)
        labels = labels.to(device)

        # 2. Forward pass
        outputs = model(images)          # shape: [batch, 10]
        loss = loss_fn(outputs, labels)  # scalar tensor

        # 3. Backward pass
        optimizer.zero_grad()            # clear old gradients
        loss.backward()                  # compute new gradients

        # 4. Update weights
        optimizer.step()

        running_loss += loss.item()

        if (batch_idx + 1) % 100 == 0:
            print(f"  Batch {batch_idx+1}/{len(dataloader)} - Loss: {loss.item():.4f}")

    avg_loss = running_loss / len(dataloader)
    return avg_loss


def evaluate(model, dataloader, loss_fn, device):
    """
    Evaluates the model on the test set.
    """

    model.eval()  # evaluation mode
    total = 0
    correct = 0
    running_loss = 0.0

    # no gradient tracking during evaluation
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = loss_fn(outputs, labels)
            running_loss += loss.item()

            # predictions = index of max logit
            _, predicted = torch.max(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = running_loss / len(dataloader)
    accuracy = correct / total

    return avg_loss, accuracy


def main():
    device = get_device()
    print("Using device:", device)

    # 1. Load data
    train_loader, test_loader = get_cifar10_dataloaders(batch_size=64)

    # 2. Build model
    model = SimpleCNN().to(device)

    # 3. Loss function + optimizer
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 4. Training loop
    epochs = 2
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")

        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, loss_fn, device)

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Test Loss:  {test_loss:.4f}")
        print(f"Test Acc:   {test_acc*100:.2f}%")

    # 5. Save model
    torch.save(model.state_dict(), "simple_cnn.pth")
    print("\nModel saved to simple_cnn.pth")


if __name__ == "__main__":
    main()
