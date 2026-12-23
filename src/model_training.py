# Project: Melanoma Detective
# File: src/model_training.py
# Author: Bernadette Burks

import os
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from torch.optim import Adam
from safetensors.torch import save_file

try:
    from .data_preprocessing import preprocess_data
except ImportError:  # Allows running this file directly from the src folder.
    from data_preprocessing import preprocess_data


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
total_steps = 6


class SimpleCNN(nn.Module):
    """Small CNN architecture used by this project's current baseline model."""

    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(4096, 128)
        self.fc2 = nn.Linear(128, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        # Shape prints are retained as useful training-time diagnostics.
        print(x.shape)
        x = self.pool(self.relu(self.conv1(x)))
        print(x.shape)
        x = self.pool(self.relu(self.conv2(x)))
        print(x.shape)
        x = x.view(x.size(0), -1)
        print(x.shape)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


print(f"Step 1/{total_steps}: CNN model architecture successfully defined.")


def train_model(train_loader, test_loader, num_epochs=10):
    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.001)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Using device: {device}")

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        print(f"Step 3/{total_steps}: Starting epoch {epoch + 1}/{num_epochs}...")

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            print(f"Batch loss: {loss.item():.4f}", end="\r")

        average_loss = running_loss / max(len(train_loader), 1)
        print(
            f"Step 4/{total_steps}: Epoch [{epoch + 1}/{num_epochs}], "
            f"Loss: {average_loss:.4f}"
        )

    print(f"Step 5/{total_steps}: Finished Training")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    safetensors_path = MODEL_DIR / "melanoma_cnn_model.safetensors"
    legacy_path = MODEL_DIR / "melanoma_cnn_model.pth"

    # Safetensors is the primary inference artifact.
    state_dict = {
        key: tensor.detach().cpu().contiguous()
        for key, tensor in model.state_dict().items()
    }
    save_file(state_dict, str(safetensors_path))

    # Retain the .pth state dict as a backward-compatible backup for now.
    torch.save(model.state_dict(), legacy_path)

    print(f"Step 6/{total_steps}: Model saved as {safetensors_path}")
    print(f"Legacy backup retained as {legacy_path}")
    return model


if __name__ == "__main__":
    train_loader, test_loader, _, _ = preprocess_data()
    model = train_model(train_loader, test_loader)
