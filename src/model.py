# src/model.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    """
    A small convolutional neural network for CIFAR-10.
    Input: 3 x 32 x 32
    Output: 10 class logits
    """

    def __init__(self):
        super().__init__()

        # ---- Feature extractor ----
        self.conv1 = nn.Conv2d(
            in_channels=3,      # CIFAR-10 has 3 color channels
            out_channels=16,    # number of filters
            kernel_size=3,      # 3x3 convolution
            padding=1           # keep spatial size (32x32)
        )

        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        # ---- Classifier ----
        # After two conv layers + pooling, spatial dims become 8x8
        # 32 channels * 8 * 8 = 2048 features
        self.fc1 = nn.Linear(32 * 8 * 8, 64)
        self.fc2 = nn.Linear(64, 10)  # 10 classes

    def forward(self, x):
        # Conv block 1
        x = self.conv1(x)
        x = F.relu(x)
        x = F.max_pool2d(x, kernel_size=2)  # 32x32 -> 16x16

        # Conv block 2
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, kernel_size=2)  # 16x16 -> 8x8

        # Flatten for linear layers
        x = torch.flatten(x, start_dim=1)   # keep batch dim

        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.fc2(x)  # raw logits

        return x


def model_sanity_check(device):
    """
    Creates the model, moves it to device, and runs a fake batch through it.
    """
    model = SimpleCNN().to(device)

    # Fake batch: 8 images, 3 channels, 32x32
    dummy_input = torch.randn(8, 3, 32, 32).to(device)

    output = model(dummy_input)

    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)  # should be [8, 10]
    print("Model is on device:", next(model.parameters()).device)
