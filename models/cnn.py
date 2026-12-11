import torch
import torch.nn as nn


def _make_norm(norm_type: str, num_channels: int) -> nn.Module:
    norm_type = norm_type.lower()
    if norm_type == "none":
        return nn.Identity()
    if norm_type == "batchnorm":
        return nn.BatchNorm2d(num_channels)
    if norm_type == "groupnorm":
        return nn.GroupNorm(num_groups=8, num_channels=num_channels)
    raise ValueError(f"Unsupported norm_type: {norm_type}")


class SmallCNN(nn.Module):
    """Compact CNN for 28x28 MNIST with configurable normalization ('none', 'batchnorm', 'groupnorm')."""

    def __init__(self, num_classes: int = 10, norm_type: str = "none") -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            _make_norm(norm_type, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            _make_norm(norm_type, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))