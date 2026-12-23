
import torch
import torch.nn as nn
from torchvision import models


# =====================================================
# CONFIGURATION
# =====================================================

NUM_CLASSES = 3
IMG_SIZE = 224

CLASS_NAMES = [
    "Real",
    "Print Spoof",
    "Digital Screen Spoof"
]

FIXED = {
    "batch_size": 32,
    "optimizer": "Adam",
    "epochs": 10,
    "dropout": 0.3
}

LR_PER_MODEL = {
    "CustomCNN": 0.01,
    "MobileNetV2": 0.001,
    "EfficientNetB0": 0.0001,
    "ResNet18": 0.00001
}

# EfficientNet-B0 menggunakan ImageNet normalization.
# Mapping model lain dapat disesuaikan dengan transformasi training masing-masing.
NORMALIZATION = {
    "CustomCNN": "minus1_1",
    "MobileNetV2": "imagenet",
    "EfficientNetB0": "imagenet",
    "ResNet18": "imagenet"
}


# =====================================================
# CUSTOM CNN
# =====================================================

class CustomCNN(nn.Module):

    def __init__(self, num_classes=3, dropout=0.3):
        super().__init__()

        def block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2)
            )

        self.features = nn.Sequential(
            block(3, 32),
            block(32, 64),
            block(64, 128),
            block(128, 256)
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.head(self.features(x))


# =====================================================
# MODEL BUILDER
# =====================================================

def build_model(
    name,
    dropout=0.3,
    num_classes=3,
    pretrained=False
):

    if name == "EfficientNetB0":

        weights = (
            models.EfficientNet_B0_Weights.IMAGENET1K_V1
            if pretrained else None
        )

        m = models.efficientnet_b0(weights=weights)

        m.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(
                m.classifier[1].in_features,
                num_classes
            )
        )

    elif name == "MobileNetV2":

        weights = (
            models.MobileNet_V2_Weights.IMAGENET1K_V1
            if pretrained else None
        )

        m = models.mobilenet_v2(weights=weights)

        m.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(m.last_channel, num_classes)
        )

    elif name == "ResNet18":

        weights = (
            models.ResNet18_Weights.IMAGENET1K_V1
            if pretrained else None
        )

        m = models.resnet18(weights=weights)

        m.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(m.fc.in_features, num_classes)
        )

    elif name == "CustomCNN":

        m = CustomCNN(
            num_classes=num_classes,
            dropout=dropout
        )

    else:
        raise ValueError(f"Unknown model: {name}")

    return m


# =====================================================
# MODEL INFORMATION
# =====================================================

def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
    )


def model_size_mb(model):

    total_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    total_bytes += sum(
        b.numel() * b.element_size()
        for b in model.buffers()
    )

    return total_bytes / (1024 ** 2)
