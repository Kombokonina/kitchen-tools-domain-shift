"""The two models: a small CNN trained from scratch and ResNet-18."""
import torch
import torch.nn as nn
from torchvision import models


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), conv_block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name, n_classes, pretrained=True):
    if name == "scratch":
        return SmallCNN(n_classes)
    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m
    raise ValueError(f"unknown model {name}")


def load_model(run_dir, device="cpu"):
    import json
    cfg = json.load(open(f"{run_dir}/config.json"))
    model = build_model(cfg["model"], cfg["n_classes"], pretrained=False)
    model.load_state_dict(torch.load(f"{run_dir}/best.pt", map_location=device, weights_only=True))
    return model.to(device).eval(), cfg
