"""ResNet-18 adapted to small images, identical to methodology/fl_common.create_resnet18."""

import torch.nn as nn
import torchvision.models as models


def create_resnet18(num_classes=10, in_channels=3):
    m = models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m
