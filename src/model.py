import torch.nn as nn
from torchvision.models import efficientnet_b0


class FootNet(nn.Module):
    def __init__(self, weights="IMAGENET1K_V1"):
        super().__init__()
        self.backbone = efficientnet_b0(weights=weights).features
        layers, c = [], 1280
        for out in (256, 128, 64):
            layers += [nn.ConvTranspose2d(c, out, 4, 2, 1),
                       nn.BatchNorm2d(out), nn.ReLU()]
            c = out
        self.up = nn.Sequential(*layers)
        self.heat = nn.Conv2d(64, 2, 1)          # kênh 0: gần, kênh 1: xa
        nn.init.constant_(self.heat.bias, -4.0)  # ban đầu đoán "không có chân"
        self.air = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Linear(64, 2))

    def forward(self, x):
        f = self.up(self.backbone(x))
        return self.heat(f), self.air(f)
