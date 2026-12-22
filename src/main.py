import torch.nn as nn
from torchvision.models import efficientnet_b0

class FootNet(nn.Module):
    def __init__(self):
        super().__init__()
        b = efficientnet_b0(weights="IMAGENET1K_V1")  
        self.backbone = nn.Sequential(*list(b.children())[:-2])
        layers, c = [], 1280
        for out in (256, 128, 64):
            layers += [nn.ConvTranspose2d(c, out, 4, 2, 1),
                       nn.BatchNorm2d(out), nn.ReLU()]
            c = out
        self.up = nn.Sequential(*layers)
        self.heat = nn.Conv2d(64, 2, 1)        
        self.air = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Linear(64, 2))  

    def forward(self, x):
        f = self.up(self.backbone(x))
        return self.heat(f), self.air(f)

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # thư mục detectAI

for script in ["extractframes.py", "autolabel.py"]:
    print(f"--- {script} ---")
    subprocess.run([sys.executable, str(ROOT / "src" / script)],
                   cwd=ROOT, check=True)

print("Xong. Kiểm tra ảnh và labels_raw.csv trước khi train.")