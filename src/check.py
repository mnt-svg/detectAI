"""Vẽ điểm chân model đoán (chấm đỏ) lên các ảnh kiểm tra, lưu vào preview/.

Chạy tại thư mục detectAI:  python src/check.py
"""
from pathlib import Path

import cv2
import torch

from model import FootNet
from train import H, HH, HW, MEAN, STD, W, read_labels

device = "cuda" if torch.cuda.is_available() else "cpu"
model = FootNet(weights=None).to(device).eval()
model.load_state_dict(torch.load("footnet.pt", map_location=device))
out = Path("preview")
out.mkdir(exist_ok=True)

items = read_labels()
for path, _, _ in items[int(len(items) * 0.85):]:
    img = cv2.imread(path)
    x = cv2.cvtColor(cv2.resize(img, (W, H)), cv2.COLOR_BGR2RGB) / 255.0
    x = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)).float()
    with torch.no_grad():
        heat = model(x[None].to(device))[0][0, 0]
    i = int(heat.argmax())
    u = int((i % HW) / HW * img.shape[1])
    v = int((i // HW) / HH * img.shape[0])
    cv2.circle(img, (u, v), 10, (0, 0, 255), -1)
    cv2.imwrite(str(out / Path(path).name), img)

print(f"Đã lưu ảnh vào {out}/")
