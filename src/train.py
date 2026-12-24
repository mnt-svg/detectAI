"""Train nhánh tìm chân cho người ở sân gần.

Chạy tại thư mục detectAI:  python src/train.py
Gộp nhãn đã sửa trong labels/*.csv; chưa có thì dùng labels_raw.csv.
"""
import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from model import FootNet

W, H = 512, 288          # ảnh đưa vào model
HW, HH = 128, 72         # bản đồ nhiệt đầu ra
EPOCHS, BATCH, LR = 30, 8, 3e-4
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def read_labels():
    """Gộp mọi file labels/*.csv; chưa có thì dùng labels_raw.csv."""
    paths = sorted(Path("labels").glob("*.csv")) or [Path("labels_raw.csv")]
    best, missing = {}, set()           # mỗi ảnh lấy 1 người tin cậy nhất
    for path in paths:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("air") == "1":
                    continue
                if not Path(row["image"]).exists():
                    missing.add(row["image"])
                    continue
                conf = float(row.get("ankle_conf") or 1)
                if row["image"] not in best or conf > best[row["image"]][2]:
                    best[row["image"]] = (float(row["x"]), float(row["y"]), conf)
    print(f"Đọc {len(best)} ảnh từ: {', '.join(p.name for p in paths)}")
    if missing:
        print(f"CẢNH BÁO: thiếu {len(missing)} ảnh trong frames/, đã bỏ qua")
    return sorted((k, v[0], v[1]) for k, v in best.items())


class FootData(Dataset):
    def __init__(self, items, augment):
        self.items, self.augment = items, augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, x, y = self.items[i]
        img = cv2.imread(path)
        h0, w0 = img.shape[:2]
        img = cv2.cvtColor(cv2.resize(img, (W, H)), cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255
        u, v = x / w0, y / h0                    # tọa độ từ 0 đến 1
        if self.augment:
            img = np.clip(img * random.uniform(0.7, 1.3), 0, 1)
            if random.random() < 0.5:
                img, u = img[:, ::-1], 1 - u
        img = ((img - MEAN) / STD).transpose(2, 0, 1).copy()
        gx, gy = np.meshgrid(np.arange(HW), np.arange(HH))
        target = np.exp(-((gx - u * HW) ** 2 + (gy - v * HH) ** 2) / (2 * 2.0 ** 2))
        return (torch.from_numpy(img), torch.from_numpy(target.astype(np.float32)),
                torch.tensor([u, v], dtype=torch.float32),
                torch.tensor([w0, h0], dtype=torch.float32))


def main():
    items = read_labels()
    if len(items) < 20:
        raise SystemExit("Quá ít ảnh có nhãn, cần ít nhất 20.")
    cut = int(len(items) * 0.85)                 # 15% cuối để kiểm tra
    train = DataLoader(FootData(items[:cut], True), BATCH, shuffle=True,
                       num_workers=4, drop_last=True)
    val = DataLoader(FootData(items[cut:], False), BATCH, num_workers=4)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FootNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for img, target, _, _ in train:
            heat, _ = model(img.to(device))
            loss = loss_fn(heat[:, 0], target.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()

        model.eval()
        errors = []
        with torch.no_grad():
            for img, _, uv, size in val:
                heat = model(img.to(device))[0][:, 0]
                idx = heat.flatten(1).argmax(1).cpu()
                pred = torch.stack([(idx % HW) / HW, (idx // HW) / HH], 1)
                errors += ((pred - uv) * size).norm(dim=1).tolist()
        err = float(np.median(errors))
        print(f"epoch {epoch:2d}  loss {total / len(train):.4f}  sai số {err:.1f} px")
        if err < best:
            best = err
            torch.save(model.state_dict(), "footnet.pt")

    print(f"Đã lưu footnet.pt (sai số trung vị tốt nhất {best:.1f} px)")


if __name__ == "__main__":
    main()
