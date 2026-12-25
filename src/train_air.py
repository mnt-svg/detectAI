"""Train model nhận biết "trên không" từ nhãn trong labels/*.csv.

Chạy tại thư mục detectAI:  python src/train_air.py   (lưu ra airnet.pt)
"""
import csv
import random
from pathlib import Path

import cv2
import numpy as np

import airnet

EPOCHS, BATCH, LR = 12, 32, 1e-4


def read_items():
    items = {}
    for path in sorted(Path("labels").glob("*.csv")):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                if not row["x"] or not Path(row["image"]).exists():
                    continue
                air = int(row.get("air") == "1")
                old = items.get(row["image"])
                if old is None or air > old[2]:
                    items[row["image"]] = (float(row["x"]), float(row["y"]), air)
    return sorted((k, *v) for k, v in items.items())


def split(items):
    """Chia theo đoạn video khoảng 30 giây, tránh ảnh gần giống lọt cả hai tập."""
    groups = {}
    for item in items:
        name, _, index = Path(item[0]).stem.rpartition("_")
        key = (name, int(index) // 900 if index.isdigit() else 0)
        groups.setdefault(key, []).append(item)
    keys = sorted(groups)
    random.Random(0).shuffle(keys)
    need = 0.2 * sum(i[3] for i in items)
    train, val, got = [], [], 0
    for key in keys:
        positives = sum(i[3] for i in groups[key])
        take = got < need and positives > 0 and got + positives <= 2 * need
        take = take or (positives == 0 and random.Random(str(key)).random() < 0.2)
        (val if take else train).extend(groups[key])
        got += positives if take else 0
    return train, val


class AirData:
    def __init__(self, items, augment):
        self.items, self.augment = items, augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, x, y, air = self.items[i]
        img = cv2.imread(path)
        if self.augment:            # giả lập sai số vị trí của model chân
            x += random.uniform(-20, 20)
            y += random.uniform(-20, 20)
        patch = airnet.crop(img, x, y)
        if self.augment:
            if random.random() < 0.5:
                patch = patch[:, ::-1]
            patch = np.clip(patch * random.uniform(0.7, 1.3), 0, 255).astype(np.uint8)
        return airnet.to_array(patch), np.float32(air)


def main():
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    items = read_items()
    train, val = split(items)
    n_air = sum(i[3] for i in train)
    v_air = sum(i[3] for i in val)
    print(f"train {len(train)} ảnh ({n_air} trên không), "
          f"kiểm tra {len(val)} ảnh ({v_air} trên không)")
    if n_air < 20 or v_air < 5:
        raise SystemExit("Quá ít ảnh trên không để train và đo.")

    weights = [0.5 / n_air if i[3] else 0.5 / (len(train) - n_air) for i in train]
    loader = DataLoader(AirData(train, True), BATCH, num_workers=4,
                        sampler=WeightedRandomSampler(weights, len(train)))
    val_loader = DataLoader(AirData(val, False), BATCH, num_workers=4)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = airnet.build("IMAGENET1K_V1").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best = -1.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            loss = loss_fn(model(x.to(device))[:, 0], y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()

        model.eval()
        tp = fp = fn = 0
        with torch.no_grad():
            for x, y in val_loader:
                pred = model(x.to(device))[:, 0].cpu() > 0      # ngưỡng 0.5
                tp += int((pred & (y == 1)).sum())
                fp += int((pred & (y == 0)).sum())
                fn += int((~pred & (y == 1)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        print(f"epoch {epoch:2d}  loss {total / len(loader):.3f}  "
              f"precision {precision:.2f}  recall {recall:.2f}  F1 {f1:.2f}")
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), "airnet.pt")

    print(f"Đã lưu airnet.pt (F1 tốt nhất {best:.2f})")


if __name__ == "__main__":
    main()
