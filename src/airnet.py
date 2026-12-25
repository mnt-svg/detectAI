"""Model nhỏ phân loại người sân gần: đang nhảy hay chạm đất."""
import cv2
import numpy as np

SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def crop(frame, x, y):
    """Cắt ô vuông quanh chân, lấy thêm phần thân phía trên."""
    h = frame.shape[0]
    side = int(0.32 * h)
    center = (float(x), float(y) - 0.08 * h)
    patch = cv2.getRectSubPix(frame, (side, side), center)
    return cv2.resize(patch, (SIZE, SIZE))


def to_array(patch):
    img = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    return ((img - MEAN) / STD).transpose(2, 0, 1).copy()


def build(weights=None):
    import torch.nn as nn
    from torchvision.models import efficientnet_b0

    model = efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(1280, 1)
    return model


def load(path):
    """Trả về hàm: (ảnh, x, y) -> xác suất đang trên không."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build().to(device).eval()
    model.load_state_dict(torch.load(path, map_location=device))

    def predict(frame, x, y):
        t = torch.from_numpy(to_array(crop(frame, x, y)))[None].to(device)
        with torch.no_grad():
            return float(model(t).sigmoid())

    return predict
