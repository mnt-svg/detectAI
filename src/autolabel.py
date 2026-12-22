"""Dùng YOLO-pose tạo nhãn nháp: đọc ảnh trong frames/, ghi labels_raw.csv.

Chỉ dùng để tạo nhãn, không dùng khi chạy demo.
Chỉ lấy người ở NỬA SÂN GẦN camera. Mỗi video click 4 điểm một lần
(lưu vào court.json), đúng thứ tự:
    1. chân cột lưới trái     2. chân cột lưới phải
    3. góc cuối sân phải      4. góc cuối sân trái

Chạy tại thư mục detectAI:  python src/autolabel.py
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ANKLES = [15, 16]   # thứ tự khớp COCO: cổ chân trái, phải
MIN_CONF = 0.5
COURT_FILE = Path("court.json")


def click_court(path):
    img = cv2.imread(str(path))
    scale = min(1.0, 1280 / img.shape[1])
    view = cv2.resize(img, None, fx=scale, fy=scale)
    points = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([x / scale, y / scale])
            cv2.circle(view, (x, y), 5, (0, 255, 255), -1)
            cv2.putText(view, str(len(points)), (x + 8, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    title = "Click 4 diem, Enter de luu, R de lam lai"
    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_mouse)
    clean = view.copy()
    while True:
        cv2.imshow(title, view)
        key = cv2.waitKey(20) & 0xFF
        if key == 13 and len(points) == 4:
            break
        if key == ord("r"):
            points.clear()
            view[:] = clean
        if key == 27:
            raise SystemExit("Đã hủy.")
    cv2.destroyAllWindows()
    return points


def load_courts(images):
    courts = json.loads(COURT_FILE.read_text()) if COURT_FILE.exists() else {}
    groups = {}
    for path in images:
        groups.setdefault(path.stem.rsplit("_", 1)[0], []).append(path)
    for video, paths in groups.items():
        if video not in courts:
            print(f"Chọn sân cho video: {video}")
            courts[video] = click_court(paths[len(paths) // 2])
            COURT_FILE.write_text(json.dumps(courts))
    return courts


def in_near_half(x, y, court, width):
    """Trong nửa sân gần, cho lố ra ngoài 3% bề rộng ảnh, không quá lưới."""
    polygon = np.array(court, dtype=np.float32)
    dist = cv2.pointPolygonTest(polygon, (float(x), float(y)), True)
    net_y = min(court[0][1], court[1][1])
    return dist >= -0.03 * width and y >= net_y - 10


def main():
    images = sorted(Path("frames").glob("*.jpg"))
    if not images:
        print("Không có ảnh trong frames/. Hãy chạy extractframes.py trước.")
        return

    courts = load_courts(images)
    teacher = YOLO("yolo11m-pose.pt")   # lần đầu sẽ tự tải về
    rows = 0

    with open("labels_raw.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "person", "x", "y", "ankle_conf"])

        for i, path in enumerate(images, 1):
            r = teacher(str(path), imgsz=1280, verbose=False)[0]
            kp = r.keypoints
            court = courts[path.stem.rsplit("_", 1)[0]]
            width = r.orig_shape[1]
            if kp is not None and kp.conf is not None:
                for n, (xy, conf) in enumerate(zip(kp.xy, kp.conf)):
                    c = conf[ANKLES].min().item()
                    if c > MIN_CONF:
                        x, y = xy[ANKLES].mean(0).tolist()
                        if not in_near_half(x, y, court, width):
                            continue
                        writer.writerow([path.as_posix(), n, round(x, 1),
                                         round(y, 1), round(c, 2)])
                        rows += 1
            if i % 50 == 0 or i == len(images):
                print(f"{i}/{len(images)} ảnh")

    print(f"Đã ghi {rows} dòng vào labels_raw.csv")


if __name__ == "__main__":
    main()