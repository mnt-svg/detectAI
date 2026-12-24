"""Xem và sửa nhãn. Mỗi người lưu riêng vào labels/<tên>.csv.

Chạy tại thư mục detectAI:  python src/review_labels.py nhat

  Space : đúng, sang ảnh sau      a : bật/tắt TRÊN KHÔNG
  Chuột : đặt lại điểm chân       d : bỏ ảnh (không có người)
  b     : quay lại                q : lưu và thoát
"""
import csv
import json
import sys
from pathlib import Path

import cv2

if len(sys.argv) != 2:
    raise SystemExit("Cách dùng: python src/review_labels.py <tên của bạn>")
RAW = Path("labels_raw.csv")
OUT = Path("labels") / f"{sys.argv[1]}.csv"
DONE = OUT.with_suffix(".json")
FIELDS = ["image", "x", "y", "ankle_conf", "air"]


def read(path):
    best = {}
    if path.exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                old = best.get(row["image"])
                if old is None or float(row["ankle_conf"] or 1) > float(old["ankle_conf"] or 1):
                    best[row["image"]] = {k: row.get(k) or "" for k in FIELDS}
    return best


def save(labels, done):
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(labels[k] for k in sorted(labels) if k in done)
    DONE.write_text(json.dumps(sorted(done)))


def main():
    images = [p.as_posix() for p in sorted(Path("frames").glob("*.jpg"))]
    done = set(json.loads(DONE.read_text())) if DONE.exists() else set()
    labels = read(OUT)
    for name, row in read(RAW).items():          # ảnh chưa xem lấy từ nhãn YOLO
        if name not in done:
            labels.setdefault(name, row)
    if not images:
        print("Không có ảnh trong frames/")
        return

    click = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            click[:] = [x, y]

    cv2.namedWindow("review")
    cv2.setMouseCallback("review", on_mouse)
    # bắt đầu từ ảnh đầu tiên chưa xem
    i = next((n for n, p in enumerate(images) if p not in done), 0)

    while i < len(images):
        name = images[i]
        img = cv2.imread(name)
        scale = min(1.0, 1280 / img.shape[1])
        view = cv2.resize(img, None, fx=scale, fy=scale)
        row = labels.get(name)
        air = bool(row) and row["air"] == "1"
        if row and row["x"]:
            point = (int(float(row["x"]) * scale), int(float(row["y"]) * scale))
            cv2.circle(view, point, 7, (0, 0, 255), -1)
        text = f"{i + 1}/{len(images)}  {'TREN KHONG' if air else 'mat dat'}"
        if not row:
            text = f"{i + 1}/{len(images)}  khong co nhan"
        cv2.putText(view, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 255), 2)
        cv2.imshow("review", view)
        key = cv2.waitKey(30) & 0xFF
        new = {"image": name, "x": "", "y": "", "ankle_conf": "", "air": "0"}

        if click:
            row = row or new
            row["x"], row["y"] = (f"{v / scale:.1f}" for v in click)
            labels[name] = row
            done.add(name)
            click.clear()
        elif key == ord("a"):
            row = row or new
            row["air"] = "0" if air else "1"
            labels[name] = row
            done.add(name)
        elif key == ord("d"):
            labels.pop(name, None)
            done.add(name)
            i += 1
        elif key == ord(" "):
            done.add(name)
            i += 1
            save(labels, done)
        elif key == ord("b"):
            i = max(0, i - 1)
        elif key == ord("q"):
            break

    save(labels, done)
    cv2.destroyAllWindows()
    in_air = sum(labels[k]["air"] == "1" for k in labels if k in done)
    print(f"Đã xem {len(done)}/{len(images)} ảnh, {in_air} ảnh trên không")


if __name__ == "__main__":
    main()
