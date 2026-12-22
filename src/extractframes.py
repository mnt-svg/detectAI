"""Cắt khung hình từ mọi video trong thư mục videos/ ra thư mục frames/.

Cài đặt:  pip install opencv-python
Chạy:     python extract_frames.py
          python extract_frames.py --every 1.2   (lấy dày hơn)
"""
import argparse
from pathlib import Path

import cv2

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def extract(video, out_dir, every):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"Không mở được: {video.name}")
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps * every))
    index = saved = 0

    while cap.grab():                      # đọc lướt từng khung
        if index % step == 0:
            ok, frame = cap.retrieve()     # chỉ lấy ảnh khi cần lưu
            path = out_dir / f"{video.stem}_{index:06d}.jpg"
            if ok and cv2.imwrite(str(path), frame):
                saved += 1
        index += 1

    cap.release()
    print(f"{video.name}: {saved} ảnh")
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", default="videos", help="thư mục video")
    parser.add_argument("--out", default="frames", help="thư mục lưu ảnh")
    parser.add_argument("--every", type=float, default=2.0,
                        help="số giây giữa hai ảnh")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    folder = Path(args.videos)
    videos = sorted(p for p in folder.glob("*") if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        print(f"Không thấy video nào trong '{folder}/'")
        return

    total = sum(extract(v, out_dir, args.every) for v in videos)
    print(f"Tổng cộng: {total} ảnh trong '{out_dir}/'")


if __name__ == "__main__":
    main()