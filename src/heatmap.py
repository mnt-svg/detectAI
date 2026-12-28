"""Video trong videostest/ -> heatmap vùng hoạt động của người ở sân gần.

Chạy tại thư mục detectAI:
  python src/heatmap.py                 (chọn video trong videostest/)
  python src/heatmap.py --save          (lưu thêm video giao diện để làm demo)

Click 4 điểm: cột lưới trái, cột lưới phải, góc cuối phải, góc cuối trái.
  Enter: bắt đầu   r: click lại   n: tua 5 giây   q: thoát
Khi đang chạy:  Space: tạm dừng   q: dừng và lưu kết quả
"""
import argparse
import csv
from collections import deque
from pathlib import Path

import cv2
import numpy as np

# Kích thước nửa sân đôi (mét). y = 0 ở lưới, y = 6.7 ở cuối sân.
COURT_W, COURT_L = 6.10, 6.70
# Vùng được tính vào heatmap (sửa theo yêu cầu, ví dụ sân đơn: 0.46 và 5.64)
X_MIN, X_MAX = 0.0, 6.10
Y_MIN, Y_MAX = 0.0, 6.70
MARGIN = 0.3           # cho lố ra ngoài vùng (mét), lố thì kéo về mép
Y_OFFSET = 0           # hạ điểm chân xuống (pixel, tính trên video 1080p)
MIN_SCORE = 0.1        # độ tin tối thiểu của model
RATE = 10              # số lần đo mỗi giây
PPM = 100              # pixel mỗi mét trên hình heatmap
MAX_AIR = 1.5          # "trên không" lâu hơn (giây) là đoán sai, bỏ qua

W, H, HW, HH = 512, 288, 128, 72          # giống train.py
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
CORNERS = np.float32([[0, 0], [COURT_W, 0], [COURT_W, COURT_L], [0, COURT_L]])
LINES = [((0, 0), (0, 6.7)), ((6.1, 0), (6.1, 6.7)), ((0, 6.7), (6.1, 6.7)),
         ((.46, 0), (.46, 6.7)), ((5.64, 0), (5.64, 6.7)),
         ((0, 1.98), (6.1, 1.98)), ((0, 5.94), (6.1, 5.94)),
         ((3.05, 1.98), (3.05, 6.7))]


def load_model(weights):
    """Trả về hàm: ảnh BGR -> (x, y, độ tin) của chân người sân gần."""
    import torch
    from model import FootNet

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FootNet(weights=None).to(device).eval()
    model.load_state_dict(torch.load(weights, map_location=device))
    print(f"Đã nạp {weights}, chạy trên {device}")

    def predict(frame):
        img = cv2.cvtColor(cv2.resize(frame, (W, H)), cv2.COLOR_BGR2RGB)
        img = (img.astype(np.float32) / 255 - MEAN) / STD
        x = torch.from_numpy(img.transpose(2, 0, 1).copy())[None].to(device)
        with torch.no_grad():
            heat = model(x)[0][0, 0].sigmoid()
        i = int(heat.argmax())
        h, w = frame.shape[:2]
        return ((i % HW) / HW * w, (i // HW) / HH * h,
                float(heat.flatten()[i]))

    return predict


def pick_video(folder):
    videos = sorted(p for p in Path(folder).glob("*")
                    if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"})
    if not videos:
        raise SystemExit(f"Không có video nào trong {folder}/")
    if len(videos) == 1:
        return videos[0]
    for i, v in enumerate(videos, 1):
        print(f"  {i}. {v.name}")
    return videos[int(input("Chọn số: ")) - 1]


def click_court(cap, fps):
    points, pos = [], 0

    def on_mouse(event, x, y, flags, scale):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x / state["scale"], y / state["scale"]))

    state = {"scale": 1.0}
    cv2.namedWindow("court", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("court", 1100, 620)
    cv2.setMouseCallback("court", on_mouse)
    ok, frame = cap.read()
    while ok:
        state["scale"] = s = min(1.0, 1280 / frame.shape[1])
        view = cv2.resize(frame, None, fx=s, fy=s)
        for n, (x, y) in enumerate(points, 1):
            p = (int(x * s), int(y * s))
            cv2.circle(view, p, 5, (0, 255, 255), -1)
            cv2.putText(view, str(n), p, 0, 0.8, (0, 255, 255), 2)
        if len(points) == 4:      # vẽ thử vạch sân để kiểm tra
            matrix = cv2.getPerspectiveTransform(np.float32(points) * s, CORNERS)
            draw_lines(view, np.linalg.inv(matrix), (0, 255, 255))
        cv2.putText(view, "1 luoi trai  2 luoi phai  3 cuoi phai  4 cuoi trai"
                    "  | Enter  r  n", (10, 30), 0, 0.7, (255, 255, 255), 2)
        cv2.imshow("court", view)
        key = cv2.waitKey(30) & 0xFF
        if key == 13 and len(points) == 4:
            cv2.destroyWindow("court")
            return np.float32(points), frame
        if key == ord("r"):
            points.clear()
        if key == ord("n"):
            pos += int(fps * 5)
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ok, frame = cap.read()
        if key == ord("q"):
            break
    raise SystemExit("Chưa chọn sân.")


def to_image(points, inverse):
    return cv2.perspectiveTransform(np.float32([points]), inverse)[0]


def draw_lines(img, inverse, color):
    for a, b in LINES:
        p, q = to_image([a, b], inverse).astype(int)
        cv2.line(img, tuple(map(int, p)), tuple(map(int, q)), color, 1)


def court_score(frame, inverse):
    """Tỉ lệ điểm trên vạch sân thật sự sáng hơn hai bên (đúng góc máy)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.int16)
    h, w = gray.shape
    off = max(3, round(9 * h / 1080))
    t = np.linspace(0, 1, 60)[:, None]
    hit = total = 0
    for a, b in LINES:
        pts = to_image(np.float32(a) + t * (np.float32(b) - np.float32(a)), inverse)
        d = pts[-1] - pts[0]
        normal = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
        sides = []
        for k in range(-2, 3):               # dò quanh vạch +-2 px
            c = np.rint(pts + normal * k).astype(int)
            l = np.rint(pts + normal * (k - off)).astype(int)
            r = np.rint(pts + normal * (k + off)).astype(int)
            inside = np.all([(p[:, 0] >= 0) & (p[:, 0] < w) &
                             (p[:, 1] >= 0) & (p[:, 1] < h) for p in (c, l, r)], 0)
            ok = np.zeros(len(pts), bool)
            v = [gray[p[inside, 1], p[inside, 0]] for p in (c, l, r)]
            ok[inside] = (v[0] > v[1] + 15) & (v[0] > v[2] + 15)
            sides.append(ok)
        hit += int(max(o.sum() for o in sides))   # cả vạch cùng một độ lệch
        total += len(pts)
    return hit / total


def render(grid):
    """Vẽ heatmap lên sân nhìn từ trên xuống, lưới ở phía trên."""
    pad = 40
    h, w = grid.shape
    court = np.full((h + 2 * pad, w + 2 * pad, 3), (70, 120, 60), np.uint8)
    area = court[pad:pad + h, pad:pad + w]
    if grid.max() > 0:
        blur = cv2.GaussianBlur(grid, (0, 0), 0.22 * PPM)
        norm = np.sqrt(blur / blur.max())        # nhìn rõ cả vùng ít đi qua
        color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        alpha = np.clip(norm * 1.8, 0, 0.85)[..., None]
        area[:] = (area * (1 - alpha) + color * alpha).astype(np.uint8)
    for a, b in LINES:
        p = tuple(int(v * PPM) + pad for v in a)
        q = tuple(int(v * PPM) + pad for v in b)
        cv2.line(court, p, q, (255, 255, 255), 3)
    cv2.line(court, (pad, pad), (pad + w, pad), (0, 220, 255), 6)
    return court


def fit(img, height):
    return cv2.resize(img, (round(img.shape[1] * height / img.shape[0]), height))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="videostest")
    ap.add_argument("--weights", default="footnet.pt")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--save", action="store_true", help="lưu video giao diện")
    args = ap.parse_args()

    video = pick_video(args.videos)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    predict = load_model(args.weights)
    jumping = None
    if Path("airnet.pt").exists():
        import airnet
        jumping = airnet.load("airnet.pt")
        print("Đã nạp airnet.pt (nhận biết trên không)")
    last, pending = None, []      # điểm chạm đất cuối, các thời điểm đang nhảy

    def add(t, mx, my):
        grid[min(int(my * PPM), grid.shape[0] - 1),
             min(int(mx * PPM), grid.shape[1] - 1)] += 1
        rows.append((round(t, 2), round(float(mx), 2), round(float(my), 2)))

    def land(point):
        """Rải các khung đang nhảy đều trên đoạn từ điểm bật đến điểm đáp."""
        if last and pending and pending[-1] - pending[0] <= MAX_AIR:
            end = point or last       # không có điểm đáp thì giữ điểm bật
            for k, tk in enumerate(pending, 1):
                a = k / (len(pending) + 1)
                add(tk, last[0] + a * (end[0] - last[0]),
                    last[1] + a * (end[1] - last[1]))
        pending.clear()
    points, ref = click_court(cap, fps)
    matrix = cv2.getPerspectiveTransform(points, CORNERS)
    inverse = np.linalg.inv(matrix)
    ref_score = court_score(ref, inverse)
    if ref_score < 0.2:
        print("CẢNH BÁO: 4 điểm có vẻ không khớp vạch sân, kiểm tra lại.")

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    grid = np.zeros((int(COURT_L * PPM), int(COURT_W * PPM)), np.float32)
    step = max(1, round(fps / RATE))
    recent = deque(maxlen=5)
    writer, rows, used, skipped, index = None, [], 0, 0, 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    cv2.namedWindow("heatmap", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("heatmap", 1100, 410)
    while index / fps < args.minutes * 60 and cap.grab():
        index += 1
        if (index - 1) % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        t = (index - 1) / fps
        view = frame.copy()
        status = "bo qua: khong phai goc san"
        if court_score(frame, inverse) >= 0.6 * ref_score:
            x, y, score = predict(frame)
            y += Y_OFFSET * frame.shape[0] / 1080
            mx, my = to_image([(x, y)], matrix)[0]
            inside = (X_MIN - MARGIN <= mx <= X_MAX + MARGIN and
                      Y_MIN - MARGIN <= my <= Y_MAX + MARGIN)
            status = "bo qua: model khong chac / ngoai san"
            if score >= MIN_SCORE and jumping and jumping(frame, x, y) > 0.5:
                # đang nhảy: chưa biết điểm đáp, tạm giữ lại
                status = "TREN KHONG"
                if last:
                    pending.append(t)
                cv2.circle(view, (int(x), int(y)), 14, (255, 0, 0), -1)
            elif score >= MIN_SCORE and inside:
                if pending:
                    recent.clear()        # vừa đáp: không làm mượt với điểm cũ
                recent.append((mx, my))
                mx, my = np.median(recent, axis=0)       # làm mượt
                mx = float(np.clip(mx, X_MIN, X_MAX))
                my = float(np.clip(my, Y_MIN, Y_MAX))
                land((mx, my))
                add(t, mx, my)
                last = (mx, my)
                status = f"x={mx:.2f}m  y={my:.2f}m"
                cv2.circle(view, (int(x), int(y)), 14, (0, 255, 255), -1)
                cv2.circle(view, (int(x), int(y)), 18, (0, 0, 0), 3)
            draw_lines(view, inverse, (0, 255, 255))
        else:
            land(None)
            recent.clear()
            last = None                       # chuyển cảnh, quay chậm, cận mặt
        if status.startswith("bo qua"):
            skipped += 1
        else:
            used += 1

        left = fit(view, 720)
        cv2.putText(left, f"{int(t // 60):02d}:{t % 60:04.1f}  {status}",
                    (15, 705), 0, 0.8, (255, 255, 255), 2)
        screen = np.hstack([left, fit(render(grid), 720)])
        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(
                    str(out / f"demo_{video.stem}.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"), fps / step,
                    (screen.shape[1], screen.shape[0]))
            writer.write(screen)
        cv2.imshow("heatmap", fit(screen, 600))
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break

    land(None)
    rows.sort()
    if writer:
        writer.release()
    cv2.imwrite(str(out / f"heatmap_{video.stem}.png"), render(grid))
    with open(out / f"positions_{video.stem}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "x_m", "y_m"])
        w.writerows(rows)
    print(f"Dùng {used} khung, bỏ {skipped} khung. Kết quả trong {out}/")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
