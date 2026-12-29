"""Video trong videostest/ -> heatmap vùng hoạt động của người ở sân gần.

Chạy tại thư mục detectAI:
  python src/heatmap.py                 (chọn video trong videostest/)
  python src/heatmap.py --save          (lưu thêm video giao diện để làm demo)
  python src/heatmap.py --rate 20       (tăng khung/giây để video mượt hơn)
  python src/heatmap.py --no-show       (không mở cửa sổ xem để chạy nhanh hơn)
  python src/heatmap.py --full-sec 10   (chậm thành đỏ hơn)
  python src/heatmap.py --move-dist 0.4 (bỏ qua cả những bước nhích nhỏ)
  python src/heatmap.py --hold 3        (giữ màu vàng lâu hơn)

Click 4 điểm: cột lưới trái, cột lưới phải, góc cuối phải, góc cuối trái.
  Enter: bắt đầu   r: click lại   n: tua 5 giây   q: thoát
Khi đang chạy:  Space: tạm dừng   q: dừng và lưu kết quả
"""
import argparse
import csv
import time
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
FULL_SEC = 5           # di chuyển qua một chỗ cộng dồn bao nhiêu giây thì thành đỏ
MOVE_WINDOW = 1.0      # xét di chuyển trong khoảng thời gian gần nhất (giây)
MOVE_DIST = 0.4        # nửa sau lệch nửa đầu quá mức này (mét) là di chuyển
MOVE_HOLD = 2.0        # đã di chuyển thì giữ thêm bấy nhiêu giây mới tính đứng yên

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
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    model = FootNet(weights=None).to(device).eval()
    model.load_state_dict(torch.load(weights, map_location=device))
    print(f"Đã nạp {weights}, chạy trên {device}")

    def predict(frame):
        img = cv2.cvtColor(cv2.resize(frame, (W, H)), cv2.COLOR_BGR2RGB)
        img = (img.astype(np.float32) / 255 - MEAN) / STD
        x = torch.from_numpy(img.transpose(2, 0, 1).copy())[None].to(device)
        with torch.inference_mode():
            heat = model(x)[0][0, 0].sigmoid()
        heat = heat.cpu().numpy()
        row, col = np.unravel_index(heat.argmax(), heat.shape)
        # trọng tâm vùng 5x5 quanh đỉnh: điểm chân không nhảy từng ô
        r0, c0 = max(row - 2, 0), max(col - 2, 0)
        patch = heat[r0:row + 3, c0:col + 3] ** 2
        rs, cs = np.indices(patch.shape)
        cy = r0 + (rs * patch).sum() / (patch.sum() + 1e-9)
        cx = c0 + (cs * patch).sum() / (patch.sum() + 1e-9)
        h, w = frame.shape[:2]
        return (float(cx) / HW * w, float(cy) / HH * h, float(heat[row, col]))

    return predict


def is_moving(history, min_dist):
    """So vị trí trung vị nửa đầu và nửa sau của khoảng thời gian gần nhất."""
    if len(history) < 2 or history[-1][0] - history[0][0] < 0.7 * MOVE_WINDOW:
        return False              # chưa đủ dữ liệu để kết luận
    xy = np.array([(x, y) for _, x, y in history])
    half = len(xy) // 2
    shift = np.median(xy[-half:], axis=0) - np.median(xy[:half], axis=0)
    return bool(np.hypot(*shift) > min_dist)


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

    def on_mouse(event, x, y, flags, param):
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


def prepare_court_score(inverse, shape):
    """Tính sẵn tọa độ lấy mẫu quanh 8 vạch sân để không phải tính lại mỗi khung."""
    h, w = shape[:2]
    off = max(3, round(9 * h / 1080))
    t = np.linspace(0, 1, 60)[:, None]
    samples, total = [], 0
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
            sides.append((c[inside, 1], c[inside, 0],
                          l[inside, 1], l[inside, 0],
                          r[inside, 1], r[inside, 0]))
        samples.append(sides)
        total += len(pts)
    return samples, total


def _gray_at(frame, y, x):
    """Quy đổi BGR -> độ sáng chỉ tại các pixel cần lấy mẫu."""
    px = frame[y, x].astype(np.int32)
    return (px[:, 0] * 29 + px[:, 1] * 150 + px[:, 2] * 77) >> 8


def court_score(frame, samples, total):
    """Tỉ lệ điểm trên vạch sân thật sự sáng hơn hai bên (đúng góc máy)."""
    if total == 0:
        return 0.0
    hit = 0
    for sides in samples:
        best = 0
        for cy, cx, ly, lx, ry, rx in sides:
            vc = _gray_at(frame, cy, cx)
            vl = _gray_at(frame, ly, lx)
            vr = _gray_at(frame, ry, rx)
            cnt = int(((vc > vl + 15) & (vc > vr + 15)).sum())
            if cnt > best:
                best = cnt
        hit += best                          # cả vạch cùng một độ lệch
    return hit / total


def render(grid, full_count=0, out_h=None, fast=False):
    """Vẽ heatmap lên sân nhìn từ trên xuống, lưới ở phía trên.

    full_count: số lần đo tại cùng một chỗ để thành đỏ.
    Bằng 0 thì chỗ đứng nhiều nhất là đỏ.
    fast=True: làm mờ trên lưới nhỏ để hiển thị trực tiếp nhanh hơn nhiều.
    """
    pad = 40
    h, w = grid.shape
    sigma = 0.22 * PPM
    full = full_count / (2 * np.pi * sigma ** 2)

    if fast:
        out_h = out_h or (h + 2 * pad)
        scale = out_h / (h + 2 * pad)
        pad_s = round(pad * scale)
        ah = out_h - 2 * pad_s
        aw = round(w * scale)
        court = np.full((out_h, aw + 2 * pad_s, 3), (70, 120, 60), np.uint8)
        if grid.max() > 0:
            sh, sw = max(1, h // 5), max(1, w // 5)
            small = cv2.resize(grid, (sw, sh), interpolation=cv2.INTER_AREA)
            s_ratio = np.sqrt((sh * sw) / (h * w))
            sigma_s = max(0.5, sigma * s_ratio)
            k = int(round(sigma_s * 3)) * 2 + 1
            blur = cv2.GaussianBlur(small, (k, k), sigma_s)
            norm = np.sqrt(blur / max(float(blur.max()), full))
            color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
            alpha = np.clip(norm * 1.8, 0, 0.85)[..., None]
            bg = np.full_like(color, (70, 120, 60))
            blended = (bg * (1 - alpha) + color * alpha).astype(np.uint8)
            court[pad_s:pad_s + ah, pad_s:pad_s + aw] = cv2.resize(
                blended, (aw, ah), interpolation=cv2.INTER_LINEAR)
        sx, sy = aw / COURT_W, ah / COURT_L
        for a, b in LINES:
            p = (round(a[0] * sx) + pad_s, round(a[1] * sy) + pad_s)
            q = (round(b[0] * sx) + pad_s, round(b[1] * sy) + pad_s)
            cv2.line(court, p, q, (255, 255, 255), max(1, round(3 * scale)))
        cv2.line(court, (pad_s, pad_s), (pad_s + aw, pad_s),
                 (0, 220, 255), max(2, round(6 * scale)))
        return court

    court = np.full((h + 2 * pad, w + 2 * pad, 3), (70, 120, 60), np.uint8)
    area = court[pad:pad + h, pad:pad + w]
    if grid.max() > 0:
        blur = cv2.GaussianBlur(grid, (0, 0), sigma)
        # đỉnh đạt được nếu full_count lần đo đều nằm đúng một điểm
        # căn bậc hai để nhìn rõ cả vùng ít đi qua
        norm = np.sqrt(blur / max(blur.max(), full))
        color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        alpha = np.clip(norm * 1.8, 0, 0.85)[..., None]
        area[:] = (area * (1 - alpha) + color * alpha).astype(np.uint8)
    for a, b in LINES:
        p = tuple(int(v * PPM) + pad for v in a)
        q = tuple(int(v * PPM) + pad for v in b)
        cv2.line(court, p, q, (255, 255, 255), 3)
    cv2.line(court, (pad, pad), (pad + w, pad), (0, 220, 255), 6)
    return court if out_h is None else fit(court, out_h)


def fit(img, height):
    return cv2.resize(img, (round(img.shape[1] * height / img.shape[0]), height))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="videostest")
    ap.add_argument("--weights", default="footnet.pt")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--save", action="store_true", help="lưu video giao diện")
    ap.add_argument("--rate", type=float, default=RATE,
                    help="số lần đo và hiển thị mỗi giây")
    ap.add_argument("--no-show", action="store_true",
                    help="tắt cửa sổ xem trực tiếp để chạy nhanh hơn")
    ap.add_argument("--full-sec", type=float, default=FULL_SEC,
                    help="số giây di chuyển qua một chỗ để thành đỏ")
    ap.add_argument("--move-dist", type=float, default=MOVE_DIST,
                    help="quãng đường tối thiểu (mét) để tính là di chuyển")
    ap.add_argument("--hold", type=float, default=MOVE_HOLD,
                    help="số giây giữ trạng thái di chuyển")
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

    moving_until = -1.0           # còn tính là di chuyển đến thời điểm này
    grid_dirty = True             # chỉ vẽ lại heatmap khi có điểm mới

    def add(t, mx, my, moving=True):
        nonlocal grid_dirty
        if moving:                # đứng yên thì không cộng vào heatmap
            grid[min(int(my * PPM), grid.shape[0] - 1),
                 min(int(mx * PPM), grid.shape[1] - 1)] += 1
            grid_dirty = True
        rows.append((round(t, 2), round(float(mx), 2), round(float(my), 2),
                     int(moving)))

    def land(point):
        """Rải các khung đang nhảy đều trên đoạn từ điểm bật đến điểm đáp."""
        if last and pending and pending[-1] - pending[0] <= MAX_AIR:
            end = point or last       # không có điểm đáp thì giữ điểm bật
            far = np.hypot(end[0] - last[0], end[1] - last[1]) > args.move_dist
            for k, tk in enumerate(pending, 1):
                a = k / (len(pending) + 1)
                add(tk, last[0] + a * (end[0] - last[0]),
                    last[1] + a * (end[1] - last[1]),
                    far or tk <= moving_until)
        pending.clear()

    points, ref = click_court(cap, fps)
    matrix = cv2.getPerspectiveTransform(points, CORNERS)
    inverse = np.linalg.inv(matrix)
    court_samples, court_total = prepare_court_score(inverse, ref.shape)
    ref_score = court_score(ref, court_samples, court_total)
    if ref_score < 0.2:
        print("CẢNH BÁO: 4 điểm có vẻ không khớp vạch sân, kiểm tra lại.")

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    grid = np.zeros((int(COURT_L * PPM), int(COURT_W * PPM)), np.float32)
    step = max(1, round(fps / max(args.rate, 0.1)))
    real_rate = fps / step
    full_count = args.full_sec * real_rate    # tính theo tốc độ đo thực tế
    recent = deque(maxlen=max(3, round(0.5 * real_rate)))
    history = deque()             # (thời điểm, x, y) gần đây để xét di chuyển
    writer, rows, used, skipped, index = None, [], 0, 0, 0
    court_view = None

    need_screen = args.save or not args.no_show
    view_h = 720 if args.save else 600
    font_scale = 0.8 * view_h / 720
    font_thick = max(1, round(2 * view_h / 720))
    last_shape, s_view, inverse_view = None, 1.0, inverse

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if not args.no_show:
        cv2.namedWindow("heatmap", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("heatmap", 1100, 410)

    t0 = time.perf_counter()
    while index / fps < args.minutes * 60 and cap.grab():
        index += 1
        if (index - 1) % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        t = (index - 1) / fps
        status = "bo qua: khong phai goc san"
        drew_lines = False
        circle_pt, circle_color, circle_outline = None, None, False

        if frame.shape[:2] != last_shape:
            last_shape = frame.shape[:2]
            s_view = view_h / last_shape[0]
            inverse_view = np.diag([s_view, s_view, 1.0]) @ inverse

        if court_score(frame, court_samples, court_total) >= 0.6 * ref_score:
            drew_lines = True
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
                circle_pt, circle_color = (x, y), (255, 0, 0)
            elif score >= MIN_SCORE and inside:
                if pending:
                    recent.clear()        # vừa đáp: không làm mượt với điểm cũ
                recent.append((mx, my))
                mx, my = np.median(recent, axis=0)       # làm mượt
                mx = float(np.clip(mx, X_MIN, X_MAX))
                my = float(np.clip(my, Y_MIN, Y_MAX))
                history.append((t, mx, my))
                while t - history[0][0] > MOVE_WINDOW:
                    history.popleft()
                moving = is_moving(history, args.move_dist)
                if pending and last:      # vừa đáp: so với điểm bật
                    moving = moving or bool(
                        np.hypot(mx - last[0], my - last[1]) > args.move_dist)
                if moving:
                    moving_until = t + args.hold
                moving = t <= moving_until
                land((mx, my))
                add(t, mx, my, moving)
                last = (mx, my)
                status = (f"x={mx:.2f}m  y={my:.2f}m  "
                          f"{'di chuyen' if moving else 'dung yen'}")
                # vàng: đang di chuyển, xám: đứng yên
                circle_pt = (x, y)
                circle_color = (0, 255, 255) if moving else (160, 160, 160)
                circle_outline = True
        else:
            land(None)
            recent.clear()
            history.clear()
            moving_until = -1.0
            last = None                       # chuyển cảnh, quay chậm, cận mặt
        if status.startswith("bo qua"):
            skipped += 1
        else:
            used += 1

        if need_screen:
            left = fit(frame, view_h)
            if drew_lines:
                draw_lines(left, inverse_view, (0, 255, 255))
            if circle_pt is not None:
                px, py = round(circle_pt[0] * s_view), round(circle_pt[1] * s_view)
                r1 = max(4, round(14 * s_view))
                cv2.circle(left, (px, py), r1, circle_color, -1)
                if circle_outline:
                    r2 = r1 + max(2, round(4 * s_view))
                    cv2.circle(left, (px, py), r2, (0, 0, 0), max(1, round(3 * s_view)))
            cv2.putText(left, f"{int(t // 60):02d}:{t % 60:04.1f}  {status}",
                        (15, view_h - 15), 0, font_scale, (255, 255, 255), font_thick)
            if grid_dirty or court_view is None:
                court_view = render(grid, full_count, out_h=view_h, fast=True)
                grid_dirty = False
            screen = np.hstack([left, court_view])
            if args.save:
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(out / f"demo_{video.stem}.mp4"),
                        cv2.VideoWriter_fourcc(*"mp4v"), real_rate,
                        (screen.shape[1], screen.shape[0]))
                writer.write(screen)
            if not args.no_show:
                cv2.imshow("heatmap", screen)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    key = cv2.waitKey(0) & 0xFF
                if key == ord("q"):
                    break

    elapsed = time.perf_counter() - t0
    land(None)
    rows.sort()
    cap.release()
    if writer:
        writer.release()
    # ảnh tổng kết dùng đủ dải màu: chỗ đứng nhiều nhất là đỏ (chất lượng đầy đủ)
    ok, png = cv2.imencode(".png", render(grid))
    if ok:      # ghi kiểu này để tên video có dấu vẫn lưu được trên Windows
        (out / f"heatmap_{video.stem}.png").write_bytes(png.tobytes())
    with open(out / f"positions_{video.stem}.csv", "w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["time_s", "x_m", "y_m", "moving"])
        table.writerows(rows)
    total_frames = used + skipped
    print(f"Dùng {used} khung, bỏ {skipped} khung trong {elapsed:.1f}s "
          f"({total_frames / max(elapsed, 1e-6):.1f} khung/giây). Kết quả trong {out}/")
    if not args.no_show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
