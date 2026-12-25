# Heatmap vùng hoạt động của vận động viên cầu lông

Từ video trận đấu, hệ thống tìm vị trí chân của **vận động viên ở sân gần camera**,
đổi ra tọa độ thật trên sân và vẽ heatmap để phục vụ phân tích chiến thuật.

## Nhóm

- Trần Minh Nhật – 25134073
- Nguyễn Ngô Khải Nguyên
- Đinh Vũ Bình
- Huỳnh Hậu
- Phan Ngọc Lợi

## Cách hoạt động

1. `footnet` (EfficientNet-B0 và phần giải mã do nhóm huấn luyện) tìm điểm chân.
2. `airnet` (EfficientNet-B0) nhận biết người đó đang trên không hay chạm đất.
3. Homography từ 4 góc nửa sân đổi điểm ảnh ra mét.
4. Khi đang trên không, vị trí được nội suy giữa điểm bật nhảy và điểm tiếp đất.
5. Vị trí được cộng dồn thành heatmap.

Cả hai model bắt đầu từ trọng số ImageNet. YOLO-pose chỉ dùng để tạo nhãn nháp,
không dùng khi chạy chương trình.

## Chạy thử

```bash
git clone https://github.com/mnt-svg/detectAI.git
cd detectAI
pip install -r requirements.txt
mkdir videostest
python src/heatmap.py --save
```

Đặt video vào `videostest/` trước khi chạy. Video cần quay từ phía sau sân,
camera cố định, thấy đủ nửa sân gần.

Click 4 điểm: **cột lưới trái, cột lưới phải, góc cuối phải, góc cuối trái**
(sân đôi), kiểm tra vạch vàng trùng vạch sân rồi bấm `Enter`.
`r` để click lại, `n` để tua 5 giây, `Space` tạm dừng, `q` dừng và lưu.

Kết quả nằm trong `outputs/`: ảnh heatmap, file tọa độ và video demo.
Vùng tính heatmap chỉnh bằng `X_MIN`, `X_MAX`, `Y_MIN`, `Y_MAX` trong `src/heatmap.py`.

## Huấn luyện lại

Video và ảnh không đưa lên GitHub. Tải tại: **[(dán link Google Drive)](https://drive.google.com/drive/folders/1lx3dCaJnXr7hjCSVEn7BRBjvJ_COsCQQ?usp=drive_link)**

```bash
pip install -r requirements-label.txt
python src/main.py                    # cắt ảnh và tạo nhãn nháp từ videos/
python src/review_labels.py <ten>     # sửa nhãn, bấm a nếu đang trên không
python src/train.py                   # ra footnet.pt
python src/train_air.py               # ra airnet.pt
python src/check.py                   # xem điểm đoán trong preview/
```

## Kết quả

| Model | Chỉ số | Giá trị |
|---|---|---|
| `footnet.pt` | Sai số trung vị vị trí chân | khoảng 7,7 px (video 1080p) |
| `airnet.pt` | Precision / Recall / F1 | 0,79 / 0,86 / 0,83 |

`footnet` dùng khoảng 2.370 ảnh. `airnet` được đo trên 447 ảnh, trong đó 22 ảnh trên không.
Đây là ảnh tách ra từ cùng nguồn video, nên kết quả trên video lạ có thể thấp hơn.

`footnet.pt` và `airnet.pt` là hai model chính. `footnet_v1.pt`, `footnet_v2.pt` là bản lưu cũ.

## Hạn chế

- Chỉ theo dõi người ở sân gần.
- Cần chọn 4 góc sân bằng tay.
- Nội suy giả định di chuyển thẳng đều khi trên không; phần này trễ khoảng 1–2 giây.
- Chân đá cao khi chạy ngang đôi lúc bị nhận là trên không.
- Nhãn kết hợp điểm cổ chân (YOLO) và điểm sửa tay nên chưa hoàn toàn đồng nhất.

## Cấu trúc

| File | Chức năng |
|---|---|
| `src/heatmap.py` | Chạy video, hiển thị và xuất heatmap |
| `src/model.py`, `src/airnet.py` | Cấu trúc hai model |
| `src/train.py`, `src/train_air.py` | Huấn luyện |
| `src/extractframes.py`, `src/autolabel.py`, `src/main.py` | Chuẩn bị dữ liệu |
| `src/review_labels.py`, `src/check.py` | Sửa nhãn, kiểm tra |
| `labels/` | Nhãn đã sửa của từng thành viên |
