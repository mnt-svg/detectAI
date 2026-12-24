# Heatmap vùng hoạt động của vận động viên cầu lông

Tìm vị trí chân vận động viên trong video, từ đó tạo heatmap trên sân.
Mô hình: backbone EfficientNet-B0 (pretrain ImageNet) và phần tìm điểm chân do nhóm huấn luyện.

**Tình trạng:** đã cắt ảnh, gán nhãn và huấn luyện được cho người ở sân gần.
Phần tạo heatmap và nhận biết "trên không" đang phát triển.

## Nhóm

- Trần Minh Nhật – 25134073
- Nguyễn Ngô Khải Nguyên
- Đinh Vũ Bình
- Hậu
- Lợi

## Cấu trúc

| File | Chức năng |
|---|---|
| `src/extractframes.py` | Cắt khung hình từ video |
| `src/autolabel.py` | Dùng YOLO-pose tạo nhãn nháp (`labels_raw.csv`) |
| `src/main.py` | Chạy hai bước trên, **không huấn luyện** |
| `src/review_labels.py` | Sửa nhãn thủ công, lưu `labels.csv` |
| `src/model.py` | Cấu trúc mạng |
| `src/train.py` | Huấn luyện, ưu tiên `labels.csv` nếu có |
| `src/check.py` | Vẽ điểm đoán lên ảnh để kiểm tra |
| `footnet.pt` | Trọng số đã huấn luyện |

YOLO chỉ dùng để tạo nhãn nháp, không dùng khi huấn luyện hay chạy mô hình của nhóm.

## Cài đặt

```bash
git clone https://github.com/mnt-svg/detectAI.git
cd detectAI
pip install -r requirements-label.txt
```

`requirements-label.txt` đã bao gồm `requirements.txt`.

## Huấn luyện

1. Tạo thư mục `videos/` và đặt video vào đó (tên không dấu).
2. Cắt khung hình: `python src/extractframes.py`
3. Gán nhãn: `python src/autolabel.py`
   Cửa sổ chọn sân hiện ra, click theo thứ tự rồi bấm Enter:
   cột lưới trái, cột lưới phải, góc cuối sân phải, góc cuối sân trái.
4. Sửa nhãn (nên làm): `python src/review_labels.py`
5. Huấn luyện: `python src/train.py`
6. Kiểm tra kết quả: `python src/check.py` (ảnh nằm trong `preview/`)

**Lưu ý:** mỗi lần chạy `train.py`, `footnet.pt` bị ghi đè và huấn luyện lại từ đầu.
Muốn giữ bản cũ thì đổi tên file trước khi chạy.
