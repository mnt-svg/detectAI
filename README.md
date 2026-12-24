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
| `src/review_labels.py` | Sửa nhãn thủ công, lưu `labels/<tên>.csv` |
| `src/model.py` | Cấu trúc mạng |
| `src/train.py` | Huấn luyện, gộp nhãn trong `labels/` |
| `src/check.py` | Vẽ điểm đoán lên ảnh để kiểm tra |
| `labels/` | Nhãn đã sửa của từng thành viên |
| `footnet.pt` | Trọng số đã huấn luyện |

YOLO chỉ dùng để tạo nhãn nháp, không dùng khi huấn luyện hay chạy mô hình của nhóm.

## Cài đặt

```bash
git clone https://github.com/mnt-svg/detectAI.git
cd detectAI
pip install -r requirements-label.txt
```

`requirements-label.txt` đã bao gồm `requirements.txt`.

## Dữ liệu

Video và ảnh không đưa lên GitHub. Tải tại: [**(dán link Google Drive)**](https://drive.google.com/drive/folders/1lx3dCaJnXr7hjCSVEn7BRBjvJ_COsCQQ?usp=drive_link)

- Đặt video vào `videos/`, tên không dấu và không trùng nhau (`tran1.mp4`, `tran2.mp4`).
- Tên ảnh phải khớp với file nhãn: dùng đúng video gốc và đúng nhịp `--every`,
  hoặc chép sẵn ảnh vào `frames/`.

## Gán nhãn (mỗi thành viên)

1. Cắt khung hình: `python src/extractframes.py`
2. Tạo nhãn nháp: `python src/autolabel.py`
   Cửa sổ chọn sân hiện ra, click theo thứ tự rồi bấm Enter:
   cột lưới trái, cột lưới phải, góc cuối sân phải, góc cuối sân trái.
3. Sửa nhãn: `python src/review_labels.py <tên>`

| Phím | Tác dụng |
|---|---|
| `Space` | Đúng, sang ảnh sau |
| `a` | Bật/tắt "trên không" |
| Click chuột | Đặt lại điểm chân |
| `d` | Bỏ ảnh |
| `b` | Quay lại |
| `q` | Lưu và thoát |

4. Đưa nhãn lên GitHub:

```bash
git add labels
git commit -m "Nhan cua <ten>"
git pull
git push
```

## Huấn luyện

```bash
git pull
python src/train.py
python src/check.py
```

- `train.py` gộp mọi file `labels/*.csv`, bỏ qua ảnh "trên không".
  Chưa có file nào thì dùng `labels_raw.csv`.
- Nếu có cảnh báo thiếu ảnh, hãy bổ sung vào `frames/`.
- Mỗi lần chạy, mô hình được huấn luyện lại từ trọng số ImageNet và ghi đè `footnet.pt`.
- Ảnh kiểm tra kết quả nằm trong `preview/`.
