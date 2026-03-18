# YOLOE Traffic Sign Extraction 🚦

Dự án này sử dụng mô hình **YOLOE (THU-MIG)** để tự động phát hiện (detect), khoanh vùng và cắt (crop) các vùng chứa biển báo giao thông từ hình ảnh. Mã nguồn được tối ưu phục vụ cho quá trình chuẩn bị dữ liệu (Data Preparation) cho báo cáo/bài toán nghiên cứu LexiSignVQA (VLSP 2025).

## 🚀 Tính năng nổi bật
- Nhận diện biển báo giao thông với độ chính xác cực cao dựa trên cơ chế open-vocabulary detection của YOLOE.
- Khả năng xử lý trực tiếp từ đường dẫn URL tải từ internet, file ảnh có sẵn, hoặc nhận diện rà quét toàn bộ thư mục ảnh.
- Tự động cắt (crop) và lưu các vùng biển báo kèm theo mức độ tin cậy (confidence score).
- Script tự động nhận dạng và chuyển đổi sang môi trường ảo (virtual environment) để tránh xung đột thư viện hệ thống.

## 🛠️ Yêu cầu hệ thống
- Khuyến nghị sử dụng: macOS / Linux (Ubuntu) / Windows (qua WSL hoặc Git Bash).
- Môi trường: Python `3.10` hoặc `3.11`.

## ⚙️ Hướng dẫn cài đặt

Cách an toàn và chuẩn xác nhất để triển khai dự án là tiến hành dùng file script `setup_yoloe.sh` đính kèm. Kịch bản này sẽ gánh vác việc tạo môi trường ảo độc lập, tải mã nguồn gốc của YOLOE, cài dependencies cấu trúc và tải file weight hạng nặng (`mobileclip_blt.pt`).

```bash
# Bước 1: Clone kho lưu trữ này (nếu bạn chưa thực hiện)
git clone <đường-dẫn-repo-github-của-bạn>
cd YOLOE

# Bước 2: Chạy lệnh tự động hóa cài đặt hệ thống
bash setup_yoloe.sh

# Bước 3: Kích hoạt môi trường (Tuỳ chọn: Nếu bạn không sử dụng script chính vì script Python đã có tính năng tự kích hoạt env)
source venv_yoloe/bin/activate
```

*Lưu ý: Các file model nặng (`*.pt`, `*.bin`, `*.safetensors`), lịch sử môi trường ảo (`venv_yoloe/`, `yoloe_repo/`) và sản phẩm model tạo ra (`output/`) đều đã được lập cấu hình loại trừ bằng file `.gitignore` để không chiếm dụng bộ nhớ GitHub.*

## 📖 Hướng dẫn sử dụng

Chương trình chính `extract_traffic_signs.py` được tối ưu hóa linh động với đa dạng tham số. 

**1. Nhận diện trực tiếp URL từ internet:**
```bash
python extract_traffic_signs.py --image_url "https://example.com/road.jpg"
```

**2. Nhận diện hình ảnh local:**
```bash
python extract_traffic_signs.py --image_path "đường/dẫn/đến/file.jpg"
```

**3. Nhận diện hàng loạt (Batch Processing) từ một thư mục:**
```bash
python extract_traffic_signs.py --image_dir "đường/dẫn/đến/thư_mục_ảnh/"
```

**4. Tuỳ chỉnh chuyên sâu thông số kĩ thuật chụp ảnh nhỏ (Img Resolution & Threshold):**
```bash
# Đẩy mạnh độ phân giải ảnh (imgsz) lên 2560 giúp mô hình chiếu vi mô detect cực tốt vào các biển báo ở xa hoặc kích cỡ quá bé.
python extract_traffic_signs.py --image_path "photo.jpg" --imgsz 2560 --threshold 0.15 --output_dir "ket_qua/"
```

## 📂 Cơ cấu thư mục đầu ra
Nhóm kết quả tiêu chuẩn sẽ phân trích được lưu ở thư mục xuất `output/`:
```text
output/
├── anh1_annotated.jpg               # Ảnh nguyên mẫu đã được vẽ trực quan các Bounding Box
└── anh1_signs/                      # Thư mục chứa từng ảnh biển báo được cắt gọn (crop)
    ├── sign_001_conf0.92.jpg
    └── sign_002_conf0.74.jpg
```
