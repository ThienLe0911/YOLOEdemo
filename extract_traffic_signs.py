#!/usr/bin/env python3
"""
YOLOE Traffic Sign Extraction Script
=====================================
Sử dụng YOLOE (THU-MIG) để detect và crop biển báo giao thông từ ảnh.
Dựa theo paper: LexiSignVQA (VLSP 2025)

Usage:
    # Detect từ URL
    python3 extract_traffic_signs.py --image_url "https://example.com/image.jpg"

    # Detect từ file local
    python3 extract_traffic_signs.py --image_path "path/to/image.jpg"

    # Detect từ thư mục chứa nhiều ảnh
    python3 extract_traffic_signs.py --image_dir "path/to/images/"

    # Tuỳ chỉnh threshold và output
    python3 extract_traffic_signs.py --image_path "image.jpg" --threshold 0.3 --output_dir "results/"
"""

import argparse
import os
import sys
import glob
from pathlib import Path

# Auto-bootstrap to use venv_yoloe if it exists
script_dir = os.path.dirname(os.path.abspath(__file__))
venv_python = os.path.join(script_dir, "venv_yoloe", "bin", "python3")
if os.path.exists(venv_python) and sys.executable != venv_python:
    print(f"🔄 Đang tự động chuyển sang môi trường ảo (venv_yoloe)...")
    os.execv(venv_python, [venv_python] + sys.argv)

import cv2
import numpy as np
import requests
from PIL import Image
from io import BytesIO


def load_yoloe_model(model_name="yoloe-v8l-seg", device="cpu"):
    """
    Load YOLOE model từ HuggingFace.
    Model sẽ tự động download lần đầu tiên.

    Args:
        model_name: Tên model (yoloe-v8s-seg, yoloe-v8m-seg, yoloe-v8l-seg, etc.)
        device: Device để chạy inference ("cpu" hoặc "cuda:0")

    Returns:
        model: YOLOE model đã load
    """
    try:
        from ultralytics import YOLOE
    except ImportError:
        print("❌ Lỗi: Chưa cài đặt YOLOE.")
        print("   Chạy: bash setup_yoloe.sh")
        print("   Hoặc: pip install git+https://github.com/THU-MIG/yoloe.git")
        sys.exit(1)

    print(f"📦 Đang load model {model_name}...")
    print(f"   (Model sẽ tự động download lần đầu tiên)")

    # Load model từ HuggingFace
    hf_repo = f"jameslahm/{model_name}"
    model = YOLOE.from_pretrained(hf_repo)

    print(f"✅ Đã load model {model_name}")
    return model


def set_text_prompt(model, class_names):
    """
    Thiết lập text prompt cho YOLOE (open-vocabulary detection).

    Args:
        model: YOLOE model
        class_names: List tên class cần detect, ví dụ ["traffic sign"]
    """
    print(f"🏷️  Text prompt: {class_names}")
    # Initialize the model instance explicitly if using from_pretrained
    if hasattr(model, 'model'):
        model_instance = model.model
    else:
        model_instance = model

    # YOLOE API requires get_text_pe and model to be in eval mode
    model_instance.eval()
    text_embeddings = model_instance.get_text_pe(class_names)
    model.set_classes(class_names, text_embeddings)
    return model


def load_image_from_url(url):
    """Tải ảnh từ URL và trả về đường dẫn file tạm."""
    print(f"🌐 Đang tải ảnh từ URL...")
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    img = Image.open(BytesIO(response.content)).convert("RGB")

    # Lưu tạm vào file
    temp_path = "/tmp/yoloe_input_image.jpg"
    img.save(temp_path)
    print(f"   ✅ Đã tải ảnh ({img.width}x{img.height})")
    return temp_path


def detect_traffic_signs(model, image_path, threshold=0.15, imgsz=1280, device="cpu"):
    """
    Chạy YOLOE inference trên một ảnh.

    Args:
        model: YOLOE model đã set text prompt
        image_path: Đường dẫn đến ảnh input
        threshold: Ngưỡng confidence (0.0 - 1.0)
        imgsz: Kích thước xử lý ảnh (càng lớn càng detect tốt vật nhỏ)
        device: Device để inference

    Returns:
        results: Kết quả detection từ YOLOE
    """
    print(f"🔍 Đang detect biển báo (threshold={threshold}, imgsz={imgsz})...")

    results = model.predict(
        source=image_path,
        conf=threshold,
        imgsz=imgsz,
        retina_masks=True,
        agnostic_nms=True,
        device=device,
        save=False,
        verbose=False,
    )

    return results


def crop_and_save_signs(image_path, results, output_dir="output", image_name=None):
    """
    Crop từng biển báo được detect và lưu vào thư mục output.

    Args:
        image_path: Đường dẫn ảnh gốc
        results: Kết quả detection từ YOLOE
        output_dir: Thư mục output
        image_name: Tên file gốc (dùng cho naming)

    Returns:
        num_signs: Số biển báo đã detect và crop
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load ảnh gốc
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Không thể đọc ảnh: {image_path}")
        return 0

    if image_name is None:
        image_name = Path(image_path).stem

    result = results[0]  # Chỉ có 1 ảnh

    # Lấy bounding boxes
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        print("⚠️  Không phát hiện biển báo nào trong ảnh.")
        return 0

    num_signs = len(boxes)
    print(f"✅ Phát hiện {num_signs} biển báo!")
    print()

    # Tạo subfolder cho ảnh này
    signs_dir = os.path.join(output_dir, f"{image_name}_signs")
    os.makedirs(signs_dir, exist_ok=True)

    # Crop từng biển báo
    for i, box in enumerate(boxes):
        # Lấy tọa độ bounding box
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        conf = box.conf[0].cpu().numpy()

        # Thêm padding (5%) để không bị cắt sát
        h, w = img.shape[:2]
        pad_x = int((x2 - x1) * 0.05)
        pad_y = int((y2 - y1) * 0.05)
        x1_pad = max(0, x1 - pad_x)
        y1_pad = max(0, y1 - pad_y)
        x2_pad = min(w, x2 + pad_x)
        y2_pad = min(h, y2 + pad_y)

        # Crop
        cropped = img[y1_pad:y2_pad, x1_pad:x2_pad]

        # Lưu ảnh crop
        crop_path = os.path.join(signs_dir, f"sign_{i+1:03d}_conf{conf:.2f}.jpg")
        cv2.imwrite(crop_path, cropped)

        print(f"   📌 Biển #{i+1}: bbox=({x1},{y1},{x2},{y2}), confidence={conf:.3f}")
        print(f"      → Saved: {crop_path}")

    # Lưu ảnh gốc với bounding boxes được vẽ
    annotated_img = result.plot()
    annotated_path = os.path.join(output_dir, f"{image_name}_annotated.jpg")
    cv2.imwrite(annotated_path, annotated_img)
    print(f"\n   🖼️  Ảnh annotated: {annotated_path}")

    return num_signs


def process_single_image(model, image_path, threshold, imgsz, output_dir, device, image_name=None):
    """Xử lý một ảnh duy nhất."""
    results = detect_traffic_signs(model, image_path, threshold, imgsz, device)
    num_signs = crop_and_save_signs(image_path, results, output_dir, image_name)
    return num_signs


def main():
    parser = argparse.ArgumentParser(
        description="YOLOE Traffic Sign Extraction - Detect và crop biển báo giao thông từ ảnh",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ:
  # Detect từ URL
  python3 extract_traffic_signs.py --image_url "https://example.com/road.jpg"

  # Tăng resolution (imgsz) để detect vật nhỏ tốt hơn
  python3 extract_traffic_signs.py --image_path "photo.jpg" --imgsz 1280
        """,
    )

    # Input options (chọn 1 trong 3)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--image_url", type=str, help="URL của ảnh cần detect")
    input_group.add_argument("--image_path", type=str, help="Đường dẫn file ảnh local")
    input_group.add_argument("--image_dir", type=str, help="Thư mục chứa nhiều ảnh")

    # Configuration
    parser.add_argument(
        "--threshold", type=float, default=0.15,
        help="Ngưỡng confidence (0.0-1.0, mặc định: 0.15)"
    )
    parser.add_argument(
        "--imgsz", type=int, default=2560,
        help="Kích thước ảnh xử lý (mặc định: 2560 để detect biển báo siêu nhỏ)"
    )
    parser.add_argument(
        "--output_dir", type=str, default="output",
        help="Thư mục lưu kết quả (mặc định: output/)"
    )
    parser.add_argument(
        "--model", type=str, default="yoloe-v8l-seg",
        choices=["yoloe-v8s-seg", "yoloe-v8m-seg", "yoloe-v8l-seg",
                 "yoloe-11s-seg", "yoloe-11m-seg", "yoloe-11l-seg"],
        help="Model YOLOE (mặc định: yoloe-v8l-seg)"
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Device: cpu hoặc cuda:0 (mặc định: cpu)"
    )
    parser.add_argument(
        "--classes", type=str, nargs="+",
        default=[
            "traffic sign", "road sign", "street sign", 
            "pedestrian crossing sign", "bicycle sign", 
            "prohibition sign", "warning sign"
        ],
        help="Tên class cần detect (càng chi tiết càng dễ detect)"
    )

    args = parser.parse_args()

    # Banner
    print("=" * 55)
    print("  🚦 YOLOE Traffic Sign Extraction")
    print("  Based on: LexiSignVQA (VLSP 2025)")
    print("=" * 55)
    print()

    # 1. Load model
    model = load_yoloe_model(args.model, args.device)

    # 2. Set text prompt
    model = set_text_prompt(model, args.classes)

    # 3. Xử lý ảnh
    total_signs = 0

    if args.image_url:
        # Từ URL
        image_path = load_image_from_url(args.image_url)
        total_signs = process_single_image(
            model, image_path, args.threshold, args.imgsz, args.output_dir, args.device
        )

    elif args.image_path:
        # Từ file local
        if not os.path.exists(args.image_path):
            print(f"❌ File không tồn tại: {args.image_path}")
            sys.exit(1)
        total_signs = process_single_image(
            model, args.image_path, args.threshold, args.imgsz, args.output_dir, args.device
        )

    elif args.image_dir:
        # Từ thư mục
        if not os.path.isdir(args.image_dir):
            print(f"❌ Thư mục không tồn tại: {args.image_dir}")
            sys.exit(1)

        # Tìm tất cả ảnh trong thư mục
        extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
        image_files = []
        for ext in extensions:
            image_files.extend(glob.glob(os.path.join(args.image_dir, ext)))
            image_files.extend(glob.glob(os.path.join(args.image_dir, ext.upper())))
        image_files = sorted(set(image_files))

        if not image_files:
            print(f"⚠️  Không tìm thấy ảnh nào trong: {args.image_dir}")
            sys.exit(1)

        print(f"📂 Tìm thấy {len(image_files)} ảnh trong {args.image_dir}")
        print()

        for idx, img_path in enumerate(image_files, 1):
            print(f"{'─' * 40}")
            print(f"📷 [{idx}/{len(image_files)}] {os.path.basename(img_path)}")
            num = process_single_image(
                model, img_path, args.threshold, args.imgsz, args.output_dir, args.device,
                image_name=Path(img_path).stem,
            )
            total_signs += num
            print()

    # Summary
    print()
    print("=" * 55)
    print(f"  📊 Tổng kết: Phát hiện {total_signs} biển báo")
    print(f"  📁 Kết quả lưu tại: {os.path.abspath(args.output_dir)}/")
    print("=" * 55)


if __name__ == "__main__":
    main()
