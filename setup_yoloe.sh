#!/bin/bash
# ============================================================
# Setup script for YOLOE Traffic Sign Extraction
# Tạo môi trường và cài đặt YOLOE (THU-MIG) trên macOS
# ============================================================

set -e

echo "=========================================="
echo "  YOLOE Traffic Sign Extraction - Setup"
echo "=========================================="

# Tìm Python 3.10+
PYTHON=""
for p in python3.11 python3.10; do
    if command -v $p &> /dev/null; then
        PYTHON=$(command -v $p)
        break
    fi
done

# Fallback: check homebrew paths
if [ -z "$PYTHON" ]; then
    for p in /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3.10 /usr/local/bin/python3.11 /usr/local/bin/python3.10; do
        if [ -x "$p" ]; then
            PYTHON="$p"
            break
        fi
    done
fi

if [ -z "$PYTHON" ]; then
    echo "❌ Cần Python 3.10 trở lên. Cài đặt bằng:"
    echo "   brew install python@3.10"
    exit 1
fi

echo "  Sử dụng Python: $PYTHON ($($PYTHON --version))"

# 1. Tạo virtual environment
echo ""
echo "[1/5] Tạo virtual environment..."
if [ ! -d "venv_yoloe" ]; then
    $PYTHON -m venv venv_yoloe
    echo "  ✅ Đã tạo venv_yoloe"
else
    echo "  ℹ️  venv_yoloe đã tồn tại, bỏ qua"
fi

# Activate
source venv_yoloe/bin/activate

# Use setuptools < 81 vì setuptools 81+ removed pkg_resources
# YOLOE's third_party/CLIP requires pkg_resources
pip install --upgrade pip 'setuptools<81' wheel

# 2. Clone YOLOE repo
echo ""
echo "[2/5] Clone YOLOE repo..."
if [ ! -d "yoloe_repo" ]; then
    git clone --filter=blob:none https://github.com/THU-MIG/yoloe.git yoloe_repo
    echo "  ✅ Đã clone YOLOE repo"
else
    echo "  ℹ️  yoloe_repo đã tồn tại, bỏ qua"
fi

# 3. Install dependencies from cloned repo
echo ""
echo "[3/5] Cài đặt YOLOE và dependencies..."

echo "  → Installing CLIP..."
pip install --no-build-isolation ./yoloe_repo/third_party/CLIP

echo "  → Installing ml-mobileclip..."
pip install --no-build-isolation ./yoloe_repo/third_party/ml-mobileclip

echo "  → Installing lvis-api..."
pip install --no-build-isolation ./yoloe_repo/third_party/lvis-api

echo "  → Installing YOLOE..."
pip install --no-build-isolation ./yoloe_repo

# Cài thêm các thư viện cần thiết
pip install requests Pillow opencv-python-headless

echo "  ✅ Đã cài đặt xong dependencies"

# 4. Tải MobileClip weights (required by YOLOE)
echo ""
echo "[4/5] Tải MobileClip weights..."
if [ ! -f "mobileclip_blt.pt" ]; then
    curl -L -o mobileclip_blt.pt https://docs-assets.developer.apple.com/ml-research/datasets/mobileclip/mobileclip_blt.pt
    echo "  ✅ Đã tải mobileclip_blt.pt"
else
    echo "  ℹ️  mobileclip_blt.pt đã tồn tại, bỏ qua"
fi

# 5. Tạo thư mục output
echo ""
echo "[5/5] Tạo thư mục output..."
mkdir -p output
echo "  ✅ Đã tạo thư mục output/"

echo ""
echo "=========================================="
echo "  ✅ Setup hoàn tất!"
echo "=========================================="
echo ""
echo "Cách sử dụng:"
echo "  1. Activate environment:  source venv_yoloe/bin/activate"
echo "  2. Chạy script:          python3 extract_traffic_signs.py --image_url \"URL_CỦA_ẢNH\""
echo ""
echo "Ví dụ:"
echo "  python3 extract_traffic_signs.py --image_url \"https://trangtri360.com/wp-content/uploads/2025/06/uu-diem-cua-bien-bao-giao-thong.jpg\""
echo ""
