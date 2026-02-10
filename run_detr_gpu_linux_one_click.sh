#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FULL_DETR_DIR="$ROOT_DIR/detr_full"
VENV_DIR="$ROOT_DIR/.venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCH_CUDA_INDEX_URL="${TORCH_CUDA_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
TORCH_VERSION="${TORCH_VERSION:-2.5.1}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.20.1}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "❌ 未找到 $PYTHON_BIN，请先安装 Python 3.10+"
  exit 1
fi

if ! command -v git >/dev/null 2>&1; then
  echo "❌ 未找到 git，请先安装 git"
  exit 1
fi

if [ ! -d "$FULL_DETR_DIR/.git" ]; then
  echo "📥 拉取 DETR 官方完整代码到 $FULL_DETR_DIR"
  git clone https://github.com/facebookresearch/detr.git "$FULL_DETR_DIR"
else
  echo "ℹ️ 检测到已有 detr_full，跳过 clone"
fi

if [ ! -d "$VENV_DIR" ]; then
  echo "📦 创建虚拟环境: $VENV_DIR"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip setuptools wheel
python -m pip install --index-url "$TORCH_CUDA_INDEX_URL" \
  "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION"
python -m pip install cython pycocotools scipy
python -m pip install -r "$FULL_DETR_DIR/requirements.txt"
python -m pip install -e "$FULL_DETR_DIR"

cat <<MSG

✅ GPU 环境准备完成。

下一步（你提供自己的 COCO 格式数据集路径后直接跑）：

1) 单卡训练（示例）:
   source .venv/bin/activate
   cd detr_full
   python main.py --coco_path /你的/coco数据集 --output_dir ../outputs/train_gpu

2) 多卡训练（示例，4 卡）:
   source .venv/bin/activate
   cd detr_full
   torchrun --nproc_per_node=4 main.py --coco_path /你的/coco数据集 --output_dir ../outputs/train_gpu_4gpus

3) 评估（示例）:
   source .venv/bin/activate
   cd detr_full
   python main.py --eval --resume /你的/checkpoint.pth --coco_path /你的/coco数据集 --output_dir ../outputs/eval

说明：
- 你要学习的 DETR 所有模块都在 detr_full/ 下（models、datasets、engine、main 等）。
- 如果你的 CUDA 版本不是 12.1，可覆盖 TORCH_CUDA_INDEX_URL 环境变量后重跑。
MSG
