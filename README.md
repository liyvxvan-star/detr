# DETR（Linux + GPU）一键准备脚本

你说得非常对：你要 **GPU**、**Linux**、并且要保留 **DETR 全部模块源码** 方便逐行学习。

这个仓库现在提供了一个一键脚本：

```bash
./run_detr_gpu_linux_one_click.sh
```

它会自动完成：
1. 拉取官方完整仓库到 `detr_full/`（包含 `models/`, `datasets/`, `engine.py`, `main.py` 等全部模块）
2. 创建 Python 虚拟环境 `.venv`
3. 安装 CUDA 版 PyTorch（默认 cu121）
4. 安装 DETR 依赖并 `pip install -e detr_full`

---

## 0. 先确认你的机器

- 系统：Linux
- 有 NVIDIA GPU
- 驱动和 CUDA 运行时可用（`nvidia-smi` 能正常输出）
- Python 3.10+

---

## 1. 一键准备

```bash
./run_detr_gpu_linux_one_click.sh
```

首次运行会下载依赖和官方代码，时间会比较长。

---

## 2. 你自己准备数据集后，直接训练

> 要求：COCO 格式（你说你会自己找数据集，这里只给命令模板）

### 单卡训练

```bash
source .venv/bin/activate
cd detr_full
python main.py --coco_path /你的/coco数据集 --output_dir ../outputs/train_gpu
```

### 多卡训练（示例：4 卡）

```bash
source .venv/bin/activate
cd detr_full
torchrun --nproc_per_node=4 main.py --coco_path /你的/coco数据集 --output_dir ../outputs/train_gpu_4gpus
```

### 评估已有权重

```bash
source .venv/bin/activate
cd detr_full
python main.py --eval --resume /你的/checkpoint.pth --coco_path /你的/coco数据集 --output_dir ../outputs/eval
```

---

## 3. 如果你 CUDA 版本不是 12.1

脚本默认使用 cu121。如果你是别的版本，运行前覆盖这个变量：

```bash
export TORCH_CUDA_INDEX_URL=https://download.pytorch.org/whl/cu118
./run_detr_gpu_linux_one_click.sh
```

---

## 4. 你要看的“全部模块”在哪

脚本执行后，完整源码在：

- `detr_full/models/`
- `detr_full/datasets/`
- `detr_full/main.py`
- `detr_full/engine.py`
- `detr_full/util/`

这样你就可以按模块逐个学习参数含义、训练流程和推理逻辑。
