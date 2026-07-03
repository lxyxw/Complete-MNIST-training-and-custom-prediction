# MNIST 手写数字识别入门项目

这是实验室实习的第一个深度学习小项目。目标不是追求最高准确率，而是一步一步跑通完整流程：

1. 检查 Python、conda、PyTorch 环境。
2. 加载 MNIST 数据集，并看懂图片和标签的 tensor 形状。
3. 定义一个小型 CNN。
4. 训练、评估并保存模型。
5. 用自己的手写数字图片做推理。
6. 整理实验记录并上传 GitHub。

正式工作目录：

```text
E:\lab\0703_recognize_mnist
```

目录和工具位置说明见 `PROJECT_MAP.md`。

## 当前电脑情况

目前推荐先使用已有的 conda 环境 `d2l`：

- conda: `C:\ProgramData\miniconda3\Scripts\conda.exe`
- Python: `C:\ProgramData\miniconda3\envs\d2l\python.exe`
- PyTorch: `1.12.0+cpu`
- torchvision: `0.13.0+cpu`

CPU 版本足够完成 MNIST 项目。

## 第一课：确认环境

在本项目文件夹运行：

```powershell
& 'C:\ProgramData\miniconda3\Scripts\conda.exe' run -n d2l python check_env.py
```

你应该能看到 Python、PyTorch、torchvision 版本，以及当前工作目录。

## 第二课：加载 MNIST 并看懂 batch 形状

运行：

```powershell
& 'C:\ProgramData\miniconda3\Scripts\conda.exe' run -n d2l python train.py
```

这一阶段先不训练模型，只确认数据能读进来，并理解：

- `images shape: [64, 1, 28, 28]`
- `labels shape: [64]`

含义：

- `64`：一次送进模型的图片数量，也叫 batch size。
- `1`：灰度图通道数。MNIST 不是 RGB 彩色图。
- `28 x 28`：每张图片的高和宽。
- `labels`：每张图片对应的真实数字，范围是 0 到 9。

## 第三课：定义小型 CNN 并观察形状变化

运行：

```powershell
& 'C:\ProgramData\miniconda3\Scripts\conda.exe' run -n d2l python models/small_cnn.py
```

你应该能看到数据形状从 `[64, 1, 28, 28]` 一步步变成 `[64, 10]`。

## 第四课：训练、测试并保存模型

运行：

```powershell
& 'C:\ProgramData\miniconda3\Scripts\conda.exe' run -n d2l python train.py
```

当前训练设置：

- seed: `42`
- batch size: `64`
- epochs: `3`
- optimizer: `Adam`
- learning rate: `1e-3`
- loss: `CrossEntropyLoss`
- device: `cpu`

训练脚本会生成：

```text
outputs/best_model.pt
outputs/train_log.csv
```

这两个文件是本地训练产物，不上传 GitHub。

当前一次训练结果：

```text
epoch 1: train_acc=0.9470, test_acc=0.9814
epoch 2: train_acc=0.9838, test_acc=0.9867
epoch 3: train_acc=0.9897, test_acc=0.9897
```

## 第五课：预测自己的手写数字图片

把图片放到：

```text
custom_digits/
```

文件名里建议包含真实数字，例如 `7_01.jpg` 或 `num7.png`。

运行整个文件夹预测：

```powershell
& 'C:\ProgramData\miniconda3\Scripts\conda.exe' run -n d2l python predict_custom.py --folder custom_digits --save outputs/custom_results.csv
```

如果只预测一张图片：

```powershell
& 'C:\ProgramData\miniconda3\Scripts\conda.exe' run -n d2l python predict_custom.py --image custom_digits/num7.png --verbose
```

默认会把白底黑字图片反色成更接近 MNIST 的黑底白字。如果图片本来就是黑底白字，可以加 `--no-invert`。

## GitHub 提醒

不要把 `data/` 数据集、虚拟环境、缓存文件上传到 GitHub。本项目已经用 `.gitignore` 排除了这些内容。

## 实验记录

本项目的阶段性实验记录见：

```text
report.md
```
