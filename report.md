# MNIST 手写数字识别实验记录

## 1. 项目简介

本项目完成了一个本地 MNIST 手写数字识别小闭环：加载 MNIST 数据集，定义小型 CNN，训练并保存模型，然后用自己的手写数字图片进行预测。

项目重点不是追求最高准确率，而是理解数据形状、模型结构、训练流程、模型保存与加载，以及自定义图片预测失败的原因。

## 2. 环境与数据

- Python: 3.9.25
- PyTorch: 1.12.0+cpu
- torchvision: 0.13.0+cpu
- device: cpu
- 数据集: torchvision.datasets.MNIST
- 训练集数量: 60000
- 测试集数量: 10000

MNIST 图像经过如下预处理：

```text
ToTensor()
Normalize((0.1307,), (0.3081,))
```

训练和测试 batch 形状：

```text
images: [64, 1, 28, 28]
labels: [64]
```

## 3. 模型结构

模型文件：

```text
models/small_cnn.py
```

模型输入输出形状变化：

```text
[64, 1, 28, 28]
-> [64, 16, 28, 28]
-> [64, 16, 14, 14]
-> [64, 32, 14, 14]
-> [64, 32, 7, 7]
-> [64, 1568]
-> [64, 128]
-> [64, 10]
```

其中 `[64, 10]` 表示每张图片输出 10 个类别分数，分别对应数字 0 到 9。

## 4. 训练设置

- seed: 42
- epochs: 3
- batch size: 64
- optimizer: Adam
- learning rate: 1e-3
- loss: CrossEntropyLoss

训练结果：

```text
epoch 1: train_acc=0.9470, test_acc=0.9814
epoch 2: train_acc=0.9838, test_acc=0.9867
epoch 3: train_acc=0.9897, test_acc=0.9897
```

保存文件：

```text
outputs/best_model.pt
outputs/train_log.csv
```

`best_model.pt` 保存的是测试集准确率最高时的模型参数。

## 5. 自定义图片预测

预测脚本：

```text
predict_custom.py
```

自定义图片预处理流程：

```text
读取图片
-> 转灰度图
-> 反色
-> resize 到 28x28
-> ToTensor
-> Normalize
-> unsqueeze(0)，变成 [1, 1, 28, 28]
```

自定义图片预测结果：

```text
num1.png: true=1 pred=1 correct=1
num2.png: true=2 pred=2 correct=1
num3.png: true=3 pred=3 correct=1
num4.png: true=4 pred=4 correct=1
num5.png: true=5 pred=5 correct=1
num6.png: true=6 pred=6 correct=1
num7.png: true=7 pred=7 correct=1
num8.png: true=8 pred=8 correct=1
num9.png: true=9 pred=2 correct=0
num9_handwriting.jpg: true=9 pred=1 correct=0
```

自定义图片准确率：

```text
8 / 10 = 80%
```

## 6. 错误分析

两个数字 9 预测失败。

`num9.png` 失败原因可能是：

- 上半部分更像方框；
- 下半部分是一条较长斜线，形状接近 7 或 2 的局部结构；
- 缩放到 28x28 后，细节减少，模型更容易混淆。

预处理后图像：

```text
outputs/figures/preprocessed_num9.png
```

`num9_handwriting.jpg` 失败原因可能是：

- 原始照片中数字占比太小；
- 背景不是纯白，有明显纸面纹理；
- 简单 resize 到 28x28 后，数字本身变得很小、很模糊；
- 训练数据 MNIST 的数字通常更居中、更清晰，和真实照片分布不同。

预处理后图像：

```text
outputs/figures/preprocessed_num9_handwriting.png
```

这个现象说明：标准 MNIST 测试集准确率高，不代表模型一定能很好识别自己的真实图片。自定义图片和 MNIST 在背景、线条粗细、位置、大小、居中程度上都有差异。

## 7. 总结

本项目完成了从数据加载、模型定义、训练评估、保存模型，到自定义图片预测的完整流程。

我学到的重点包括：

- PyTorch 图像输入通常是 `[B, C, H, W]`；
- MNIST 是单通道灰度图，大小为 28x28；
- CNN 通过卷积提取特征，通过池化缩小空间尺寸；
- `CrossEntropyLoss` 用于多分类任务；
- 训练阶段会更新参数，eval 阶段只评估不更新；
- 推理时必须使用和训练时一致的模型结构与预处理方式；
- 自定义图片效果不好时，要优先检查灰度化、反色、缩放、居中和背景。
