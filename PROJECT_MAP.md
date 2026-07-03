# 项目目录和电脑工具整理

## 一句话原则

把电脑分成两个区域：

- 工具区：Git、conda、Python、PyTorch 等软件安装在系统位置，不要随便移动。
- 项目区：自己的代码、数据说明、实验结果放在 `E:\lab` 下。

## 当前项目区

本项目固定放在：

```text
E:\lab\0703_recognize_mnist
```

以后打开 VSCode、运行命令、写代码，都优先围绕这个文件夹。

## 桌面整理结果

你的桌面实际位置是：

```text
D:\OneDrive\Desktop
```

这说明桌面会被 OneDrive 管理。大文件、代码包、数据集不适合长期放在桌面，否则容易同步慢、路径乱、查找困难。

已把桌面上的 d2l 教材代码和压缩包移动到：

```text
E:\lab\materials\d2l-zh
```

包含：

```text
d2l-zh (1)
mxnet
paddle
pytorch
tensorflow
d2l-zh (1).zip
```

注意：这里的 `pytorch`、`tensorflow` 文件夹是教材代码目录，不是软件安装目录。

已把桌面上的安装包移动到：

```text
E:\software_installers
```

桌面现在主要保留应用快捷方式。

## 当前项目结构

```text
E:\lab\0703_recognize_mnist
  README.md              项目说明和运行命令
  PROJECT_MAP.md         目录和工具整理说明
  check_env.py           检查 Python / PyTorch 环境
  train.py               第一步：加载 MNIST 并打印 batch 形状
  models\                后面放神经网络模型代码
  custom_digits\         后面放自己的手写数字图片
  outputs\               后面放模型、日志、图表
  data\                  MNIST 数据集，本地保留，不上传 GitHub
  .gitignore             告诉 Git 哪些文件不要上传
```

## 当前工具区

这些位置不用移动：

```text
Git:
  C:\Program Files\Git\cmd\git.exe

conda:
  C:\ProgramData\miniconda3\Scripts\conda.exe

conda 环境:
  C:\ProgramData\miniconda3\envs\d2l
  C:\ProgramData\miniconda3\envs\study

本项目推荐 Python:
  C:\ProgramData\miniconda3\envs\d2l\python.exe
```

## 为什么不移动这些工具

Git、conda、Python 安装后会被系统、VSCode、终端通过路径调用。手动搬动安装目录，容易造成命令找不到、环境损坏、包丢失。

正确做法是：

1. 工具保持在安装位置。
2. 项目统一放在 `E:\lab`。
3. 每个项目选择一个明确的 Python 环境。
4. 用 `.gitignore` 排除数据集、模型权重、缓存、虚拟环境。

## 以后如何打开 VSCode

推荐方式：

1. 打开 VSCode。
2. 点击 `File` -> `Open Folder...`。
3. 选择：

```text
E:\lab\0703_recognize_mnist
```

打开后，VSCode 左侧应该能看到 `README.md`、`check_env.py`、`train.py`、`models` 等内容。

如果 VSCode 提示选择 Python 解释器，选择：

```text
C:\ProgramData\miniconda3\envs\d2l\python.exe
```

## 在 VSCode 终端里运行

打开 VSCode 后，按 ``Ctrl + ` `` 打开终端，运行：

```powershell
& 'C:\ProgramData\miniconda3\Scripts\conda.exe' run -n d2l python check_env.py
```

再运行：

```powershell
& 'C:\ProgramData\miniconda3\Scripts\conda.exe' run -n d2l python train.py
```

## 关于 `E:\lab\venv`

`E:\lab\venv` 是一个旧的 Python 虚拟环境。当前 MNIST 项目暂时不用它。

初学阶段不要同时混用 `venv`、`base`、`study`、`d2l`。本项目先只用 `d2l`，这样最清楚。

## 关于 D 盘 OneDrive 里的旧项目

之前临时创建过：

```text
D:\OneDrive\文档\0703_recognize_minst
```

现在正式工作目录已经换成：

```text
E:\lab\0703_recognize_mnist
```

确认 E 盘项目完全没问题之后，再决定是否删除 D 盘旧目录。
