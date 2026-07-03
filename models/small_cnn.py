import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()#父类的继承nn.module
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)#输入通道数，输出通道数（16个卷积核生成16个特征图），卷积核大小，填充
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 7 * 7, 128)#线性全连接层，即输出 = 输入 @ 权重矩阵 + 偏置，其中矩阵1568 x 128
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x, debug=False):
        if debug:
            print("input:", x.shape)

        x = self.conv1(x)
        if debug:
            print("after conv1:", x.shape)

        x = self.relu1(x)
        if debug:
            print("after relu1:", x.shape)

        x = self.pool1(x)
        if debug:
            print("after pool1:", x.shape)

        x = self.conv2(x)
        if debug:
            print("after conv2:", x.shape)

        x = self.relu2(x)
        if debug:
            print("after relu2:", x.shape)

        x = self.pool2(x)
        if debug:
            print("after pool2:", x.shape)

        x = self.flatten(x)
        if debug:
            print("after flatten:", x.shape)

        x = self.fc1(x)
        if debug:
            print("after fc1:", x.shape)

        x = self.relu3(x)
        if debug:
            print("after relu3:", x.shape)

        x = self.fc2(x)
        if debug:
            print("output:", x.shape)

        return x


if __name__ == "__main__":
    model = SmallCNN()
    dummy_images = torch.randn(64, 1, 28, 28)
    logits = model(dummy_images, debug=True) #logits：未归一化的原始分数
    print("logits shape:", logits.shape)
