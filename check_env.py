from pathlib import Path
import sys


def main():
    print("Project folder:", Path.cwd())
    print("Python executable:", sys.executable)
    print("Python version:", sys.version.replace("\n", " "))

    import torch
    import torchvision
    import numpy
    import matplotlib
    from PIL import Image

    print("torch:", torch.__version__)
    print("torchvision:", torchvision.__version__)
    print("numpy:", numpy.__version__)
    print("matplotlib:", matplotlib.__version__)
    print("PIL:", Image.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("Recommended device:", "cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    main()
